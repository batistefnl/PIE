"""Benchmark des modèles du projet sur C-MAPSS (FD001 par défaut).

Rassemble les résultats écrits par les scripts de modeles/ dans results/<modele>/ et les
compare. Chaque script écrit, pour un scénario (FD001 quand aucune cible n'est donnée) :
* <scenario>_resultats.csv : une ligne par graine et par bras, métriques du test incluses ;
* <scenario>_predictions.csv : la RUL prédite pour chaque moteur de test.

Le benchmark :
1. vérifie que tous les modèles ont été évalués sur les mêmes données (même config_hash,
   même data_sha256, mêmes moteurs de test) et que prédictions et résultats de chaque
   modèle viennent de la même exécution ;
2. résume chaque modèle sur ses graines (moyenne ± écart-type) : RMSE et MAE de test sur
   la RUL plafonnée à 125, RMSE sur la RUL brute, RMSE des moteurs proches de la panne
   (RUL réelle <= 50), biais (prédit - réel), RMSE de validation, taille et durée ;
3. compare chaque modèle au meilleur par un bootstrap apparié sur les moteurs de test ;
4. écrit tableaux (CSV et Markdown) et figures dans results/benchmark/.

Exemples, depuis la racine du dépôt, une fois les modèles lancés :
    python benchmark.py
    python benchmark.py --modeles lstm tcn transformer
    python benchmark.py --scenario FD001-FD002_n5_s0 --bras fine-tuning
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

# Sous Windows, une sortie redirigée est encodée en cp1252 par défaut : on force l'UTF-8.
for _flux in (sys.stdout, sys.stderr):
    if hasattr(_flux, "reconfigure"):
        _flux.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cmapss_tl import PipelineConfig  # noqa: E402

RUL_CAP = PipelineConfig().rul_cap


# --------------------------------------------------------------------------------------
# Lecture et contrôles
# --------------------------------------------------------------------------------------

def charger(dossier: Path, modeles: list[str] | None, scenario: str,
            bras: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Résultats et prédictions du bras ``bras`` pour chaque modèle de ``dossier``."""
    if not dossier.is_dir():
        sys.exit(f"Dossier introuvable : {dossier}. Lancer d'abord les scripts de modeles/.")
    if modeles is None:
        modeles = sorted(d.name for d in dossier.iterdir() if d.is_dir() and d.name != "benchmark")
    resultats, predictions = [], []
    for nom in modeles:
        fichiers = [dossier / nom / f"{scenario}_resultats.csv", dossier / nom / f"{scenario}_predictions.csv"]
        absents = [f.name for f in fichiers if not f.exists()]
        if absents:
            print(f"  {nom:<12} ignoré : {', '.join(absents)} {'absents' if len(absents) > 1 else 'absent'} "
                  f"de {dossier / nom}")
            continue
        r = pd.read_csv(fichiers[0], dtype={"config_hash": str, "data_sha256": str})
        p = pd.read_csv(fichiers[1])
        r, p = r[r["bras"] == bras], p[p["bras"] == bras]
        if r.empty:
            print(f"  {nom:<12} ignoré : aucun résultat pour le bras « {bras} »")
            continue
        print(f"  {nom:<12} {r['modele'].iloc[0]}, graine(s) {sorted(r['graine'].unique().tolist())}")
        resultats.append(r)
        predictions.append(p)
    if not resultats:
        sys.exit(f"Aucun résultat {scenario} à comparer dans {dossier}.")
    resultats = pd.concat(resultats, ignore_index=True)
    doublons = resultats[resultats.duplicated(["modele", "graine"], keep=False)]
    if len(doublons):
        sys.exit(f"Plusieurs résultats pour un même modèle et une même graine :\n"
                 f"{doublons[['modele', 'graine']].to_string(index=False)}")
    return resultats, pd.concat(predictions, ignore_index=True)


def verifier_donnees(resultats: pd.DataFrame, predictions: pd.DataFrame) -> None:
    """Arrête le benchmark si les modèles n'ont pas vu exactement les mêmes données."""
    for colonne in ("config_hash", "data_sha256"):
        if resultats[colonne].nunique() > 1:
            par_modele = resultats.groupby("modele")[colonne].unique().apply(", ".join)
            sys.exit(f"Les modèles n'ont pas vu les mêmes données ({colonne} différents) :\n"
                     f"{par_modele.to_string()}\n"
                     "Relancer les modèles avec les mêmes options de pipeline (--variables, --fenetre...).")
    moteurs = predictions.groupby(["modele", "graine"])["moteur"].apply(lambda s: tuple(sorted(s)))
    if moteurs.nunique() > 1:
        sys.exit("Les modèles n'ont pas été évalués sur les mêmes moteurs de test.")
    graines = resultats.groupby("modele")["graine"].apply(lambda s: tuple(sorted(s)))
    if graines.nunique() > 1:
        print(f"\nAttention : graines différentes selon les modèles :\n{graines.to_string()}")


def metriques_par_graine(predictions: pd.DataFrame, seuil: float) -> pd.DataFrame:
    """Métriques recalculées à partir des prédictions, pour chaque modèle et chaque graine."""
    p = predictions.assign(
        erreur=predictions["rul_predite"] - np.minimum(predictions["rul_reelle"], RUL_CAP),
        critique=predictions["rul_reelle"] <= seuil,
    )

    def resumer_graine(g: pd.DataFrame) -> pd.Series:
        critiques = g.loc[g["critique"], "erreur"]
        return pd.Series({
            "rmse_capped_recalcule": float(np.sqrt(np.mean(g["erreur"] ** 2))),
            "rmse_critique": float(np.sqrt(np.mean(critiques ** 2))) if len(critiques) else np.nan,
            "biais": float(g["erreur"].mean()),
        })

    return p.groupby(["modele", "graine"])[["erreur", "critique"]].apply(resumer_graine).reset_index()


def fusionner(resultats: pd.DataFrame, metriques: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par modèle et par graine. Arrête le benchmark si le RMSE recalculé à partir
    des prédictions diffère de celui des résultats : les deux fichiers d'un modèle ne
    viendraient alors pas de la même exécution."""
    fusion = resultats.merge(metriques, on=["modele", "graine"], how="left", validate="one_to_one")
    ecart = (fusion["rmse_capped"] - fusion["rmse_capped_recalcule"]).abs()
    incoherents = fusion.loc[ecart.isna() | (ecart > 0.01), ["modele", "graine"]]
    if len(incoherents):
        sys.exit("Résultats et prédictions ne concordent pas (fichiers de deux exécutions différentes ?) :\n"
                 f"{incoherents.to_string(index=False)}")
    for colonne in ("rmse_val", "n_parametres", "n_arbres", "duree_s", "calcul"):
        if colonne not in fusion:
            fusion[colonne] = np.nan
    return fusion


# --------------------------------------------------------------------------------------
# Comparaison
# --------------------------------------------------------------------------------------

def resumer(par_graine: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par modèle (moyenne et écart-type sur les graines), du meilleur RMSE de test au moins bon."""
    colonnes = {"rmse_capped": "rmse_test", "mae_capped": "mae_test", "rmse_raw": "rmse_brut",
                "rmse_critique": "rmse_critique", "biais": "biais", "rmse_val": "rmse_val"}
    g = par_graine.groupby("modele")
    resume = pd.DataFrame({"graines": g["graine"].nunique()})
    for colonne, nom in colonnes.items():
        resume[nom] = g[colonne].mean()
        resume[f"{nom}_std"] = g[colonne].std()
    resume["n_parametres"] = g["n_parametres"].max()
    resume["n_arbres"] = g["n_arbres"].mean()
    resume["duree_s"] = g["duree_s"].mean()
    resume["calcul"] = g["calcul"].first()
    return resume.sort_values("rmse_test")


def bootstrap_vs_meilleur(predictions: pd.DataFrame, meilleur: str, n_tirages: int,
                          graine: int = 0) -> pd.DataFrame:
    """Écart de RMSE de test de chaque modèle au meilleur, avec un intervalle de confiance à
    95 % par bootstrap apparié : les moteurs de test sont tirés avec remise, les mêmes pour
    les deux modèles, ce qui retire du test la variabilité due au choix des moteurs.
    L'erreur quadratique de chaque moteur est d'abord moyennée sur les graines."""
    erreur2 = predictions.assign(
        e2=(predictions["rul_predite"] - np.minimum(predictions["rul_reelle"], RUL_CAP)) ** 2
    ).pivot_table(index="moteur", columns="modele", values="e2", aggfunc="mean")
    tirages = np.random.default_rng(graine).integers(0, len(erreur2), size=(n_tirages, len(erreur2)))
    rmse_tirages = pd.DataFrame(np.sqrt(erreur2.to_numpy()[tirages].mean(axis=1)), columns=erreur2.columns)
    rmse_observe = np.sqrt(erreur2.mean())
    lignes = []
    for modele in erreur2.columns.drop(meilleur):
        ecart = rmse_tirages[modele] - rmse_tirages[meilleur]
        bas, haut = np.percentile(ecart, [2.5, 97.5])
        lignes.append({
            "modele": modele,
            "reference": meilleur,
            "ecart_rmse": float(rmse_observe[modele] - rmse_observe[meilleur]),
            "ic95_bas": float(bas),
            "ic95_haut": float(haut),
            "part_tirages_reference_meilleure": float((ecart > 0).mean()),
            "significatif": bool(bas > 0 or haut < 0),
        })
    colonnes = ["modele", "reference", "ecart_rmse", "ic95_bas", "ic95_haut",
                "part_tirages_reference_meilleure", "significatif"]
    return pd.DataFrame(lignes, columns=colonnes).sort_values("ecart_rmse")


def hyperparametres(resultats: pd.DataFrame) -> dict[str, str]:
    """Hyperparamètres de chaque modèle (colonnes hp_*), en texte."""
    def texte(valeur) -> str:
        if isinstance(valeur, (bool, np.bool_)):
            return str(bool(valeur))
        if isinstance(valeur, (int, float, np.integer, np.floating)):
            return f"{valeur:.4g}"
        return str(valeur)

    colonnes = [c for c in resultats.columns if c.startswith("hp_")]
    return {modele: ", ".join(f"{c[3:]}={texte(r[c].iloc[0])}" for c in colonnes if pd.notna(r[c].iloc[0]))
            for modele, r in resultats.groupby("modele")}


# --------------------------------------------------------------------------------------
# Rapport et figures
# --------------------------------------------------------------------------------------

def moy_std(moyenne: float, ecart_type: float, decimales: int = 2) -> str:
    if pd.isna(moyenne):
        return "—"
    if pd.isna(ecart_type):
        return f"{moyenne:.{decimales}f}"
    return f"{moyenne:.{decimales}f} ± {ecart_type:.{decimales}f}"


def taille(ligne: pd.Series) -> str:
    if pd.notna(ligne["n_parametres"]):
        return f"{int(ligne['n_parametres']):,} paramètres".replace(",", " ")
    if pd.notna(ligne["n_arbres"]):
        return f"{ligne['n_arbres']:.0f} arbres"
    return "—"


def tableau_markdown(entetes: list[str], lignes: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(entetes) + " |", "|" + "|".join(["---"] * len(entetes)) + "|"]
                     + ["| " + " | ".join(str(v) for v in ligne) + " |" for ligne in lignes])


def rapport(args: argparse.Namespace, resultats: pd.DataFrame, predictions: pd.DataFrame,
            resume: pd.DataFrame, comparaisons: pd.DataFrame) -> str:
    """Le benchmark en Markdown : tableau principal, écarts au meilleur, hyperparamètres."""
    n_moteurs = predictions["moteur"].nunique()
    seuil = f"{args.seuil_critique:g}"
    entetes = ["Modèle", "Graines", "RMSE test", "MAE test", "RMSE test (RUL brute)", f"RMSE RUL ≤ {seuil}",
               "Biais", "RMSE val", "Taille", "Durée / graine"]
    lignes = [[modele, int(l["graines"]), moy_std(l["rmse_test"], l["rmse_test_std"]),
               moy_std(l["mae_test"], l["mae_test_std"]), moy_std(l["rmse_brut"], l["rmse_brut_std"]),
               moy_std(l["rmse_critique"], l["rmse_critique_std"]), moy_std(l["biais"], l["biais_std"]),
               moy_std(l["rmse_val"], l["rmse_val_std"]), taille(l),
               "—" if pd.isna(l["duree_s"]) else f"{l['duree_s']:.0f} s"]
              for modele, l in resume.iterrows()]
    materiel = ", ".join(f"{m} : {l['calcul']}" for m, l in resume.iterrows() if pd.notna(l["calcul"]))
    texte = [
        f"# Benchmark {args.scenario} (bras « {args.bras} »)",
        "",
        f"{n_moteurs} moteurs de test ; tous les modèles ont vu les mêmes données "
        f"(config_hash {resultats['config_hash'].iloc[0]}, data_sha256 {resultats['data_sha256'].iloc[0]}).",
        f"Moyenne ± écart-type sur les graines. Erreurs en cycles, sur la RUL réelle plafonnée à {RUL_CAP:g} "
        "sauf « RUL brute ». Biais = moyenne de (prédit − réel) : positif, le modèle surestime la RUL, "
        "donc annonce la panne trop tard.",
        "",
        tableau_markdown(entetes, lignes),
        "",
        f"Durée : entraînement d'une graine, validation comprise ({materiel}).",
        "",
        "## Écart au meilleur modèle",
        "",
    ]
    if comparaisons.empty:
        texte.append("Un seul modèle : pas de comparaison.")
    else:
        meilleur = comparaisons["reference"].iloc[0]
        texte += [
            f"Bootstrap apparié ({args.bootstrap} tirages avec remise des {n_moteurs} moteurs de test, les mêmes "
            "pour les deux modèles) sur l'erreur quadratique de chaque moteur, moyennée sur les graines. "
            "L'écart est significatif si son intervalle de confiance à 95 % ne contient pas 0.",
            "",
            tableau_markdown(
                ["Modèle", f"Écart de RMSE à {meilleur}", "IC 95 %", f"Tirages où {meilleur} est meilleur",
                 "Significatif"],
                [[c["modele"], f"{c['ecart_rmse']:+.2f}", f"[{c['ic95_bas']:+.2f} ; {c['ic95_haut']:+.2f}]",
                  f"{c['part_tirages_reference_meilleure']:.0%}", "oui" if c["significatif"] else "non"]
                 for _, c in comparaisons.iterrows()],
            ),
        ]
    texte += ["", "## Hyperparamètres", ""]
    texte += [f"- **{modele}** : {hp}" for modele, hp in hyperparametres(resultats).items()]
    return "\n".join(texte) + "\n"


def figures(par_graine: pd.DataFrame, predictions: pd.DataFrame, resume: pd.DataFrame,
            prefixe: str) -> list[Path]:
    """RMSE de test par modèle, et RUL prédite en fonction de la RUL réelle pour chaque modèle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordre = list(resume.index)
    fichiers = [Path(f"{prefixe}_rmse.png"), Path(f"{prefixe}_predictions.png")]

    fig, ax = plt.subplots(figsize=(1.4 * len(ordre) + 2.5, 4))
    x = np.arange(len(ordre))
    ax.bar(x, resume["rmse_test"], yerr=resume["rmse_test_std"].fillna(0), capsize=4, color="tab:blue", alpha=0.6)
    for i, modele in enumerate(ordre):
        valeurs = par_graine.loc[par_graine["modele"] == modele, "rmse_capped"]
        ax.scatter(np.full(len(valeurs), i), valeurs, color="black", s=14, zorder=3)
    ax.set_xticks(x, ordre)
    ax.set_ylabel("RMSE de test (cycles)")
    ax.set_title("RMSE de test : moyenne ± écart-type, un point par graine")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fichiers[0], dpi=150)
    plt.close(fig)

    moyenne = predictions.groupby(["modele", "moteur"], as_index=False)[["rul_reelle", "rul_predite"]].mean()
    ncol = min(3, len(ordre))
    nrow = math.ceil(len(ordre) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.8 * nrow), squeeze=False)
    haut = 1.05 * max(moyenne["rul_reelle"].max(), moyenne["rul_predite"].max())
    bas = min(0.0, 1.05 * moyenne["rul_predite"].min())
    for ax, modele in zip(axes.flat, ordre):
        m = moyenne[moyenne["modele"] == modele]
        ax.scatter(m["rul_reelle"], m["rul_predite"], s=14, alpha=0.7)
        ax.plot([0, haut], [0, haut], "k--", lw=1, label="prédiction parfaite")
        ax.plot([0, RUL_CAP, haut], [0, RUL_CAP, RUL_CAP], color="tab:red", lw=1,
                label=f"RUL plafonnée à {RUL_CAP:g}")
        ax.set(xlim=(0, haut), ylim=(bas, haut), xlabel="RUL réelle (cycles)",
               ylabel="RUL prédite (moyenne des graines)", title=f"{modele} (RMSE {resume.loc[modele, 'rmse_test']:.2f})")
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(ordre):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fichiers[1], dpi=150)
    plt.close(fig)
    return fichiers


# --------------------------------------------------------------------------------------
# Ligne de commande
# --------------------------------------------------------------------------------------

def lire_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare les modèles à partir des résultats de results/<modele>/.")
    p.add_argument("--scenario", default="FD001", help="scénario à comparer, nom des fichiers (défaut : FD001)")
    p.add_argument("--bras", default="source",
                   help="bras à comparer (défaut : source, modèle entraîné et testé sur le jeu source)")
    p.add_argument("--modeles", nargs="+", default=None,
                   help="sous-dossiers de results/ à comparer (défaut : tous)")
    p.add_argument("--seuil-critique", default=50.0, type=float,
                   help="RUL réelle sous laquelle un moteur est proche de la panne (défaut : 50)")
    p.add_argument("--bootstrap", default=10_000, type=int, help="tirages du bootstrap apparié (défaut : 10000)")
    p.add_argument("--resultats", default=str(RACINE / "results"), help="dossier des résultats des modèles")
    p.add_argument("--sortie", default=None, help="dossier du benchmark (défaut : results/benchmark)")
    p.add_argument("--sans-figures", action="store_true", help="ne pas tracer les figures")
    return p.parse_args()


def main() -> None:
    args = lire_arguments()
    dossier = Path(args.resultats)
    print(f"Résultats {args.scenario}, bras « {args.bras} », lus dans {dossier} :")
    resultats, predictions = charger(dossier, args.modeles, args.scenario, args.bras)
    verifier_donnees(resultats, predictions)
    par_graine = fusionner(resultats, metriques_par_graine(predictions, args.seuil_critique))
    resume = resumer(par_graine)
    comparaisons = bootstrap_vs_meilleur(predictions, resume.index[0], args.bootstrap)

    sortie = Path(args.sortie) if args.sortie else dossier / "benchmark"
    sortie.mkdir(parents=True, exist_ok=True)
    nom = args.scenario if args.bras == "source" else f"{args.scenario}_{args.bras.replace(' ', '-')}"
    prefixe = str(sortie / nom)
    fichiers = [Path(f"{prefixe}_resume.csv"), Path(f"{prefixe}_par_graine.csv"),
                Path(f"{prefixe}_comparaisons.csv"), Path(f"{prefixe}_benchmark.md")]
    resume.to_csv(fichiers[0])
    par_graine.to_csv(fichiers[1], index=False)
    comparaisons.to_csv(fichiers[2], index=False)
    texte = rapport(args, resultats, predictions, resume, comparaisons)
    fichiers[3].write_text(texte, encoding="utf-8")
    if not args.sans_figures:
        fichiers += figures(par_graine, predictions, resume, prefixe)

    print("\n" + texte)
    for fichier in fichiers:
        print(f"Écrit : {fichier}")


if __name__ == "__main__":
    main()
