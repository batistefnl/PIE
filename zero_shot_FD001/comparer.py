"""Reprend les métriques, le bootstrap et les graphiques du benchmark FD001."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent
sys.path.insert(0, str(DOSSIER.parent))
import benchmark as b
from cmapss_tl.constants import SUBSETS, EXPECTED_UNITS

RESULTATS = DOSSIER / "resultats"
BENCH = DOSSIER / "benchmark"
CONTROLE = "FD003_stats_FD001"
MODELES = ["LSTM", "MLP", "TCN", "Transformer", "XGBoost"]
MESURES = {"rmse_test": "RMSE", "mae_test": "MAE", "r2": "R²", "rmse_brut": "RMSE brute",
           "mae_brute": "MAE brute", "r2_brut": "R² brut", "rmse_critique": "RMSE ≤ 50", "biais": "Biais"}


def verifier(jeu, r, p):
    b.verifier_donnees(r, p)
    cles = ["modele", "graine"]
    attendu = pd.MultiIndex.from_product([MODELES, [1, 2, 3]], names=cles)
    n = EXPECTED_UNITS[jeu[:5]]["test"]
    reel = np.loadtxt(DOSSIER.parent / "data" / "test_data" / f"RUL_{jeu[:5]}.txt")
    if len(p) != len(attendu) * n or p.duplicated(cles + ["moteur"]).any():
        raise ValueError(f"{jeu} : prédictions manquantes ou en double")
    if jeu != "FD001" and not r.n_target_engines.eq(0).all():
        raise ValueError("Le budget cible doit être nul")
    table = r.set_index(cles).sort_index()
    pd.testing.assert_index_equal(table.index, attendu)
    for cle, g in p.groupby(cles):
        g = g.sort_values("moteur")
        np.testing.assert_array_equal(g.moteur, np.arange(1, n + 1))
        np.testing.assert_array_equal(g.rul_reelle, reel)
        for suffixe, y in (("capped", np.minimum(reel, b.RUL_CAP)), ("raw", reel)):
            e = g.rul_predite.to_numpy() - y
            valeurs = [np.sqrt(np.mean(e**2)), np.abs(e).mean(), 1 - (e @ e) / ((y - y.mean())**2).sum()]
            for metrique, score in zip(("rmse", "mae", "r2"), valeurs):
                np.testing.assert_allclose(table.loc[cle, f"{metrique}_{suffixe}"], score, atol=1e-10)


def fmt(ligne, mesure):
    return b.moy_std(ligne[mesure], ligne[mesure + "_std"], 3 if mesure.startswith("r2") else 2)


def rapport(jeu, resume, comp, r, pipeline):
    nom = "FD003 avec le normaliseur FD001" if jeu == CONTROLE else jeu
    texte = [
        f"# Benchmark {nom}", "",
        f"Le test couvre {pipeline['moteurs_test']} moteurs, dont {pipeline['moteurs_critiques']} à 50 cycles "
        f"ou moins de la panne. La pipeline a complété {pipeline['fenetres_completees']} fenêtres courtes.",
        f"Normalisation par condition de vol sur {pipeline['normalisation']}.",
        f"Configuration {r.config_hash.iloc[0]} et données {r.data_sha256.iloc[0]}.", "",
        "Les scores sont des moyennes ± écart-type sur les graines 1, 2 et 3. La RUL réelle est plafonnée "
        "à 125 cycles sauf pour les mesures brutes. Les prédictions restent libres. Un biais positif "
        "indique une surestimation de la durée de vie restante. Le R² est sans unité.", "",
        b.tableau_markdown(["Modèle", *MESURES.values()],
                           [[m, *[fmt(l, k) for k in MESURES]] for m, l in resume.iterrows()]), "",
        "![RMSE par graine](rmse.png)", "",
        "## Écarts au meilleur RMSE", "",
        "Le bootstrap apparié reprend les 10 000 tirages du protocole FD001. Pour chaque moteur, "
        "on moyenne les erreurs quadratiques des trois graines avant de calculer la racine de la moyenne "
        "sur les moteurs. L’écart peut donc différer légèrement de la différence des RMSE du tableau. "
        "Un intervalle contenant zéro ne permet pas de départager les modèles à ce seuil.", "",
        b.tableau_markdown(["Modèle", f"Écart à {resume.index[0]}", "IC à 95 %", "Part de victoires de la référence"],
            [[l.modele, f"{l.ecart_rmse:+.2f}", f"[{l.ic95_bas:+.2f}, {l.ic95_haut:+.2f}]",
              f"{l.part_tirages_reference_meilleure:.1%}"] for l in comp.itertuples()]), "",
        "![Prédictions par moteur](predictions.png)", "",
        "## Entraînement sur FD001", "",
        "La validation et les durées ci-dessous concernent uniquement FD001. Les durées incluent "
        "la validation et dépendent des calculs exécutés simultanément.", "",
        b.tableau_markdown(["Modèle", "Taille", "RMSE validation FD001", "Durée par graine", "Calcul"],
            [[m, b.taille(l), fmt(l, "rmse_val"), f"{l.duree_s:.1f} s", l.calcul] for m, l in resume.iterrows()]),
        "", "## Configurations retenues", "",
        *[f"- **{m}** — {hp}" for m, hp in b.hyperparametres(r).items()], "",
        f"[Prédictions individuelles](../../resultats/{jeu}/predictions.csv) · "
        f"[Détails de la pipeline](../../resultats/{jeu}/pipeline.json)", ""]
    return "\n".join(texte)


def comparer(jeu):
    entree, sortie = RESULTATS / jeu, BENCH / jeu
    sortie.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(entree / "resultats.csv")
    p = pd.read_csv(entree / "predictions.csv")
    pipeline = json.loads((entree / "pipeline.json").read_text(encoding="utf-8"))
    verifier(jeu, r, p)
    detail = b.fusionner(r, b.metriques_par_graine(p, 50))
    resume = b.resumer(detail)
    for src, dst in (("r2_capped", "r2"), ("r2_raw", "r2_brut"), ("mae_raw", "mae_brute")):
        groupe = detail.groupby("modele")[src]
        resume[dst], resume[dst + "_std"] = groupe.mean(), groupe.std()
    comp = b.bootstrap_vs_meilleur(p, resume.index[0], 10_000)
    detail.to_csv(sortie / "par_graine.csv", index=False)
    resume.to_csv(sortie / "resume.csv")
    comp.to_csv(sortie / "comparaisons.csv", index=False)
    for fichier in b.figures(detail, p, resume, str(sortie / "test")):
        fichier.replace(sortie / fichier.name.removeprefix("test_"))
    (sortie / "benchmark.md").write_text(rapport(jeu, resume, comp, r, pipeline), encoding="utf-8")
    print(jeu, resume[["rmse_test", "mae_test", "r2", "biais"]].round(4), sep="\n")
    return resume


def figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.45), layout="constrained")
    ordre = table[table.jeu != "FD001"].groupby("modele").rmse_test.mean().sort_values().index
    for ax, col, titre in zip(axes, ["rmse_test", "r2"], ["RMSE  ·  cycles", "R²"]):
        scores = table.pivot(index="modele", columns="jeu", values=col).loc[ordre, list(SUBSETS)]
        valeurs = scores.to_numpy()
        qualite = -valeurs if col == "rmse_test" else valeurs
        ax.imshow(qualite, cmap="GnBu", aspect="auto")
        ax.set_xticks(range(len(SUBSETS)), SUBSETS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(ordre)), ordre)
        ax.tick_params(length=0, pad=9, labelsize=11)
        ax.set_title(titre, loc="left", pad=18, fontsize=15, color="#123555", weight="bold")
        ax.axvline(.5, color="white", lw=4)
        for (i, j), v in np.ndenumerate(valeurs):
            fonce = qualite[i, j] > qualite.min() + .63 * np.ptp(qualite)
            ax.text(j, i, f"{v:.2f}" if col == "rmse_test" else f"{v:.3f}", ha="center",
                    va="center", color="white" if fonce else "#092945", fontsize=12,
                    weight="bold" if i == qualite[:, j].argmax() else "normal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(BENCH / "synthese.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    resumes = {jeu: comparer(jeu) for jeu in SUBSETS}
    controle = comparer(CONTROLE)
    table = pd.concat(resumes, names=["jeu", "modele"]).reset_index()
    table["rang"] = table.groupby("jeu").cumcount() + 1
    table["delta_rmse_fd001"] = table.rmse_test - table.modele.map(resumes["FD001"].rmse_test)
    table.to_csv(BENCH / "synthese.csv", index=False)
    macro = (table[table.jeu != "FD001"].groupby("modele")[list(MESURES)]
             .mean().sort_values("rmse_test"))
    macro.to_csv(BENCH / "moyennes_cibles.csv")
    figure(table)
    historique = pd.read_csv(DOSSIER.parent / "results/benchmark/FD001_resume.csv", index_col="modele")
    texte = [
        "# Transfert de FD001 vers les trois jeux cibles", "",
        "Les cinq modèles utilisent les poids appris sur FD001. Chaque score est la moyenne des scores "
        "des trois graines. Pour les trois cibles, seuls les réglages et capteurs du réservoir d’entraînement "
        "sans étiquettes servent à calculer la normalisation par condition. Aucun poids n’est ajusté sur cible.", "",
        "![RMSE et R² par jeu](synthese.png)", "",
        "Les teintes foncées indiquent les meilleurs résultats. FD001 sert de référence. "
        "La RUL de référence est plafonnée à 125 cycles. Le R² se compare à la prédiction constante de la "
        "moyenne du jeu évalué. Un R² négatif indique une erreur quadratique supérieure à celle de cette constante.", "",
        "## Classement moyen sur les trois cibles", "",
        "Chaque jeu a le même poids, quel que soit son nombre de moteurs. Le R² moyen est une moyenne des "
        "scores par jeu. Les résultats détaillés restent nécessaires pour choisir un modèle par domaine.", "",
        b.tableau_markdown(["Modèle", "RMSE", "MAE", "R²", "RMSE ≤ 50", "Biais"],
            [[m, f"{l.rmse_test:.2f}", f"{l.mae_test:.2f}", f"{l.r2:.3f}", f"{l.rmse_critique:.2f}",
              f"{l.biais:+.2f}"] for m, l in macro.iterrows()]), "",
        "## Résultats par jeu", "",
        b.tableau_markdown(["Jeu", "Rang", "Modèle", "RMSE", "MAE", "R²", "Écart RMSE vs FD001"],
            [[f"[{l.jeu}]({l.jeu}/benchmark.md)", l.rang, l.modele, fmt(l, "rmse_test"), fmt(l, "mae_test"),
              fmt(l, "r2"), f"{l.delta_rmse_fd001:+.2f}"] for _, l in table.iterrows()]), "",
        "## Contrôle de la normalisation sur FD003", "",
        "FD003 permet de conserver les statistiques de FD001 car la condition de vol est identique. "
        "FD002 et FD004 comportent cinq conditions absentes de FD001. La pipeline par condition ne peut "
        "donc pas leur appliquer directement ce normaliseur. Le contrôle ci-dessous est exclu des moyennes.", "",
        b.tableau_markdown(["Modèle", "RMSE stats FD003", "RMSE stats FD001", "R² stats FD003", "R² stats FD001"],
            [[m, fmt(resumes["FD003"].loc[m], "rmse_test"), fmt(l, "rmse_test"),
              fmt(resumes["FD003"].loc[m], "r2"), fmt(l, "r2")] for m, l in controle.iterrows()]), "",
        f"[Résultats complets du contrôle]({CONTROLE}/benchmark.md)", "",
        "## Reproduction du benchmark source", "",
        "La configuration, les graines et les données correspondent au benchmark initial. Les versions "
        "des bibliothèques et le matériel diffèrent. Les écarts de transfert utilisent le nouveau RMSE FD001.", "",
        b.tableau_markdown(["Modèle", "RMSE initial", "RMSE réentraîné", "Écart"],
            [[m, fmt(historique.loc[m], "rmse_test"), fmt(l, "rmse_test"),
              f"{l.rmse_test - historique.loc[m, 'rmse_test']:+.2f}"] for m, l in resumes["FD001"].iterrows()]), ""]
    (BENCH / "synthese.md").write_text("\n".join(texte), encoding="utf-8")


if __name__ == "__main__":
    main()
