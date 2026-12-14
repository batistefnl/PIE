"""Analyse des résultats du Lot 4 : tableaux, tests statistiques et figures.

Lit results/lot4/zero_shot/ (A4.1) et results/lot4/lstm_fd002/ (A4.2 à A4.4) et écrit dans
results/lot4/analyse/ :
* a41_*.csv / .png : évaluation sans adaptation des cinq modèles ;
* lstm_*.csv / .png : fine-tuning, courbe de frugalité, échantillonnage et ablations du LSTM ;
* resume.json : les chiffres clés repris dans la présentation.

Statistiques
* Incertitude sur un modèle (A4.1) : écart-type sur les 3 graines.
* Écart entre deux modèles évalués sur les mêmes moteurs de test : bootstrap apparié sur les
  moteurs (10 000 tirages), erreur de chaque moteur moyennée sur les graines (comme benchmark.py).
* Courbes du LSTM : l'unité statistique est le tirage des moteurs cibles (les graines d'un
  tirage sont moyennées) ; intervalle de Student à 95 % sur les tirages. Comparaisons entre bras :
  différences appariées par tirage et graine, test t apparié sur les tirages et test des rangs
  signés de Wilcoxon, correction de Holm sur l'ensemble des budgets d'une même comparaison.

    python transfert/analyse.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for _flux in (sys.stdout, sys.stderr):
    if hasattr(_flux, "reconfigure"):
        _flux.reconfigure(encoding="utf-8")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402

from cmapss_tl import assign_conditions, build_transfer_data, load_subset, Normalizer, SENSOR_DESCRIPTIONS  # noqa: E402
from cmapss_tl.splits import split_units  # noqa: E402
from transfert.commun import LOT4, MODELES, RACINE, RUL_CAP, lire  # noqa: E402

SORTIE = LOT4 / "analyse"
ZS = LOT4 / "zero_shot" / "zero_shot"
LSTM = LOT4 / "lstm_fd002"
ORDRE_MODELES = ["XGBoost", "MLP", "LSTM", "TCN", "Transformer"]
CIBLES = ["FD002", "FD003", "FD004"]
COULEURS_BRAS = {"cible seule": "#7f7f7f", "FT complet": "#2B2071", "FT partiel": "#1f9bd7", "FT tête": "#e07b00"}
ORDRE_BRAS = list(COULEURS_BRAS)
COULEURS_MODELES = dict(zip(ORDRE_MODELES, ["#2B2071", "#1f9bd7", "#e07b00", "#2a9d8f", "#c0392b"]))
SEUIL_PROCHE = 1.10
N_BOOT = 10_000
resume: dict = {}


def sauver_figure(fig, nom: str) -> None:
    fig.savefig(SORTIE / nom, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure : {nom}")


def sauver_tableau(df: pd.DataFrame, nom: str, index: bool = False) -> None:
    df.to_csv(SORTIE / nom, index=index)
    print(f"  tableau : {nom}")


def erreur_plafonnee(p: pd.DataFrame) -> pd.Series:
    return p["rul_predite"] - np.minimum(p["rul_reelle"], RUL_CAP)


def verifier_coherence(r: pd.DataFrame, p: pd.DataFrame, cles: list[str]) -> None:
    """Arrête l'analyse si un RMSE des résultats ne se retrouve pas à partir des prédictions par moteur."""
    e2 = (erreur_plafonnee(p) ** 2).groupby([p[c] for c in cles]).mean().pow(0.5).rename("recalcule")
    m = r.join(e2, on=cles)
    ecart = (m["rmse_capped"] - m["recalcule"]).abs()
    if ecart.isna().any() or (ecart > 1e-3).any():
        sys.exit(f"Résultats et prédictions incohérents pour {int((ecart.isna() | (ecart > 1e-3)).sum())} ligne(s).")
    print(f"  cohérence résultats / prédictions : {len(m)} lignes, écart max {ecart.max():.1e}")


def bootstrap_apparie(e2_a: np.ndarray, e2_b: np.ndarray, graine: int = 0) -> tuple[float, float, float]:
    """Écart de RMSE (a - b) et IC à 95 % ; e2_* : erreur quadratique par moteur (mêmes moteurs)."""
    rng = np.random.default_rng(graine)
    idx = rng.integers(0, len(e2_a), size=(N_BOOT, len(e2_a)))
    ecarts = np.sqrt(e2_a[idx].mean(axis=1)) - np.sqrt(e2_b[idx].mean(axis=1))
    return float(np.sqrt(e2_a.mean()) - np.sqrt(e2_b.mean())), *np.percentile(ecarts, [2.5, 97.5])


def ic_student(valeurs) -> tuple[float, float]:
    """Moyenne et demi-largeur de l'intervalle de Student à 95 %."""
    v = np.asarray(valeurs, dtype=float)
    if len(v) < 2:
        return float(v.mean()), np.nan
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def holm(pvaleurs: list[float]) -> list[float]:
    p = np.asarray(pvaleurs, dtype=float)
    ordre = np.argsort(p)
    ajustees = np.empty_like(p)
    courant = 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, (len(p) - rang) * p[i])
        ajustees[i] = min(1.0, courant)
    return ajustees.tolist()


# ======================================================================================
# A4.1 — Évaluation sans adaptation
# ======================================================================================

def analyser_zero_shot() -> None:
    print("\nA4.1 — évaluation sans adaptation")
    r = lire(ZS, "resultats")
    p = lire(ZS, "predictions")
    p["e2"] = erreur_plafonnee(p) ** 2
    verifier_coherence(r, p, ["tache", "bras", "evalue_sur"])

    # Contrôle de reproduction : modèles source du Lot 4 contre benchmark du Lot 3.
    lot3 = pd.read_csv(RACINE / "results" / "benchmark" / "FD001_par_graine.csv")
    src = r[r["bras"] == "source"]
    repro = []
    for modele in ORDRE_MODELES:
        a, b = lot3.loc[lot3["modele"] == modele, "rmse_capped"], src.loc[src["modele"] == modele, "rmse_capped"]
        if b.empty:
            continue
        t = stats.ttest_ind(a, b, equal_var=False)
        repro.append({"modele": modele, "lot3_moy": a.mean(), "lot3_std": a.std(), "lot4_moy": b.mean(),
                      "lot4_std": b.std(), "ecart": b.mean() - a.mean(), "p_welch": t.pvalue,
                      "config_hash": src.loc[src["modele"] == modele, "config_hash"].iloc[0]})
    repro = pd.DataFrame(repro)
    sauver_tableau(repro, "a41_reproduction_lot3.csv")
    resume["reproduction"] = repro.round(4).to_dict("records")

    # Tableau principal : sans adaptation contre cible complète.
    lignes = []
    for modele in ORDRE_MODELES:
        for cible in CIBLES:
            zs = r[(r["modele"] == modele) & (r["bras"] == "sans adaptation") & (r["evalue_sur"] == cible)]
            ref = r[(r["modele"] == modele) & (r["bras"] == "cible complète") & (r["evalue_sur"] == cible)]
            if zs.empty or ref.empty:
                continue
            pz = p[(p["modele"] == modele) & (p["bras"] == "sans adaptation") & (p["evalue_sur"] == cible)]
            pr = p[(p["modele"] == modele) & (p["bras"] == "cible complète") & (p["evalue_sur"] == cible)]
            e2z = pz.groupby("moteur")["e2"].mean().sort_index()
            e2r = pr.groupby("moteur")["e2"].mean().reindex(e2z.index)
            ecart, bas, haut = bootstrap_apparie(e2z.to_numpy(), e2r.to_numpy())
            lignes.append({
                "modele": modele, "cible": cible,
                "rmse_zs": zs["rmse_capped"].mean(), "rmse_zs_std": zs["rmse_capped"].std(),
                "rmse_ref": ref["rmse_capped"].mean(), "rmse_ref_std": ref["rmse_capped"].std(),
                "ratio": zs["rmse_capped"].mean() / ref["rmse_capped"].mean(),
                "ecart": ecart, "ic_bas": bas, "ic_haut": haut,
                "biais_zs": zs["biais"].mean(), "biais_ref": ref["biais"].mean(),
                "critique_zs": zs["rmse_critique"].mean(), "critique_ref": ref["rmse_critique"].mean(),
                "mae_zs": zs["mae_capped"].mean(), "mae_ref": ref["mae_capped"].mean(),
            })
    tab = pd.DataFrame(lignes)
    sauver_tableau(tab, "a41_zero_shot.csv")
    resume["zero_shot"] = tab.round(4).to_dict("records")

    # Classements : le meilleur modèle sur FD001 reste-t-il le meilleur sans adaptation ?
    rang_source = src.groupby("modele")["rmse_capped"].mean()
    classements = []
    for cible in CIBLES:
        t = tab[tab["cible"] == cible].set_index("modele")
        for colonne, nom in (("rmse_zs", "sans adaptation"), ("rmse_ref", "cible complète")):
            commun = rang_source.index.intersection(t.index)
            tau = stats.kendalltau(rang_source[commun], t.loc[commun, colonne])
            classements.append({"cible": cible, "comparaison": f"FD001 vs {nom}", "kendall_tau": tau.statistic,
                                "p": tau.pvalue, "classement": " < ".join(t[colonne].sort_values().index)})
    classements = pd.DataFrame(classements)
    sauver_tableau(classements, "a41_classements.csv")
    resume["classements"] = classements.round(4).to_dict("records")

    # Écart de chaque modèle au meilleur, sans adaptation (bootstrap apparié sur les moteurs).
    comp = []
    for cible in CIBLES:
        pc = p[(p["bras"] == "sans adaptation") & (p["evalue_sur"] == cible)]
        e2 = pc.pivot_table(index="moteur", columns="modele", values="e2", aggfunc="mean")
        meilleur = np.sqrt(e2.mean()).idxmin()
        for modele in e2.columns.drop(meilleur):
            ecart, bas, haut = bootstrap_apparie(e2[modele].to_numpy(), e2[meilleur].to_numpy())
            comp.append({"cible": cible, "modele": modele, "reference": meilleur, "ecart": ecart,
                         "ic_bas": bas, "ic_haut": haut, "significatif": bool(bas > 0)})
    comp = pd.DataFrame(comp)
    sauver_tableau(comp, "a41_ecart_au_meilleur.csv")
    resume["zero_shot_ecart_meilleur"] = comp.round(4).to_dict("records")

    # FD003 : normalisation par les statistiques source contre statistiques cibles non étiquetées.
    norm = []
    for modele in ORDRE_MODELES:
        a = r[(r["modele"] == modele) & (r["evalue_sur"] == "FD003") & (r["bras"] == "sans adaptation")]
        b = r[(r["modele"] == modele) & (r["evalue_sur"] == "FD003")
              & (r["bras"] == "sans adaptation (normalisation source)")]
        if a.empty or b.empty:
            continue
        norm.append({"modele": modele, "rmse_stats_cible": a["rmse_capped"].mean(),
                     "rmse_stats_cible_std": a["rmse_capped"].std(), "rmse_stats_source": b["rmse_capped"].mean(),
                     "rmse_stats_source_std": b["rmse_capped"].std(), "biais_stats_cible": a["biais"].mean(),
                     "biais_stats_source": b["biais"].mean()})
    norm = pd.DataFrame(norm)
    sauver_tableau(norm, "a41_fd003_normalisation.csv")
    resume["fd003_normalisation"] = norm.round(4).to_dict("records")

    # Bornes des prédictions : un arbre ne sort pas de l'intervalle des cibles vues à
    # l'entraînement, un réseau peut extrapoler hors domaine.
    p["hors_bornes"] = (p["rul_predite"] < 0) | (p["rul_predite"] > 1.1 * RUL_CAP)
    bornes = (p.groupby(["bras", "evalue_sur", "modele"])
              .agg(part_hors_bornes=("hors_bornes", "mean"), pred_min=("rul_predite", "min"),
                   pred_max=("rul_predite", "max")).reset_index())
    sauver_tableau(bornes, "a41_bornes_predictions.csv")
    resume["bornes_predictions"] = bornes.round(4).to_dict("records")

    figure_zero_shot_barres(r)
    figure_zero_shot_predictions(p)
    figure_biais_par_rul(p)


def figure_zero_shot_barres(r: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, cible in zip(axes, CIBLES):
        x = np.arange(len(ORDRE_MODELES))
        for decalage, bras, alpha, nom in ((-0.2, "cible complète", 0.35, "cible complète (référence)"),
                                           (0.2, "sans adaptation", 0.9, "sans adaptation (FD001 seul)")):
            moy, std = [], []
            for i, modele in enumerate(ORDRE_MODELES):
                v = r[(r["modele"] == modele) & (r["bras"] == bras) & (r["evalue_sur"] == cible)]["rmse_capped"]
                moy.append(v.mean())
                std.append(v.std())
                ax.scatter(np.full(len(v), i + decalage), v, color="black", s=10, zorder=3)
            ax.bar(x + decalage, moy, width=0.4, yerr=std, capsize=3, alpha=alpha, label=nom,
                   color=[COULEURS_MODELES[m] for m in ORDRE_MODELES])
        ax.set_xticks(x, ORDRE_MODELES, rotation=20)
        ax.set_title(f"FD001 → {cible}")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("RMSE de test (cycles)")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="grey", alpha=0.35, label="cible complète (référence)"),
                            Patch(color="grey", alpha=0.9, label="sans adaptation (FD001 seul)")],
                   loc="upper left", fontsize=9)
    fig.tight_layout()
    sauver_figure(fig, "a41_zero_shot_barres.png")


def figure_zero_shot_predictions(p: pd.DataFrame, modele: str = "LSTM") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    for j, cible in enumerate(CIBLES):
        for i, (bras, titre) in enumerate((("sans adaptation", "sans adaptation"), ("cible complète", "cible complète"))):
            ax = axes[i, j]
            m = p[(p["modele"] == modele) & (p["bras"] == bras) & (p["evalue_sur"] == cible)]
            m = m.groupby("moteur")[["rul_reelle", "rul_predite"]].mean()
            r = np.sqrt(np.mean((m["rul_predite"] - np.minimum(m["rul_reelle"], RUL_CAP)) ** 2))
            ax.scatter(m["rul_reelle"], m["rul_predite"], s=9, alpha=0.6, color=COULEURS_MODELES[modele])
            ax.plot([0, 300], [0, 300], "k--", lw=1)
            ax.plot([0, RUL_CAP, 300], [0, RUL_CAP, RUL_CAP], color="tab:red", lw=1)
            ax.set(xlim=(0, 200), ylim=(-10, 200), title=f"{cible} — {titre} (RMSE {r:.1f})")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("RUL prédite (moyenne des graines)")
            if i == 1:
                ax.set_xlabel("RUL réelle (cycles)")
    fig.tight_layout()
    sauver_figure(fig, f"a41_predictions_{modele.lower()}.png")


def figure_biais_par_rul(p: pd.DataFrame) -> None:
    """Erreur moyenne (prédit - réel) par tranche de RUL réelle, sans adaptation."""
    p = p[p["bras"] == "sans adaptation"].copy()
    p["erreur"] = erreur_plafonnee(p)
    tranches = [0, 25, 50, 75, 100, 125, 400]
    p["tranche"] = pd.cut(p["rul_reelle"], tranches, right=True, include_lowest=True)
    noms = dict(zip(p["tranche"].cat.categories, ["0-25", "25-50", "50-75", "75-100", "100-125", ">125"]))
    tab = p.groupby(["evalue_sur", "modele", "tranche"], observed=False)["erreur"].mean().unstack("tranche")
    sauver_tableau(tab.rename(columns=noms).reset_index(), "a41_biais_par_rul.csv")
    resume["biais_par_rul"] = tab.rename(columns=noms).round(3).reset_index().to_dict("records")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, cible in zip(axes, CIBLES):
        for modele in ORDRE_MODELES:
            m = p[(p["evalue_sur"] == cible) & (p["modele"] == modele)].groupby("tranche", observed=False)["erreur"].mean()
            ax.plot(range(len(m)), m.to_numpy(), marker="o", label=modele, color=COULEURS_MODELES[modele])
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(range(len(tranches) - 1), ["0–25", "25–50", "50–75", "75–100", "100–125", ">125"])
        ax.set_title(f"FD001 → {cible}, sans adaptation")
        ax.set_xlabel("RUL réelle (cycles)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Erreur moyenne prédit − réel (cycles)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    sauver_figure(fig, "a41_biais_par_rul.png")


def figure_ecart_domaines() -> None:
    """Capteurs normalisés (z-score par condition, statistiques de l'entraînement de chaque jeu)
    en fonction de la RUL : ce que le modèle source a appris à lire, et ce qu'il voit sur chaque cible."""
    capteurs = ["s3", "s4", "s7", "s11", "s12", "s15", "s8", "s13", "s9"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 9.5), sharex=True)
    couleurs = {"FD001": "#2B2071", "FD002": "#1f9bd7", "FD003": "#e07b00", "FD004": "#c0392b"}
    for jeu, couleur in couleurs.items():
        brut = load_subset(jeu).train.copy()
        brut["condition"] = assign_conditions(brut)
        train_units, _ = split_units(brut["unit"].unique(), 0.2, 42)
        norm = Normalizer("condition", capteurs).fit(brut[brut["unit"].isin(train_units)])
        df = norm.transform(brut)
        df["RUL"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
        df = df[df["RUL"] <= 250]
        df["tranche"] = (df["RUL"] // 10) * 10
        for ax, capteur in zip(axes.flat, capteurs):
            g = df.groupby("tranche")[capteur]
            med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
            ax.plot(med.index, med.to_numpy(), color=couleur, label=jeu, lw=1.6)
            ax.fill_between(med.index, q1.to_numpy(), q3.to_numpy(), color=couleur, alpha=0.12)
    for ax, capteur in zip(axes.flat, capteurs):
        ax.set_title(f"{capteur} — {SENSOR_DESCRIPTIONS[capteur].split(' - ')[0]}", fontsize=10)
        ax.axvline(RUL_CAP, color="grey", ls=":", lw=1)
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("RUL réelle (cycles) — la panne est à droite")
    for ax in axes[:, 0]:
        ax.set_ylabel("z-score par condition")
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    sauver_figure(fig, "a41_capteurs_par_domaine.png")


# ======================================================================================
# LSTM FD001 -> FD002
# ======================================================================================

def par_tirage(r: pd.DataFrame, valeur: str = "rmse_capped") -> pd.DataFrame:
    """Moyenne sur les graines de chaque tirage."""
    return r.groupby(["bras", "budget", "tirage"], as_index=False)[valeur].mean()


def courbes(r: pd.DataFrame, valeur: str = "rmse_capped") -> pd.DataFrame:
    """Par bras et budget : moyenne, IC à 95 % sur les tirages, écart-type entre tirages."""
    lignes = []
    for (bras, budget), g in r.groupby(["bras", "budget"]):
        t = g.groupby("tirage")[valeur].mean()
        if len(t) > 1:
            moy, demi = ic_student(t)
        else:  # un seul tirage (n = 208) : incertitude sur les graines
            moy, demi = ic_student(g[valeur])
        lignes.append({"bras": bras, "budget": budget, "moyenne": moy, "ic": demi,
                       "std_tirages": t.std(ddof=1) if len(t) > 1 else np.nan,
                       "std_graines": g.groupby("tirage")[valeur].std(ddof=1).mean(),
                       "n_tirages": len(t), "n_runs": len(g)})
    return pd.DataFrame(lignes)


def loi_puissance(n, c, a, b):
    return c + a * np.power(n, -b)


def analyser_lstm(ref_complete: dict) -> None:
    print("\nLSTM FD001 → FD002")
    lr = lire(LSTM / "lr", "resultats")
    choix = json.loads((LSTM / "lr_choisis.json").read_text(encoding="utf-8"))
    tab_lr = lr.groupby(["bras", "lr", "budget"])["rmse_val"].mean().unstack("budget")
    tab_lr["moyenne"] = tab_lr.mean(axis=1)
    sauver_tableau(tab_lr.reset_index(), "lstm_selection_lr.csv")
    resume["lr_choisis"] = choix
    resume["lr_tableau"] = tab_lr.reset_index().round(6).to_dict("records")

    r = au_taux_retenu(lire(LSTM / "principal", "resultats"), choix)
    zs = ref_complete["zs_lstm"]
    # Référence « toutes les données » (ES06) : la cible seule sur tout le réservoir, avec le même
    # protocole que la courbe ; le LSTM de A4.1 (protocole du Lot 3) est gardé pour comparaison.
    tout = r[(r["bras"] == "cible seule") & (r["budget"] == r["budget"].max())]["rmse_capped"]
    ref = {"moyenne": float(tout.mean()), "std": float(tout.std()), "n_moteurs": int(r["budget"].max())}
    c = courbes(r)
    sauver_tableau(c, "lstm_courbe_frugalite.csv")
    resume["courbe"] = c.round(4).to_dict("records")
    resume["reference_cible_complete"] = ref
    resume["reference_a41"] = ref_complete["ref_lstm"]
    resume["zero_shot_lstm"] = zs
    frugal = r[(r["bras"] != "cible seule") & (r["budget"] <= 20)]
    val = frugal.groupby(["bras", "budget"])["rmse_val"].mean().groupby("bras").mean()
    resume["bras_retenu"] = str(val.idxmin())
    resume["bras_validation_frugale"] = val.round(4).to_dict()

    # Budget minimal pour approcher la référence (RMSE <= 1,10 x référence).
    seuil = SEUIL_PROCHE * ref["moyenne"]
    nstar = []
    for bras in ORDRE_BRAS:
        cb = c[c["bras"] == bras].sort_values("budget")
        atteint = cb[cb["moyenne"] <= seuil]
        atteint_ic = cb[cb["moyenne"] + cb["ic"].fillna(0) <= seuil]
        t = par_tirage(r[r["bras"] == bras])
        try:  # asymptote bornée : une RMSE ne descend pas sous 0, l'exposant reste raisonnable
            (cc, aa, bb), _ = optimize.curve_fit(loi_puissance, t["budget"], t["rmse_capped"],
                                                 p0=(ref["moyenne"], 20.0, 0.5),
                                                 bounds=([0, 0, 0.05], [2 * ref["moyenne"], 1000, 3]), maxfev=20000)
        except RuntimeError:
            cc = aa = bb = np.nan
        # n interpolé sans modèle : interpolation log-linéaire de la courbe moyenne au seuil
        x, y = np.log(cb["budget"].to_numpy(float)), cb["moyenne"].to_numpy()
        sous = np.flatnonzero(y <= seuil)
        if len(sous) == 0:
            n_interp = np.nan
        elif sous[0] == 0:
            n_interp = float(cb["budget"].iloc[0])
        else:
            k = sous[0]
            n_interp = float(np.exp(x[k - 1] + (seuil - y[k - 1]) * (x[k] - x[k - 1]) / (y[k] - y[k - 1])))
        nstar.append({"bras": bras, "seuil": seuil,
                      "n_min_moyenne": int(atteint["budget"].min()) if len(atteint) else None,
                      "n_min_ic": int(atteint_ic["budget"].min()) if len(atteint_ic) else None,
                      "n_interpole": n_interp, "asymptote_c": cc, "a": aa, "exposant_b": bb})
    nstar = pd.DataFrame(nstar)
    sauver_tableau(nstar, "lstm_budget_minimal.csv")
    resume["budget_minimal"] = nstar.round(4).to_dict("records")

    # Comparaisons appariées (même tirage, même graine) : chaque FT contre la cible seule,
    # et chaque FT contre le meilleur FT.
    comparaisons = []
    for bras in bras_ft(r):
        lignes = []
        for budget in sorted(r["budget"].unique()):
            a = r[(r["bras"] == bras) & (r["budget"] == budget)].set_index(["tirage", "graine"])["rmse_capped"]
            b = r[(r["bras"] == "cible seule") & (r["budget"] == budget)].set_index(["tirage", "graine"])["rmse_capped"]
            d = (b - a).dropna()
            dt = d.groupby(level="tirage").mean()
            moy, demi = ic_student(dt if len(dt) > 1 else d)
            p_t = stats.ttest_1samp(dt if len(dt) > 1 else d, 0).pvalue
            p_w = stats.wilcoxon(dt).pvalue if len(dt) >= 5 and (dt != 0).any() else np.nan
            lignes.append({"bras": bras, "reference": "cible seule", "budget": budget, "gain": moy, "ic": demi,
                           "p_t": p_t, "p_wilcoxon": p_w, "part_runs_gagnants": float((d > 0).mean())})
        for ligne, p_holm in zip(lignes, holm([l["p_t"] for l in lignes])):
            ligne["p_t_holm"] = p_holm
        comparaisons += lignes
    comparaisons = pd.DataFrame(comparaisons)
    sauver_tableau(comparaisons, "lstm_gain_transfert.csv")
    resume["gain_transfert"] = comparaisons.round(5).to_dict("records")

    # Équivalent en moteurs : combien de moteurs la cible seule demande pour égaler le FT à n moteurs.
    cs = c[c["bras"] == "cible seule"].sort_values("budget")
    equiv = []
    for bras in bras_ft(r):
        for _, ligne in c[c["bras"] == bras].sort_values("budget").iterrows():
            # interpolation log-linéaire de la courbe cible seule (décroissante)
            x, y = np.log(cs["budget"].to_numpy()), cs["moyenne"].to_numpy()
            if ligne["moyenne"] >= y[0]:
                n_eq = float(cs["budget"].iloc[0]) if ligne["moyenne"] == y[0] else np.nan
            elif ligne["moyenne"] < y.min():
                n_eq = np.inf
            else:
                k = np.flatnonzero(y <= ligne["moyenne"])[0]
                x0, x1, y0, y1 = x[k - 1], x[k], y[k - 1], y[k]
                n_eq = float(np.exp(x0 + (ligne["moyenne"] - y0) * (x1 - x0) / (y1 - y0)))
            equiv.append({"bras": bras, "budget": ligne["budget"], "rmse": ligne["moyenne"],
                          "moteurs_equivalents_cible_seule": n_eq,
                          "facteur": n_eq / ligne["budget"] if np.isfinite(n_eq) else n_eq})
    equiv = pd.DataFrame(equiv)
    sauver_tableau(equiv, "lstm_equivalent_moteurs.csv")
    resume["equivalent_moteurs"] = equiv.replace([np.inf], 1e9).round(3).to_dict("records")

    # Décomposition de la variance (n <= 20) : part due au tirage des moteurs vs aux graines.
    dec = []
    for (bras, budget), g in r[r["budget"] <= 20].groupby(["bras", "budget"]):
        k = g.groupby("tirage")["rmse_capped"]
        n_g = k.size().mean()
        var_intra = k.var(ddof=1).mean()
        var_entre_moy = k.mean().var(ddof=1)
        var_tirage = max(0.0, var_entre_moy - var_intra / n_g)
        dec.append({"bras": bras, "budget": budget, "var_tirage": var_tirage, "var_graine": var_intra,
                    "part_tirage": var_tirage / (var_tirage + var_intra) if var_tirage + var_intra > 0 else np.nan})
    dec = pd.DataFrame(dec)
    sauver_tableau(dec, "lstm_decomposition_variance.csv")
    resume["variance"] = dec.round(4).to_dict("records")

    # Proches de la panne et biais.
    crit = r.groupby(["bras", "budget"])[["rmse_critique", "biais", "mae_capped", "rmse_raw"]].mean().reset_index()
    sauver_tableau(crit, "lstm_critique_biais.csv")
    resume["critique_biais"] = crit.round(3).to_dict("records")

    # Coût : durée moyenne d'une adaptation et paramètres entraînés.
    cout = r.groupby(["bras", "budget"]).agg(duree_s=("duree_s", "mean"), pas=("pas", "mean"),
                                              meilleur_pas=("meilleur_pas", "mean"),
                                              parametres=("n_parametres_entraines", "first")).reset_index()
    sauver_tableau(cout, "lstm_cout.csv")
    resume["cout"] = cout.round(2).to_dict("records")

    figure_frugalite(c, zs, ref)
    figure_gain(comparaisons)
    figure_dispersion(r)
    analyser_conditions(r)
    analyser_protocole_realiste(r)
    analyser_echantillonnage(r)
    analyser_normalisation(r)


def au_taux_retenu(r: pd.DataFrame, choix: dict[str, float]) -> pd.DataFrame:
    """Ne garde que les runs faits avec le taux d'apprentissage retenu pour leur bras."""
    return r[np.isclose(r["lr"], r["bras"].map(choix))]


def bras_ft(r: pd.DataFrame) -> list[str]:
    return [b for b in ORDRE_BRAS if b != "cible seule" and b in set(r["bras"])]


def figure_frugalite(c: pd.DataFrame, zs: dict, ref: dict) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.axhspan(ref["moyenne"] - ref["std"], ref["moyenne"] + ref["std"], color="#2a9d8f", alpha=0.12)
    ax.axhline(ref["moyenne"], color="#2a9d8f", lw=1.5,
               label=f"toutes les données : cible seule, {ref['n_moteurs']} moteurs ({ref['moyenne']:.1f})")
    ax.axhline(SEUIL_PROCHE * ref["moyenne"], color="#2a9d8f", lw=1, ls="--",
               label=f"référence + 10 % ({SEUIL_PROCHE * ref['moyenne']:.1f})")
    ax.axhline(zs["moyenne"], color="black", lw=1.2, ls=":", label=f"sans adaptation, 0 moteur ({zs['moyenne']:.1f})")
    for bras in ORDRE_BRAS:
        cb = c[c["bras"] == bras].sort_values("budget")
        if cb.empty:
            continue
        ax.plot(cb["budget"], cb["moyenne"], marker="o", ms=5, color=COULEURS_BRAS[bras], label=bras, lw=2)
        ax.fill_between(cb["budget"], cb["moyenne"] - cb["ic"].fillna(0), cb["moyenne"] + cb["ic"].fillna(0),
                        color=COULEURS_BRAS[bras], alpha=0.15)
    ax.set_xscale("log")
    budgets = sorted(c["budget"].unique())
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.set_xlabel("Moteurs FD002 étiquetés utilisés pour l'adaptation (échelle log)")
    ax.set_ylabel("RMSE de test FD002 (cycles)")
    haut = max(c["moyenne"].max() + 3, zs["moyenne"] + 3)
    ax.set_ylim(min(c["moyenne"].min(), ref["moyenne"]) - 2, min(haut, 60))
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, ncol=2, loc="upper right")
    fig.tight_layout()
    sauver_figure(fig, "lstm_courbe_frugalite.png")


def figure_gain(comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.8))
    budgets = sorted(comp["budget"].unique())
    largeur = 0.8 / max(1, comp["bras"].nunique())
    for i, bras in enumerate(bras_ft(comp)):
        cb = comp[comp["bras"] == bras].set_index("budget").reindex(budgets)
        x = np.arange(len(budgets)) + (i - 1) * largeur
        ax.bar(x, cb["gain"], width=largeur, yerr=cb["ic"].fillna(0), capsize=3, color=COULEURS_BRAS[bras],
               label=bras, alpha=0.85)
        for xi, (_, l) in zip(x, cb.iterrows()):
            if l["p_t_holm"] < 0.05:
                ax.text(xi, l["gain"] + (l["ic"] if np.isfinite(l["ic"]) else 0) + 0.3, "*", ha="center", fontsize=12)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(np.arange(len(budgets)), [str(b) for b in budgets])
    ax.set_xlabel("Moteurs FD002 étiquetés")
    ax.set_ylabel("Gain de RMSE sur la cible seule (cycles)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    sauver_figure(fig, "lstm_gain_transfert.png")


def figure_dispersion(r: pd.DataFrame) -> None:
    """Un point par tirage (moyenne des graines) : la dispersion due au choix des moteurs."""
    budgets = [b for b in sorted(r["budget"].unique()) if b <= 20]
    fig, axes = plt.subplots(1, len(budgets), figsize=(14, 4.2), sharey=True)
    for ax, budget in zip(axes, budgets):
        for i, bras in enumerate(ORDRE_BRAS):
            t = r[(r["bras"] == bras) & (r["budget"] == budget)].groupby("tirage")["rmse_capped"].mean()
            ax.scatter(np.full(len(t), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(t)), t, s=14,
                       color=COULEURS_BRAS[bras], alpha=0.8)
            ax.hlines(t.mean(), i - 0.3, i + 0.3, color="black", lw=1.5)
        ax.set_xticks(range(len(ORDRE_BRAS)), [b.replace("FT ", "FT\n") for b in ORDRE_BRAS], fontsize=8)
        ax.set_title(f"n = {budget}")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("RMSE de test (moyenne des 3 graines)")
    fig.tight_layout()
    sauver_figure(fig, "lstm_dispersion_tirages.png")


def analyser_regimes() -> None:
    """A4.4 : ce que « stratifier par régime » peut vouloir dire au niveau d'un moteur FD002.
    Chaque moteur vole dans les 6 conditions ; s'il les visite tous dans les mêmes proportions,
    stratifier les moteurs sur leur temps passé par condition ne change rien au tirage."""
    from transfert.lstm_fd002 import descripteurs_moteurs

    data = build_transfer_data(source="FD001", target="FD002")
    pool = np.asarray(data.target.units["pool"])
    train = load_subset("FD002").train
    train = train[train["unit"].isin(pool)].assign(condition=lambda d: assign_conditions(d))
    effectifs = pd.crosstab(train["unit"], train["condition"])
    chi2, p, ddl, _ = stats.chi2_contingency(effectifs)
    parts = effectifs.div(effectifs.sum(axis=1), axis=0)
    desc = descripteurs_moteurs().loc[pool]
    tab = pd.DataFrame({"part_des_cycles": effectifs.sum() / effectifs.to_numpy().sum(),
                        "ecart_type_entre_moteurs": parts.std(ddof=1),
                        "moteurs_tombant_en_panne": desc["regime_panne"].value_counts()}).fillna(0)
    tab.index.name = "condition"
    sauver_tableau(tab.reset_index(), "a44_regimes_fd002.csv")
    duree = desc["duree_de_vie"]
    resume["regimes"] = {"tableau": tab.round(4).reset_index().to_dict("records"), "chi2": chi2, "ddl": int(ddl),
                         "p": p, "n_moteurs": len(pool),
                         "duree_de_vie": {"min": int(duree.min()), "mediane": float(duree.median()),
                                          "max": int(duree.max())}}
    print(f"  régimes FD002 : χ²({ddl}) = {chi2:.1f}, p = {p:.3f} sur {len(pool)} moteurs")


def analyser_conditions(r: pd.DataFrame) -> None:
    """RMSE par condition de vol du dernier cycle observé des moteurs de test FD002 : la
    normalisation par condition laisse-t-elle une erreur propre aux régimes absents de FD001 ?"""
    test = load_subset("FD002").test.copy()
    test["condition"] = assign_conditions(test)
    condition = test.sort_values("cycle").groupby("unit").tail(1).set_index("unit")["condition"]

    zs = lire(ZS, "predictions")
    zs = zs[(zs["modele"] == "LSTM") & (zs["evalue_sur"] == "FD002")].assign(groupe=lambda d: d["bras"])
    p = lire(LSTM / "principal", "predictions").join(r.set_index("tache")[["bras", "budget"]], on="tache")
    p = p[p["budget"].isin([5, 20])].assign(groupe=lambda d: d["bras"] + ", n = " + d["budget"].astype(str))
    tout = pd.concat([zs, p], ignore_index=True)
    tout["condition"] = tout["moteur"].map(condition)
    tout["e2"] = erreur_plafonnee(tout) ** 2
    tab = tout.groupby(["groupe", "condition"])["e2"].mean().pow(0.5).unstack("condition")
    tab.columns = [f"condition {c}" for c in tab.columns]
    tab["toutes"] = tout.groupby("groupe")["e2"].mean().pow(0.5)
    effectifs = condition.value_counts().sort_index()
    sauver_tableau(tab.reset_index(), "lstm_erreur_par_condition.csv")
    resume["erreur_par_condition"] = {"tableau": tab.round(3).reset_index().to_dict("records"),
                                      "moteurs_par_condition": effectifs.to_dict()}


def analyser_protocole_realiste(r: pd.DataFrame) -> None:
    """Sans validation cible : on arrête chaque bras à un nombre de pas fixé à l'avance.
    Le pas est choisi par bras sur la *validation* moyenne des trajectoires (n <= 20), puis
    appliqué à tous les tirages ; on compare au choix du meilleur point de validation de chaque run."""
    traj = lire(LSTM / "principal", "trajectoires")
    meta = r.set_index("tache")[["bras", "budget", "tirage", "graine"]]
    traj = traj.join(meta, on="tache")
    traj = traj[traj["budget"] <= 20]
    lignes = []
    for bras, g in traj.groupby("bras"):
        grille = np.unique(g["pas"])
        grille = grille[grille <= g.groupby("tache")["pas"].max().min()]
        # RMSE de validation interpolé à chaque pas de la grille, moyenné sur tous les runs n <= 20
        def au_pas(df, colonne, s):
            return df.groupby("tache").apply(lambda t: np.interp(s, t["pas"], t[colonne]), include_groups=False)
        candidats = np.unique(np.linspace(grille.min(), grille.max(), 40).round())
        val_moy = [au_pas(g, "rmse_val", s).mean() for s in candidats]
        s_fixe = float(candidats[int(np.argmin(val_moy))])
        test_fixe = au_pas(g, "rmse_test", s_fixe).rename("rmse_test_pas_fixe")
        sel = r[r["tache"].isin(test_fixe.index)].set_index("tache")
        joint = sel.join(test_fixe)
        for budget, gb in joint.groupby("budget"):
            a = gb.groupby("tirage")["rmse_capped"].mean()
            b = gb.groupby("tirage")["rmse_test_pas_fixe"].mean()
            lignes.append({"bras": bras, "budget": budget, "pas_fixe": s_fixe,
                           "rmse_arret_validation": a.mean(), "rmse_pas_fixe": b.mean(),
                           "ecart": b.mean() - a.mean(), "ic_ecart": ic_student(b - a)[1]})
    tab = pd.DataFrame(lignes)
    sauver_tableau(tab, "lstm_protocole_sans_validation.csv")
    resume["protocole_sans_validation"] = tab.round(4).to_dict("records")


def analyser_echantillonnage(r_principal: pd.DataFrame) -> None:
    fichier = LSTM / "echantillonnage_resultats.csv"
    if not fichier.exists():
        print("  (phase echantillonnage absente)")
        return
    e = lire(LSTM / "echantillonnage", "resultats")
    base = r_principal[r_principal["bras"].isin(e["bras"].unique()) & r_principal["budget"].isin(e["budget"].unique())]
    base = base[base["graine"].isin(e["graine"].unique())]
    tout = pd.concat([base, e], ignore_index=True)
    lignes = []
    for (bras, budget, methode), g in tout.groupby(["bras", "budget", "echantillonnage"]):
        t = g.groupby("tirage")["rmse_capped"].mean()
        moy, demi = ic_student(t)
        ref = tout[(tout["bras"] == bras) & (tout["budget"] == budget) & (tout["echantillonnage"] == "aleatoire")]
        tr = ref.groupby("tirage")["rmse_capped"].mean()
        p_moy = stats.ttest_ind(t, tr, equal_var=False).pvalue if methode != "aleatoire" else np.nan
        p_var = stats.levene(t, tr, center="median").pvalue if methode != "aleatoire" else np.nan
        lignes.append({"bras": bras, "budget": budget, "echantillonnage": methode, "moyenne": moy, "ic": demi,
                       "std_tirages": t.std(ddof=1), "pire_tirage": t.max(), "p_moyenne_vs_aleatoire": p_moy,
                       "p_variance_vs_aleatoire": p_var})
    tab = pd.DataFrame(lignes)
    for colonne in ("p_moyenne_vs_aleatoire", "p_variance_vs_aleatoire"):
        tab[colonne + "_holm"] = np.nan
        for methode, g in tab[tab["echantillonnage"] != "aleatoire"].groupby("echantillonnage"):
            tab.loc[g.index, colonne + "_holm"] = holm(g[colonne].tolist())
    sauver_tableau(tab, "lstm_echantillonnage.csv")
    resume["echantillonnage"] = tab.round(4).to_dict("records")

    # Test global, fixé à l'avance : écart moyen (stratifié − aléatoire) sur tous les budgets, par
    # permutation des étiquettes de méthode à l'intérieur de chaque budget.
    rng = np.random.default_rng(0)
    globaux = []
    for bras in e["bras"].unique():
        for methode in [m for m in e["echantillonnage"].unique() if m != "aleatoire"]:
            groupes = []
            for budget in sorted(e["budget"].unique()):
                g = tout[(tout["bras"] == bras) & (tout["budget"] == budget)]
                a = g[g["echantillonnage"] == methode].groupby("tirage")["rmse_capped"].mean().to_numpy()
                b = g[g["echantillonnage"] == "aleatoire"].groupby("tirage")["rmse_capped"].mean().to_numpy()
                groupes.append((a, b))
            obs = np.mean([a.mean() - b.mean() for a, b in groupes])
            nul = np.empty(N_BOOT)
            for i in range(N_BOOT):
                ecarts = []
                for a, b in groupes:
                    perm = rng.permutation(np.concatenate([a, b]))
                    ecarts.append(perm[:len(a)].mean() - perm[len(a):].mean())
                nul[i] = np.mean(ecarts)
            globaux.append({"bras": bras, "echantillonnage": methode, "ecart_moyen": obs,
                            "p_permutation": float((np.abs(nul) >= abs(obs)).mean())})
    globaux = pd.DataFrame(globaux)
    sauver_tableau(globaux, "lstm_echantillonnage_global.csv")
    resume["echantillonnage_global"] = globaux.round(4).to_dict("records")

    noms = {"aleatoire": "aléatoire", "regime_panne": "stratifié régime de panne", "duree_de_vie": "stratifié durée de vie"}
    couleurs = {"aleatoire": "#7f7f7f", "regime_panne": "#1f9bd7", "duree_de_vie": "#e07b00"}
    bras_list = list(e["bras"].unique())
    fig, axes = plt.subplots(1, len(bras_list), figsize=(13, 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, bras in zip(axes, bras_list):
        budgets = sorted(tab["budget"].unique())
        for k, methode in enumerate(noms):
            tb = tab[(tab["bras"] == bras) & (tab["echantillonnage"] == methode)].set_index("budget").reindex(budgets)
            x = np.arange(len(budgets)) + (k - 1) * 0.25
            ax.errorbar(x, tb["moyenne"], yerr=tb["ic"], fmt="o", color=couleurs[methode], capsize=3, label=noms[methode])
            ax.scatter(x, tb["pire_tirage"], marker="v", color=couleurs[methode], s=22, alpha=0.6)
        ax.set_xticks(np.arange(len(budgets)), [f"n = {b}" for b in budgets])
        ax.set_title(bras)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("RMSE de test (cycles)\n● moyenne ± IC 95 %   ▼ pire tirage")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    sauver_figure(fig, "lstm_echantillonnage.png")


def analyser_normalisation(r_principal: pd.DataFrame) -> None:
    fichier = LSTM / "normalisation_resultats.csv"
    if not fichier.exists():
        print("  (phase normalisation absente)")
        return
    n = lire(LSTM / "normalisation", "resultats")
    bras = n["bras"].iloc[0]
    base = r_principal[(r_principal["bras"] == bras) & r_principal["budget"].isin(n["budget"].unique())]
    lignes = []
    for budget in sorted(n["budget"].unique()):
        a = base[base["budget"] == budget].set_index(["tirage", "graine"])["rmse_capped"]
        b = n[n["budget"] == budget].set_index(["tirage", "graine"])["rmse_capped"]
        d = (b - a).dropna().groupby(level="tirage").mean()
        moy, demi = ic_student(d)
        lignes.append({"bras": bras, "budget": budget, "rmse_non_etiquetes": a.groupby(level="tirage").mean().mean(),
                       "rmse_etiquetes_seuls": b.groupby(level="tirage").mean().mean(), "ecart": moy, "ic": demi,
                       "p_wilcoxon": stats.wilcoxon(d).pvalue if len(d) >= 5 else np.nan})
    tab = pd.DataFrame(lignes)
    tab["p_holm"] = holm(tab["p_wilcoxon"].fillna(1).tolist())
    sauver_tableau(tab, "lstm_normalisation.csv")
    resume["normalisation"] = tab.round(4).to_dict("records")


# ======================================================================================

def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    figure_ecart_domaines()
    analyser_zero_shot()
    analyser_regimes()
    r = lire(ZS, "resultats")
    lstm = r[r["modele"] == "LSTM"]
    zs = lstm[(lstm["bras"] == "sans adaptation") & (lstm["evalue_sur"] == "FD002")]["rmse_capped"]
    ref = lstm[(lstm["bras"] == "cible complète") & (lstm["evalue_sur"] == "FD002")]["rmse_capped"]
    refs = {"zs_lstm": {"moyenne": zs.mean(), "std": zs.std()}, "ref_lstm": {"moyenne": ref.mean(), "std": ref.std()}}
    if (LSTM / "principal_resultats.csv").exists():
        analyser_lstm(refs)
    (SORTIE / "resume.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False, default=float),
                                        encoding="utf-8")
    print(f"\nÉcrit : {SORTIE / 'resume.json'}")


if __name__ == "__main__":
    main()
