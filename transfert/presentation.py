"""Diaporama du Lot 4, sur le modèle de Benchmark_FD001_resultats.pptx (Lot 3).

Lit results/lot4/analyse/resume.json et les figures produites par transfert/analyse.py ;
écrit Lot4_Transfert_resultats.pptx à la racine du dépôt.

    python transfert/analyse.py
    python transfert/presentation.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from transfert.analyse import ORDRE_BRAS, ORDRE_MODELES, SEUIL_PROCHE, SORTIE  # noqa: E402
from transfert.commun import RACINE  # noqa: E402
from transfert.diapos import Deck, fr, pm  # noqa: E402

MODELE = RACINE / "Benchmark_FD001_resultats.pptx"
FICHIER = RACINE / "Lot4_Transfert_resultats.pptx"
PIED = "Lot 4 — Transfert FD001"

R = json.loads((SORTIE / "resume.json").read_text(encoding="utf-8"))


def table(cle: str) -> pd.DataFrame:
    return pd.DataFrame(R[cle])


def fig(nom: str) -> Path:
    return SORTIE / nom


def pct(x: float) -> str:
    return f"{fr(100 * x, 0)} %"


def nom(bras: str) -> str:
    return bras[0].upper() + bras[1:]


def lr_txt(lr: float) -> str:
    """1e-4 -> 10⁻⁴, 3e-5 -> 3·10⁻⁵."""
    exposant = math.floor(math.log10(lr) + 1e-9)
    mantisse = round(lr / 10 ** exposant)
    puissance = "10" + str(exposant).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return puissance if mantisse == 1 else f"{mantisse}·{puissance}"


def p_txt(p: float) -> str:
    if p != p:
        return "—"
    return "< 0,001" if p < 0.001 else fr(p, 3)


# ======================================================================================
# 01 — Protocole
# ======================================================================================

def section_protocole(d: Deck) -> None:
    d.contenu("01", "Ce que mesure le Lot 4",
              "Un modèle appris sur une flotte peut-il servir sur une autre, et avec combien de moteurs étiquetés ?",
              ["Source : **FD001**, 100 moteurs, une condition de vol, un mode de panne (HPC). "
               "Ce sont les modèles du Lot 3, réentraînés à l’identique.",
               "Cibles : **FD002** (6 conditions de vol, 1 mode), **FD003** (1 condition, 2 modes : HPC et fan), "
               "**FD004** (6 conditions, 2 modes).",
               "A4.1 — les 5 modèles appliqués **sans adaptation** aux trois cibles.",
               "A4.2 à A4.4 — le **LSTM** adapté à FD002 avec 1 à 208 moteurs étiquetés : quelles couches "
               "réentraîner, combien de moteurs, et comment les choisir.",
               "Même entrée que le Lot 3 : 30 derniers cycles × 24 variables, RUL plafonnée à 125, mêmes "
               "moteurs de test officiels. Les résultats du Lot 3 ne sont pas modifiés ; ceux du Lot 4 sont "
               "dans results/lot4."], taille=16)

    d.deux("01", "Règles communes du Lot 4",
           "Ce qui est appris de la cible, et ce qui ne l’est jamais",
           ["**Normalisation par condition de vol**, ajustée sur les moteurs cibles **sans étiquette**.",
            "Un exploitant dispose des capteurs de sa flotte bien avant d’en connaître les pannes : utiliser "
            "ces moyennes n’emprunte aucune RUL.",
            "Elle est indispensable : 5 des 6 conditions de FD002 et FD004 n’existent pas dans FD001, une "
            "normalisation source n’y est pas définie.",
            "Les 52 moteurs de validation cibles (20 %) et le test ne servent jamais à la normalisation "
            "des fenêtres d’apprentissage."],
           ["**Unité statistique : le tirage des moteurs.** Chaque budget est répété sur 3 à 10 tirages "
            "(≥ 5 dès n ≤ 50, exigence ES07), chacun avec 3 graines.",
            "Intervalles à 95 % de Student sur les moyennes par tirage ; tests appariés corrigés de Holm "
            "quand plusieurs budgets sont testés.",
            "Taux d’apprentissage et bras retenus sur la **validation**, avec des tirages réservés (100 à "
            "102) distincts de ceux évalués.",
            "Le test n’est lu qu’à la fin : il ne choisit ni époque, ni réglage, ni bras."], taille=14)

    d.image_texte("01", "Ce qui change d’une flotte à l’autre", fig("a41_capteurs_par_domaine.png"),
                  ["Capteurs après normalisation par condition de vol, en fonction de la RUL réelle (moteurs "
                   "d’entraînement de chaque jeu ; trait : médiane, bande : quartiles).",
                   "**FD002 ressemble à FD001** une fois chaque condition recentrée : l’écart vient surtout des "
                   "conditions de vol.",
                   "**FD003 et FD004 ajoutent l’usure du fan.** Certains capteurs n’évoluent plus comme dans FD001 : "
                   "dispersion bien plus large de s7, s12 et s15 près de la panne, s9 qui monte davantage.",
                   "Un modèle FD001 n’a appris que la signature de la panne HPC."], part_image=0.60, taille=13)


# ======================================================================================
# 02 — A4.1 sans adaptation
# ======================================================================================

def section_zero_shot(d: Deck) -> None:
    repro = table("reproduction").set_index("modele").reindex(ORDRE_MODELES)
    d.tableau("02", "Les modèles source : Lot 4 contre Lot 3",
              ["Modèle", "RMSE FD001 Lot 3", "RMSE FD001 Lot 4", "Écart", "p (Welch)"],
              [[m, pm(r.lot3_moy, r.lot3_std), pm(r.lot4_moy, r.lot4_std), fr(r.ecart, 2, True), fr(r.p_welch, 2)]
               for m, r in repro.iterrows()],
              ["Les modèles transférés sont réentraînés sur FD001 avec les hyperparamètres et les graines du "
               "Lot 3 (même découpage, empreinte de configuration 8806bfe95b4f). Aucun écart n’est "
               "significatif. Le LSTM et le Transformer se reproduisent à 0,01 cycle près.",
               "XGBoost s’écarte de 0,45 cycle, sans que ce soit significatif : le Lot 4 l’entraîne sur 1 thread "
               "(contre 24 au Lot 3) pour lancer plusieurs modèles en parallèle, et XGBoost n’est pas reproductible "
               "au bit près d’un nombre de threads ou d’une machine à l’autre. Les chiffres du Lot 3 restent ceux "
               "du benchmark FD001."], largeurs=[1.3, 1.4, 1.4, 0.8, 0.9])

    d.image("02", "RMSE de test, sans adaptation", fig("a41_zero_shot_barres.png"),
            ["Barres pâles : le même modèle entraîné sur toute la cible (208 moteurs FD002, 80 FD003, 199 FD004), "
             "la meilleure performance atteignable. Barres foncées : le modèle FD001 appliqué tel quel. "
             "Points : une graine. Tous les modèles perdent, mais pas autant : XGBoost perd environ 4 cycles, "
             "les MLP, TCN et Transformer 12 à 20."], hauteur_legende=800000)

    zs = table("zero_shot")
    lignes = []
    for m in ORDRE_MODELES:
        ligne = [m]
        for cible in ("FD002", "FD003", "FD004"):
            z = zs[(zs.modele == m) & (zs.cible == cible)].iloc[0]
            ligne += [pm(z.rmse_zs, z.rmse_zs_std, 1), f"×{fr(z.ratio, 2)}"]
        lignes.append(ligne)
    d.tableau("02", "Toutes les cibles, en cycles",
              ["Modèle", "FD002", "vs cible", "FD003", "vs cible", "FD004", "vs cible"], lignes,
              ["RMSE de test sans adaptation (moyenne ± écart-type des 3 graines). « vs cible » : rapport au même "
               "modèle entraîné sur toute la cible. Ligne teintée : meilleur sur les trois cibles.",
               "XGBoost garde le premier rang partout et perd le moins (×1,26 à ×1,29). Le LSTM est deuxième "
               "partout (×1,47 à ×1,63). Le MLP, le TCN et le Transformer doublent presque leur erreur."],
              surligner={0}, largeurs=[1.3, 1.2, 0.8, 1.2, 0.8, 1.2, 0.8])

    ec = table("zero_shot_ecart_meilleur")
    lignes = []
    for m in ORDRE_MODELES[1:]:
        ligne = [m]
        for cible in ("FD002", "FD003", "FD004"):
            e = ec[(ec.modele == m) & (ec.cible == cible)].iloc[0]
            ligne.append(f"{fr(e.ecart, 1, True)}  [{fr(e.ic_bas, 1, True)} ; {fr(e.ic_haut, 1, True)}]")
        lignes.append(ligne)
    cl = table("classements")
    tau = {c: cl[(cl.cible == c) & (cl.comparaison == "FD001 vs sans adaptation")].kendall_tau.iloc[0]
           for c in ("FD002", "FD003", "FD004")}
    tau_ref = {c: cl[(cl.cible == c) & (cl.comparaison == "FD001 vs cible complète")].kendall_tau.iloc[0]
               for c in ("FD002", "FD003", "FD004")}
    etendue = zs.groupby("cible")["rmse_ref"].agg(lambda s: s.max() - s.min())
    d.tableau("02", "Écart à XGBoost, sans adaptation",
              ["Modèle", "FD002", "FD003", "FD004"], lignes,
              ["Écart de RMSE à XGBoost et intervalle à 95 % : bootstrap apparié sur les moteurs de test "
               "(10 000 tirages), erreur de chaque moteur moyennée sur les 3 graines. Tous les écarts sont "
               "significatifs : sans adaptation, XGBoost est le meilleur candidat.",
               f"Le classement FD001 prédit bien celui du transfert (τ de Kendall {fr(tau['FD002'], 1)} sur FD002, "
               f"{fr(tau['FD003'], 1)} sur FD003, {fr(tau['FD004'], 1)} sur FD004), mais pas celui des modèles "
               f"entraînés sur la cible (τ {fr(tau_ref['FD002'], 1)}, {fr(tau_ref['FD003'], 1)}, "
               f"{fr(tau_ref['FD004'], 1)}), entre lesquels l’écart est faible : {fr(etendue['FD002'], 1)}, "
               f"{fr(etendue['FD003'], 1)} et {fr(etendue['FD004'], 1)} cycles du meilleur au moins bon."],
              largeurs=[1.3, 1.6, 1.6, 1.6])

    def liste(champ: str, cible: str, signe: bool = False) -> list[str]:
        z = zs[zs.cible == cible].set_index("modele").reindex(ORDRE_MODELES)
        return [f"{m}   {fr(r[champ], 1, signe)}   (cible complète {fr(r[champ.replace('_zs', '_ref')], 1, signe)})"
                for m, r in z.iterrows()]
    f2 = zs[zs.cible == "FD002"].set_index("modele")
    facteur = f2["critique_zs"] / f2["critique_ref"]
    retard = zs[zs.cible.isin(["FD003", "FD004"])]
    en_avance = retard[retard.biais_zs <= 0]
    exceptions = ", ".join(f"{l.modele} sur {l.cible} ({fr(l.biais_zs, 1, True)})" for l in en_avance.itertuples())
    retard = retard[retard.biais_zs > 0]
    d.deux("02", "Près de la panne, et sens de l’erreur",
           "FD002, sans adaptation : RMSE des moteurs dont la RUL réelle est ≤ 50 cycles, et biais sur tout le test",
           ["**Erreur quand la RUL réelle est ≤ 50**", *liste("critique_zs", "FD002"),
            f"Sans adaptation, l’erreur près de la panne est multipliée par {fr(facteur.min(), 1)} "
            f"({facteur.idxmin()}) à {fr(facteur.max(), 1)} ({facteur.idxmax()}) : c’est la zone où la "
            "maintenance se décide."],
           ["**Biais : prédit − réel**", *liste("biais_zs", "FD002", True),
            "Un biais positif annonce la panne trop tard. Sur FD003 et FD004, les modèles transférés sont en "
            f"retard ({fr(retard.biais_zs.min(), 0, True)} à {fr(retard.biais_zs.max(), 0, True)} cycles)"
            + (f", sauf {exceptions}" if exceptions else "") + " : l’usure du fan ne fait pas bouger les capteurs "
            "appris sur FD001, le moteur paraît plus sain qu’il ne l’est."], taille=13)

    bpr = table("biais_par_rul").set_index(["evalue_sur", "modele"])
    l25 = bpr.xs("LSTM", level="modele")["0-25"]
    d.image_texte("02", "LSTM : RUL prédite contre RUL réelle", fig("a41_predictions_lstm.png"),
                  ["Chaque point est un moteur de test, moyenne des 3 graines.",
                   "**En haut** : le LSTM FD001 appliqué tel quel. **En bas** : le même réseau entraîné sur toute "
                   "la cible.",
                   "Sans adaptation, le nuage s’écarte de la diagonale surtout **près de la panne** : pour les "
                   f"moteurs à moins de 25 cycles de la panne, la RUL est surestimée de {fr(l25['FD002'], 0)} "
                   f"(FD002), {fr(l25['FD003'], 0)} (FD003) et {fr(l25['FD004'], 0)} cycles (FD004) en moyenne.",
                   "Trait rouge : plafond d’entraînement à 125 cycles. Le RMSE des titres est celui de la "
                   "prédiction moyenne des 3 graines, un peu plus bas que la moyenne des RMSE des tableaux."],
                  part_image=0.66, taille=13)

    pres = bpr["0-25"]
    loin = bpr[">125"]
    sous = ", ".join(f"{m} sur {c} ({fr(v, 0, True)})" for (c, m), v in pres[pres <= 0].items())
    d.image("02", "Le transfert se trompe d’abord près de la panne", fig("a41_biais_par_rul.png"),
            [f"Erreur moyenne par tranche de RUL réelle. Sous 25 cycles, {(pres > 0).sum()} couples modèle–cible sur "
             f"{len(pres)} surestiment la RUL (jusqu’à {fr(pres.max(), 0, True)} cycles)"
             + (f" ; exception : {sous}" if sous else "") + ". Au-delà de 125 cycles, "
             f"{(loin < 0).sum()} sur {len(loin)} la sous-estiment (jusqu’à {fr(loin.min(), 0, True)}) : sans "
             "adaptation, les prédictions sont tassées vers le milieu de l’échelle. "
             f"XGBoost est le moins biaisé près de la panne ({fr(pres.xs('XGBoost', level='modele').min(), 0, True)} "
             f"à {fr(pres.xs('XGBoost', level='modele').max(), 0, True)} cycles)."],
            hauteur_legende=800000)

    norm = table("fd003_normalisation").set_index("modele").reindex(ORDRE_MODELES)
    bornes = table("bornes_predictions")
    def borne(m, bras, cible):
        b = bornes[(bornes.modele == m) & (bornes.bras == bras) & (bornes.evalue_sur == cible)].iloc[0]
        return f"{fr(b.pred_min, 0)} à {fr(b.pred_max, 0)}"
    d.tableau("02", "FD003 : normalisation source ou cible ?",
              ["Modèle", "Stats cible (non étiquetée)", "Stats FD001", "Prédictions, stats FD001",
               "Prédictions, stats cible"],
              [[m, pm(r.rmse_stats_cible, r.rmse_stats_cible_std, 1), pm(r.rmse_stats_source, r.rmse_stats_source_std, 1),
                borne(m, "sans adaptation (normalisation source)", "FD003"), borne(m, "sans adaptation", "FD003")]
               for m, r in norm.iterrows()],
              ["FD003 a la même condition de vol que FD001 : on peut y appliquer la normalisation de FD001. RMSE de "
               "test sans adaptation, et plage des RUL prédites (cycles ; le plafond d’entraînement est 125).",
               f"Avec les statistiques FD001, les réseaux s’effondrent (TCN : {fr(norm.loc['TCN', 'rmse_stats_source'], 0)}"
               f" de RMSE, jusqu’à {fr(bornes[(bornes.modele == 'TCN') & (bornes.evalue_sur == 'FD003') & (bornes.bras == 'sans adaptation (normalisation source)')].pred_max.iloc[0], 0)}"
               " cycles prédits) : ils extrapolent hors du domaine vu. Un ensemble d’arbres ne "
               "produit que des valeurs proches de celles vues à l’entraînement : il sature au lieu d’extrapoler, d’où "
               "la robustesse de XGBoost. Recaler les capteurs sur la flotte cible, sans étiquette, supprime "
               "l’effondrement, sans combler l’écart."],
              largeurs=[1.2, 1.3, 1.3, 1.3, 1.3], taille=12)

    bz = bornes[bornes.bras == "sans adaptation"]
    hors = bz.groupby("modele")["part_hors_bornes"].mean()
    d.contenu("02", "Pourquoi poursuivre avec le LSTM",
              "XGBoost transfère mieux sans adaptation ; le LSTM est le meilleur réseau et le seul à poser la question des couches",
              [f"**Meilleur réseau sans adaptation** sur les trois cibles : 5 à 10 cycles de moins que le MLP, le TCN "
               f"et le Transformer, à {fr(ec[(ec.modele == 'LSTM')].ecart.min(), 1)}–"
               f"{fr(ec[(ec.modele == 'LSTM')].ecart.max(), 1)} cycles de XGBoost.",
               f"**Prédictions bornées** : {pct(hors['LSTM'])} hors de [0 ; 137] contre {pct(hors['TCN'])} pour le "
               f"TCN et {pct(hors['Transformer'])} pour le Transformer. Son erreur est un biais près de la panne, "
               "pas une extrapolation erratique : c’est ce qu’un réajustement corrige.",
               "**Une architecture découpable** : 3 couches LSTM qui lisent la séquence, puis une tête qui "
               "décide. Geler les premières et réentraîner les dernières (ES05) a un sens précis ; un ensemble "
               "d’arbres n’a pas de couches à geler.",
               "**À égalité avec XGBoost sur FD001** (Lot 3 : +1,08 cycle, non significatif), et meilleur modèle "
               "entraîné sur toute la cible FD002 (14,62).",
               "Cible de l’adaptation : **FD002**, fixée par le plan (A4.2). Elle isole un seul changement, les "
               "conditions de vol, à mode de panne égal, et offre la plus grande flotte d’adaptation (208 moteurs)."],
              taille=15)


# ======================================================================================
# 03-06 — LSTM FD001 -> FD002
# ======================================================================================

def courbe() -> pd.DataFrame:
    return table("courbe")


def valeur(c: pd.DataFrame, bras: str, budget: int, champ: str = "moyenne") -> float:
    s = c[(c.bras == bras) & (c.budget == budget)]
    return float(s[champ].iloc[0]) if len(s) else float("nan")


def section_bras(d: Deck) -> None:
    lr = R["lr_choisis"]
    cout = table("cout")
    params = cout.groupby("bras")["parametres"].first()
    description = {"cible seule": ("poids aléatoires", "tout le réseau"), "FT complet": ("LSTM FD001", "tout le réseau"),
                   "FT partiel": ("LSTM FD001", "3e couche LSTM + tête"),
                   "FT tête": ("LSTM FD001", "tête seule (64 → 32 → 1)")}
    d.tableau("03", "Quatre façons d’adapter le LSTM",
              ["Bras", "Point de départ", "Ce qui est réentraîné", "Paramètres entraînés", "Taux retenu"],
              [[nom(b), *description[b], f"{int(params[b]):,}".replace(",", " "), lr_txt(lr[b])] for b in ORDRE_BRAS],
              ["« Cible seule » mesure ce que les n moteurs FD002 apprennent sans aide : c’est la ligne de base du "
               "transfert. Les trois fine-tunings (FT) partent du LSTM FD001 de la même graine et gèlent de moins "
               "en moins de couches (ES05). Avec le LSTM gelé, il reste en mode évaluation : seule la tête apprend.",
               "Taux d’apprentissage choisi par bras sur la validation FD002 (grille 10⁻⁴ à 3·10⁻³, prolongée tant "
               "que l’optimum en est un bord ; n = 5 et 50 ; tirages réservés 100–102), puis fixé pour toutes les "
               "expériences."],
              largeurs=[1.1, 1.2, 1.6, 1.2, 0.9], taille=13)

    d.deux("03", "Entraîner avec très peu de moteurs",
           "Les choix qui rendent les budgets comparables, et pourquoi",
           ["**Assez de pas, quel que soit n.** Un moteur donne environ 170 fenêtres, soit 2 lots : 30 époques ne "
            "feraient que 60 pas. Chaque run fait au moins 30 époques et 500 pas.",
            "**Validation tous les 50 pas environ**, sur les 52 moteurs de validation FD002, fixes pour tous les "
            "tirages : la courbe d’apprentissage est comparable d’un budget à l’autre.",
            "**n ≤ 20** : trajectoire complète, on garde le meilleur point de validation. **n ≥ 50** : arrêt après "
            "7 validations sans progrès, comme au Lot 3."],
           ["**Tirages emboîtés** : les 5 moteurs du tirage t contiennent ses 2 moteurs, eux-mêmes inclus dans "
            "ses 10. La courbe mesure l’effet d’ajouter des moteurs, pas celui d’en changer.",
            "**10 tirages** pour n ≤ 20, 5 pour n = 50, 3 pour n = 100, 1 pour n = 208 (tout le réservoir), "
            "chacun avec les graines 1, 2, 3 ; la graine g part du LSTM FD001 de graine g.",
            "**Mêmes tirages et graines pour les quatre bras** : les écarts entre bras sont appariés.",
            "RMSE de test enregistré à chaque validation sans jamais servir de critère : il permet d’évaluer après "
            "coup un protocole sans validation cible (section 06)."], taille=13)

    tab = table("lr_tableau")
    taux = sorted(tab.lr.unique())
    lignes = []
    for b in ORDRE_BRAS:
        t = tab[tab.bras == b].set_index("lr")["moyenne"]
        lignes.append([nom(b)] + [("—" if not any(abs(x - v) < 1e-12 for v in t.index) else
                                   fr(t[min(t.index, key=lambda v: abs(v - x))], 2)
                                   + (" ◆" if abs(x - lr[b]) < 1e-12 else "")) for x in taux])
    d.tableau("03", "Choix du taux d’apprentissage, sur la validation",
              ["Bras", *map(lr_txt, taux)], lignes,
              ["RMSE de validation FD002, moyenne des budgets n = 5 et n = 50, chacun moyenné sur 3 tirages réservés "
               "(graine 1). ◆ : taux retenu. Grille de base 10⁻⁴ à 3·10⁻³ ; quand l’optimum tombait sur un bord, elle "
               "a été prolongée d’un cran jusqu’à obtenir un optimum intérieur (— : non testé). Le détail par budget "
               "est dans results/lot4/analyse/lstm_selection_lr.csv.",
               "Le FT complet préfère un taux 30 fois plus faible que la cible seule : il s’agit d’ajuster le réseau "
               "FD001, pas de l’effacer. Le FT tête, qui n’entraîne que 2 113 paramètres, supporte un taux élevé et y "
               "est peu sensible."],
              largeurs=[1.3, *[1.0] * len(taux)], taille=11, hauteur_ligne=450000, taille_legende=12)


def section_frugalite(d: Deck) -> None:
    c = courbe()
    ref, zs = R["reference_cible_complete"], R["zero_shot_lstm"]
    seuil = SEUIL_PROCHE * ref["moyenne"]
    d.image("04", "Courbe de frugalité", fig("lstm_courbe_frugalite.png"),
            [f"RMSE de test FD002, moyenne des tirages et intervalle à 95 %. Pointillé noir : LSTM FD001 sans adaptation "
             f"({fr(zs['moyenne'], 1)}). Vert : toutes les données, la cible seule sur les {ref['n_moteurs']} moteurs "
             f"({fr(ref['moyenne'], 1)}), et seuil « proche » à +10 % ({fr(seuil, 1)}) (ES06, EU02)."],
            hauteur_legende=520000)

    budgets = sorted(c.budget.unique())
    lignes = []
    for b in budgets:
        ligne = [str(b)]
        best = min(valeur(c, x, b) for x in ORDRE_BRAS)
        for bras in ORDRE_BRAS:
            m, ic = valeur(c, bras, b), valeur(c, bras, b, "ic")
            t = f"{fr(m, 1)} ± {fr(ic, 1)}" if ic == ic else fr(m, 1)
            ligne.append(t + (" ◆" if m == best else ""))
        lignes.append(ligne)
    n_tir = c.groupby("budget")["n_tirages"].first()
    d.tableau("04", "RMSE de test par budget, en cycles",
              ["Moteurs FD002", *map(nom, ORDRE_BRAS)], lignes,
              [f"Moyenne ± demi-intervalle à 95 % sur les tirages ({', '.join(f'{int(n_tir[b])}' for b in budgets)} "
               f"tirages ; 3 graines chacun). ◆ : meilleur bras du budget. À {ref['n_moteurs']} moteurs, un seul "
               "tirage (tout le réservoir) : l’intervalle ne porte que sur les graines. Pour comparaison, LSTM de A4.1 "
               f"entraîné sur toute la cible avec le protocole du Lot 3 : {pm(R['reference_a41']['moyenne'], R['reference_a41']['std'])} ; "
               f"sans adaptation : {pm(zs['moyenne'], zs['std'])}."],
              largeurs=[1.0, 1.3, 1.3, 1.3, 1.3], taille=12, hauteur_ligne=400000)

    gain = table("gain_transfert")
    lignes = []
    for b in budgets:
        ligne = [str(b)]
        for bras in [x for x in ORDRE_BRAS if x != "cible seule"]:
            g = gain[(gain.bras == bras) & (gain.budget == b)]
            if g.empty:
                ligne.append("—")
                continue
            g = g.iloc[0]
            etoile = " *" if g.p_t_holm < 0.05 else ""
            ligne.append(f"{fr(g.gain, 1, True)} ± {fr(g.ic, 1)}{etoile}" if g.ic == g.ic else fr(g.gain, 1, True))
        lignes.append(ligne)
    d.image("04", "Ce que le transfert fait gagner", fig("lstm_gain_transfert.png"),
            ["RMSE de la cible seule moins RMSE du fine-tuning, au même tirage et à la même graine (positif : le "
             "transfert aide). Intervalle à 95 % sur les tirages ; * : significatif après correction de Holm sur "
             "les budgets (test t apparié, confirmé par Wilcoxon)."], hauteur_legende=520000)
    d.tableau("04", "Gain du transfert sur la cible seule, en cycles",
              ["Moteurs FD002", *[x for x in ORDRE_BRAS if x != "cible seule"]], lignes,
              ["Gain moyen ± demi-intervalle à 95 % (apparié par tirage). * : p < 0,05 après correction de Holm sur "
               "les budgets. Le tableau complet (p bruts, Wilcoxon, part des runs gagnants) est dans "
               "results/lot4/analyse/lstm_gain_transfert.csv."],
              largeurs=[1.0, 1.5, 1.5, 1.5], taille=12, hauteur_ligne=400000)

    ns = table("budget_minimal").set_index("bras").reindex(ORDRE_BRAS)
    eq = table("equivalent_moteurs")
    def equiv(bras, b):
        e = eq[(eq.bras == bras) & (eq.budget == b)]
        if e.empty or e.moteurs_equivalents_cible_seule.iloc[0] != e.moteurs_equivalents_cible_seule.iloc[0]:
            return "—"
        v = e.moteurs_equivalents_cible_seule.iloc[0]
        return "> 208" if v >= 1e8 else fr(v, 0)
    lignes = []
    for bras, l in ns.iterrows():
        n_moy = "—" if l.n_min_moyenne != l.n_min_moyenne or l.n_min_moyenne is None else str(int(l.n_min_moyenne))
        n_ic = "—" if l.n_min_ic != l.n_min_ic or l.n_min_ic is None else str(int(l.n_min_ic))
        n_int = fr(l.n_interpole, 0) if l.n_interpole == l.n_interpole else "—"
        lignes.append([nom(bras), n_moy, n_ic, n_int, fr(valeur(c, bras, 50), 1),
                       "—" if bras == "cible seule" else equiv(bras, 5),
                       "—" if bras == "cible seule" else equiv(bras, 20)])
    d.tableau("04", "Combien de moteurs suffisent ?",
              ["Bras", "n minimal (moyenne)", "n minimal (IC entier)", "n interpolé", "RMSE à n = 50",
               "Cible seule ≡ 5 moteurs FT", "Cible seule ≡ 20 moteurs FT"], lignes,
              [f"« Approcher » : RMSE ≤ {fr(seuil, 1)}, soit la cible seule sur les {R['reference_cible_complete']['n_moteurs']} "
               "moteurs + 10 % (EU02, ES06). "
               "n minimal : plus petit budget testé dont la moyenne (puis tout l’intervalle à 95 %) passe sous le seuil. "
               "n interpolé : où la courbe moyenne coupe le seuil (interpolation en log n entre deux budgets testés). "
               "Le FT tête plafonne au-dessus du seuil.",
               "Deux dernières colonnes : nombre de moteurs dont la cible seule aurait besoin pour égaler le "
               "fine-tuning à 5 et 20 moteurs (interpolation log-linéaire de sa courbe)."],
              largeurs=[1.1, 1.0, 1.0, 0.9, 0.9, 1.2, 1.2], taille=12, taille_legende=12)

    var = table("variance")
    part = var.groupby("bras")["part_tirage"].mean().reindex(ORDRE_BRAS)
    d.image("04", "Lesquels : la dispersion entre tirages", fig("lstm_dispersion_tirages.png"),
            ["Un point par tirage de moteurs (moyenne des 3 graines) ; trait : moyenne. Part de la variance due au "
             "tirage plutôt qu’à la graine, n ≤ 20 : "
             + ", ".join(f"{b} {pct(part[b])}" for b in ORDRE_BRAS if part[b] == part[b])
             + ". Avec peu de moteurs, la question n’est pas seulement « combien », mais « lesquels » : c’est "
             "l’objet de A4.4."], hauteur_legende=800000)


def section_echantillonnage(d: Deck) -> None:
    reg = R["regimes"]
    t = pd.DataFrame(reg["tableau"])
    d.deux("05", "Stratifier par régime : sur quoi ?",
           f"FD002, {reg['n_moteurs']} moteurs du réservoir d’adaptation",
           ["**Le temps passé par condition ne distingue pas les moteurs.** Chacun vole dans les 6 conditions, "
            f"dans les mêmes proportions (≈ 15 % chacune, 25 % pour la condition 5 ; écart-type entre moteurs "
            f"{fr(t.ecart_type_entre_moteurs.min() * 100, 0)} à {fr(t.ecart_type_entre_moteurs.max() * 100, 0)} points).",
            f"Test d’homogénéité moteurs × conditions : χ²({reg['ddl']}) = {fr(reg['chi2'], 0)}, "
            f"p = {fr(reg['p'], 3)}. Stratifier sur ce critère reviendrait à tirer au hasard.",
            "Nous avons donc stratifié sur deux propriétés qui varient vraiment d’un moteur à l’autre."],
           ["**Régime de panne** : condition de vol du dernier cycle, celui où le seuil de panne est franchi. "
            f"Moteurs par condition : {', '.join(str(int(x)) for x in t.moteurs_tombant_en_panne)}. "
            "n est réparti proportionnellement entre ces strates, puis tiré au hasard dans chacune.",
            f"**Durée de vie** ({reg['duree_de_vie']['min']} à {reg['duree_de_vie']['max']} cycles, médiane "
            f"{fr(reg['duree_de_vie']['mediane'], 0)}) : moteurs rangés par durée et découpés en n classes "
            "égales, un moteur par classe. Le tirage couvre toujours les usures rapides et lentes.",
            "Comparées au tirage aléatoire sur les mêmes 10 tirages × graines : moyenne (Welch), dispersion "
            "(Levene) et pire tirage."], taille=13)

    if "echantillonnage" not in R:
        return
    e = table("echantillonnage")
    bras = [b for b in e.bras.unique()][0]
    noms = {"aleatoire": "Aléatoire", "regime_panne": "Régime de panne", "duree_de_vie": "Durée de vie"}
    lignes = []
    for b in sorted(e.budget.unique()):
        for m in noms:
            l = e[(e.budget == b) & (e.echantillonnage == m) & (e.bras == bras)]
            if l.empty:
                continue
            l = l.iloc[0]
            lignes.append([f"n = {b}", noms[m], pm(l.moyenne, l.ic, 1), fr(l.std_tirages, 2), fr(l.pire_tirage, 1),
                           p_txt(l.p_moyenne_vs_aleatoire_holm), p_txt(l.p_variance_vs_aleatoire_holm)])
    glob = table("echantillonnage_global").set_index("echantillonnage")
    pire = e.pivot_table(index="budget", columns="echantillonnage", values="pire_tirage")
    pire_mieux = [noms[m].lower() for m in ("duree_de_vie", "regime_panne") if (pire[m] < pire["aleatoire"]).all()]
    d.image("05", f"Tirage aléatoire ou stratifié ({bras})", fig("lstm_echantillonnage.png"),
            ["Moyenne et intervalle à 95 % sur 10 tirages ; triangles : pire tirage. Mêmes graines et même taux "
             "d’apprentissage. Sur l’ensemble des budgets, la stratification baisse l’erreur moyenne de "
             f"{fr(-glob.loc['duree_de_vie', 'ecart_moyen'], 2)} cycle (durée de vie, p = "
             f"{p_txt(glob.loc['duree_de_vie', 'p_permutation'])}) et {fr(-glob.loc['regime_panne', 'ecart_moyen'], 2)} "
             f"cycle (régime de panne, p = {p_txt(glob.loc['regime_panne', 'p_permutation'])})."
             + (f" Le pire tirage s’améliore à chaque budget avec la stratification par {' et par '.join(pire_mieux)}."
                if pire_mieux else "")], hauteur_legende=650000)
    d.tableau("05", "Échantillonnage : chiffres", ["Budget", "Tirage", "RMSE ± IC 95 %", "Écart-type entre tirages",
                                                   "Pire tirage", "p moyenne (Holm)", "p dispersion (Holm)"], lignes,
              ["p moyenne : test de Welch contre l’aléatoire ; p dispersion : test de Levene (médiane) ; les deux "
               "corrigés de Holm sur les 4 budgets de chaque méthode. Unité : le tirage (moyenne des graines). Budget par "
               "budget, aucun écart de moyenne ne résiste à la correction ; le test global (permutation des méthodes à "
               "l’intérieur de chaque budget, 10 000 tirages) est, lui, significatif pour les deux stratifications."],
              largeurs=[0.8, 1.3, 1.2, 1.1, 0.9, 0.9, 0.9], taille=10, hauteur_ligne=245000, taille_legende=12)


def section_robustesse(d: Deck) -> None:
    if "normalisation" in R:
        n = table("normalisation")
        d.tableau("06", "Sans moteurs non étiquetés pour normaliser ?",
                  ["Moteurs FD002", "Stats des 208 moteurs non étiquetés", "Stats des n moteurs étiquetés seuls",
                   "Écart", "p (Holm)"],
                  [[str(l.budget), fr(l.rmse_non_etiquetes, 2), fr(l.rmse_etiquetes_seuls, 2),
                    f"{fr(l.ecart, 2, True)} ± {fr(l.ic, 2)}", p_txt(l.p_holm)] for l in n.itertuples()],
                  [f"Bras {n.bras.iloc[0]}, mêmes tirages et graines. Seule change la normalisation par condition : "
                   "ajustée sur les capteurs des 208 moteurs du réservoir (sans RUL), ou sur les seuls n moteurs "
                   "étiquetés. Écart apparié par tirage, test de Wilcoxon corrigé de Holm."],
                  largeurs=[1.0, 1.5, 1.5, 1.1, 0.9], taille=12, hauteur_ligne=420000)

    ps = table("protocole_sans_validation")
    lignes = []
    for bras in ORDRE_BRAS:
        g = ps[ps.bras == bras]
        if g.empty:
            continue
        ligne = [nom(bras), fr(g.pas_fixe.iloc[0], 0)]
        for b in (1, 5, 20):
            l = g[g.budget == b]
            ligne.append(f"{fr(l.rmse_arret_validation.iloc[0], 1)} → {fr(l.rmse_pas_fixe.iloc[0], 1)}" if len(l) else "—")
        lignes.append(ligne)
    d.tableau("06", "Et sans validation cible ?",
              ["Bras", "Pas fixé", "n = 1", "n = 5", "n = 20"], lignes,
              ["Avec 5 moteurs étiquetés, un exploitant ne garde pas 52 moteurs pour valider. Protocole réaliste : "
               "arrêter chaque bras à un nombre de pas fixé une fois pour toutes (choisi sur la validation moyenne de "
               "tous les runs n ≤ 20). Gauche : RMSE avec arrêt sur la validation de chaque run ; droite : RMSE au "
               "pas fixé, lu dans les trajectoires enregistrées. Les pas candidats s’arrêtent au plus court des runs "
               "(500 pas).",
               f"Sans validation, on perd de {fr(ps.ecart.min(), 2)} à {fr(ps.ecart.max(), 1)} cycles selon le bras et "
               "le budget, surtout à 1 ou 2 moteurs ; le FT complet reste le meilleur bras à chaque budget."],
              largeurs=[1.2, 0.8, 1.3, 1.3, 1.3], taille=12, hauteur_ligne=420000)

    cond = R["erreur_par_condition"]
    tab = pd.DataFrame(cond["tableau"])
    cols = [c for c in tab.columns if c.startswith("condition")]
    effectifs = {str(k): v for k, v in cond["moteurs_par_condition"].items()}
    ordre = ["sans adaptation", "cible complète"] + [f"{b}, n = {n}" for n in (5, 20) for b in ORDRE_BRAS]
    tab = tab.set_index("groupe").reindex([o for o in ordre if o in set(tab.groupe)])
    d.tableau("06", "Erreur par condition de vol",
              ["Modèle", *[f"Cond. {c.split()[-1]} ({effectifs[c.split()[-1]]})" for c in cols], "Toutes"],
              [[nom(g), *[fr(l[c], 1) for c in cols], fr(l.toutes, 1)] for g, l in tab.iterrows()],
              ["RMSE de test FD002 selon la condition de vol du dernier cycle observé (entre parenthèses : nombre de "
               "moteurs de test). La condition 0 est la seule présente dans FD001. Sans adaptation et cible "
               "complète : LSTM de A4.1 ; autres lignes : moyenne de tous les runs du groupe."],
              largeurs=[1.6, *[0.8] * len(cols), 0.8], taille=10, hauteur_ligne=245000, taille_legende=12)

    cb = table("critique_biais")
    cout = table("cout")
    def l_crit(bras):
        g = cb[cb.bras == bras].set_index("budget")
        return (f"{nom(bras)}   {fr(g.loc[5, 'rmse_critique'], 1)} / {fr(g.loc[20, 'rmse_critique'], 1)}   "
                f"biais {fr(g.loc[5, 'biais'], 1, True)} / {fr(g.loc[20, 'biais'], 1, True)}")
    def l_cout(bras):
        g = cout[cout.bras == bras].set_index("budget")
        return (f"{nom(bras)}   {fr(g.loc[5, 'duree_s'], 0)} s / {fr(g.loc[20, 'duree_s'], 0)} s / "
                f"{fr(g.loc[208, 'duree_s'] / 60, 0)} min")
    zsz = table("zero_shot")
    z = zsz[(zsz.modele == "LSTM") & (zsz.cible == "FD002")].iloc[0]
    d.deux("06", "Près de la panne, et coût d’une adaptation",
           "n = 5 / n = 20 moteurs FD002",
           ["**RMSE si RUL ≤ 50, et biais**", *[l_crit(b) for b in ORDRE_BRAS],
            f"Sans adaptation : {fr(z.critique_zs, 1)} et biais {fr(z.biais_zs, 1, True)}. LSTM de A4.1 entraîné "
            f"sur toute la cible : {fr(z.critique_ref, 1)} et {fr(z.biais_ref, 1, True)}. Un biais négatif annonce "
            "la panne en avance."],
           ["**Durée d’une adaptation** (n = 5 / 20 / 208)", *[l_cout(b) for b in ORDRE_BRAS],
            "Sur un cœur de CPU portable (i5-1235U), 10 adaptations en parallèle. Le gel des couches réduit "
            "le coût de chaque pas, pas leur nombre minimal (500)."], taille=13)


def textes_conclusion() -> tuple[list[str], tuple[list[str], list[str]]]:
    c = courbe()
    ref, zs = R["reference_cible_complete"], R["zero_shot_lstm"]
    seuil = SEUIL_PROCHE * ref["moyenne"]
    bras = R["bras_retenu"]
    ns = table("budget_minimal").set_index("bras")
    eq = table("equivalent_moteurs")
    gain = table("gain_transfert")

    def n_txt(x):
        return "plus de 208" if x is None or x != x else str(int(x))

    g5 = gain[(gain.bras == bras) & (gain.budget == 5)].iloc[0]
    sig = gain[(gain.bras == bras) & (gain.p_t_holm < 0.05)].budget
    def equiv(b):
        v = eq[(eq.bras == bras) & (eq.budget == b)].moteurs_equivalents_cible_seule.iloc[0]
        return "plus de 208" if v >= 1e8 else ("—" if v != v else fr(v, 0))
    pire_que_zs = [x for x in ORDRE_BRAS if x not in (bras, "cible seule") and valeur(c, x, 1) > zs["moyenne"]]
    tete_plateau = valeur(c, "FT tête", int(c.budget.max()))
    cb = table("critique_biais").set_index(["bras", "budget"])
    zz = table("zero_shot")
    zz = zz[(zz.modele == "LSTM") & (zz.cible == "FD002")].iloc[0]
    conclusions = [
        f"**Réponse à EU02** : en réentraînant tout le LSTM FD001 ({bras}), **{n_txt(ns.loc[bras, 'n_min_moyenne'])} "
        f"moteurs** FD002 étiquetés suffisent pour passer sous la référence toutes données + 10 % ({fr(seuil, 1)} ; "
        f"tout l’intervalle à 95 % y est). La cible seule en demande {n_txt(ns.loc['cible seule', 'n_min_moyenne'])} "
        f"(interpolé : ≈ {fr(ns.loc[bras, 'n_interpole'], 0)} contre ≈ {fr(ns.loc['cible seule', 'n_interpole'], 0)}).",
        f"**Le transfert vaut des moteurs** : gain significatif sur la cible seule jusqu’à n = {int(sig.max())} "
        f"(Holm). À 5 moteurs, {fr(g5.gain, 1)} cycles de mieux, l’équivalent de {equiv(5)} moteurs sans transfert ; "
        f"à 50, de {equiv(50)}.",
        f"**Tout réentraîner, doucement** (taux {lr_txt(R['lr_choisis'][bras])}) : le {bras} est le meilleur bras à "
        f"chaque budget. Geler coûte : le FT tête plafonne à {fr(tete_plateau, 1)}, les représentations FD001 ne "
        "suffisent pas pour 6 conditions de vol"
        + (f" ; avec 1 moteur, le {' et le '.join(pire_que_zs)} font même pire que sans adaptation "
           f"({fr(zs['moyenne'], 1)})" if pire_que_zs else "") + ".",
        f"**Près de la panne**, à 20 moteurs : {fr(cb.loc[(bras, 20), 'rmse_critique'], 1)} cycles d’erreur contre "
        f"{fr(zz.critique_zs, 1)} sans adaptation, et un biais de {fr(cb.loc[(bras, 20), 'biais'], 1, True)} (alerte "
        f"en avance) au lieu de {fr(zz.biais_zs, 1, True)}.",
    ]
    if "echantillonnage_global" in R:
        g = table("echantillonnage_global").set_index("echantillonnage")
        conclusions.append(
            f"**Choisir les moteurs** : les stratifier par durée de vie baisse l’erreur de "
            f"{fr(-g.loc['duree_de_vie', 'ecart_moyen'], 1)} cycle en moyenne (p = {p_txt(g.loc['duree_de_vie', 'p_permutation'])}) "
            f"et resserre les tirages ; par régime de panne, {fr(-g.loc['regime_panne', 'ecart_moyen'], 1)} cycle "
            f"(p = {p_txt(g.loc['regime_panne', 'p_permutation'])}). Stratifier par conditions de vol n’a pas de sens : "
            "tous les moteurs les visitent à l’identique.")
    if "normalisation" in R:
        n = table("normalisation").set_index("budget")
        conclusions.append(
            "**Garder les capteurs non étiquetés** : normaliser avec les seuls moteurs étiquetés coûte "
            + ", ".join(f"{fr(l.ecart, 1, True)} à n = {b}{' *' if l.p_holm < 0.05 else ''}"
                        for b, l in n.iterrows())
            + " cycles (* : significatif après Holm). L’effet se concentre sur 1 à 2 moteurs.")

    limites = (
        ["**Un seul couple source–cible** pour le fine-tuning : FD002 ne change que les conditions de vol. "
         "FD003 et FD004 ajoutent un mode de panne, et A4.1 montre que c’est plus difficile.",
         "**La validation cible** (52 moteurs étiquetés) sert à l’arrêt anticipé, comme dans la littérature. "
         "Sans elle, le protocole à pas fixé chiffre la perte (section 06).",
         "**Taux d’apprentissage** choisi à n = 5 et n = 50 seulement, puis appliqué à tous les budgets.",
         "Moins de tirages à n = 50 (5) et n = 100 (3), qui se recouvrent largement ; CPU portable, sans GPU."],
        ["**Lot 5** : rejouer ce protocole vers FD003 et FD004 avec le bras retenu, et compléter la matrice "
         "FD001 → FD00i.",
         "Comparer à une adaptation sans étiquette (alignement des représentations source et cible), puisque "
         "les capteurs cibles non étiquetés aident déjà.",
         "Tester un XGBoost adapté (arbres ajoutés sur la cible), puisqu’il transfère le mieux sans adaptation.",
         "Mesurer l’incertitude par moteur, pour savoir quand une prédiction transférée n’est pas fiable."])
    return conclusions, limites


def section_conclusion(d: Deck) -> None:
    conclusions, limites = textes_conclusion()
    d.contenu("07", "Réponse à la question du client", "EU02 : combien de moteurs cibles pour approcher la performance complète ?",
              conclusions, taille=13)
    d.deux("07", "Limites et suite", "Ce que ces résultats ne disent pas encore", limites[0], limites[1], taille=13)
    d.contenu("07", "Reproduire les résultats", "Tout est régénéré par quatre commandes, sans retouche manuelle",
              ["python transfert/zero_shot.py — A4.1 : 5 modèles × 3 graines sur FD001, et références sur chaque cible.",
               "python transfert/lstm_fd002.py --phase lr, puis principal, echantillonnage, normalisation — A4.2 à A4.4. "
               "Les phases reprennent là où elles se sont arrêtées.",
               "python transfert/analyse.py — tableaux, tests et figures dans results/lot4/analyse.",
               "python transfert/presentation.py — ce diaporama.",
               "Chaque ligne de résultat garde la tâche, le tirage, la graine, les moteurs utilisés et l’empreinte de "
               "configuration ; les prédictions par moteur et les trajectoires d’apprentissage sont conservées. "
               "Versions et machine : results/lot4/*/execution/contexte_*.json."], taille=14)


def construire() -> Path:
    d = Deck(MODELE, PIED)
    section_protocole(d)
    section_zero_shot(d)
    if "courbe" in R:
        section_bras(d)
        section_frugalite(d)
        section_echantillonnage(d)
        section_robustesse(d)
        section_conclusion(d)
    d.sauver(FICHIER)
    print(f"Écrit : {FICHIER} ({len(d.prs.slides)} diapositives)")
    return FICHIER


if __name__ == "__main__":
    construire()
