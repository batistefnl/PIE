"""Présentation PowerPoint du benchmark à partir des tableaux générés par comparer.py."""
from pathlib import Path
import json

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt

DOSSIER = Path(__file__).resolve().parent
BENCH = DOSSIER / "benchmark"
JEUX = ("FD001", "FD002", "FD003", "FD004")
INDIGO, ENCRE, GRIS, VERT = "2B2071", "1D2543", "525E73", "00695F"
BLANC, CLAIR, MENTHE = "FFFFFF", "F2F4FA", "DBF4ED"
rgb = RGBColor.from_string
pres = Presentation()
pres.slide_width, pres.slide_height = Inches(13 + 1/3), Inches(7.5)


def bloc(s, x, y, w, h, fond):
    forme = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    forme.fill.solid()
    forme.fill.fore_color.rgb = rgb(fond)
    forme.line.fill.background()
    forme.shadow.inherit = False


def ecrire(cadre, contenu, taille, couleur, gras=False, align=PP_ALIGN.LEFT):
    cadre.auto_size = MSO_AUTO_SIZE.NONE
    cadre.word_wrap = True
    cadre.vertical_anchor = MSO_ANCHOR.MIDDLE
    cadre.margin_top = cadre.margin_bottom = 0
    p = cadre.paragraphs[0]
    p.alignment = align
    p.space_before = p.space_after = Pt(0)
    p.line_spacing = 1.0
    r = p.add_run()
    r.text = contenu
    r.font.name = "Aptos"
    r.font.size = Pt(taille)
    r.font.bold = gras
    r.font.color.rgb = rgb(couleur)


def texte(s, x, y, w, h, contenu, taille=16, couleur=ENCRE, gras=False):
    cadre = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    cadre.margin_left = cadre.margin_right = 0
    ecrire(cadre, contenu, taille, couleur, gras)


def page(rubrique, titre, sous_titre):
    s = pres.slides.add_slide(pres.slide_layouts[6])
    no = len(pres.slides)
    texte(s, .52, .23, 12, .28, f"{no:02d}     /     {rubrique.upper()}", 12, VERT, True)
    texte(s, .5, .58, 12.4, .58, titre, 29, INDIGO, True)
    texte(s, .52, 1.21, 12.3, .46, sous_titre, 15, GRIS)
    bloc(s, .52, 7.01, 12.28, .012, "CBD2E0")
    texte(s, .52, 7.06, 12, .29, "PIE   /   MSXS-03      •      C-MAPSS      /      Transfert zero-shot depuis FD001", 11, GRIS)
    return s


def tableau(s, entetes, lignes, poids, y=1.94, haut=3.63, taille=14, premier=True):
    n = len(lignes) + 1
    t = s.shapes.add_table(n, len(entetes), Inches(.52), Inches(y), Inches(12.28), Inches(haut)).table
    for j, v in enumerate(poids):
        t.columns[j].width = Inches(12.28 * v / sum(poids))
    for i, ligne in enumerate([entetes, *lignes]):
        for j, v in enumerate(ligne):
            cell = t.cell(i, j)
            cell.fill.solid()
            fort = premier and i == 1
            cell.fill.fore_color.rgb = rgb(INDIGO if not i else MENTHE if fort else CLAIR if i % 2 else BLANC)
            cell.margin_left = cell.margin_right = Inches(.065)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            ecrire(cell.text_frame, str(v), taille if i else taille-1, BLANC if not i else VERT if fort else ENCRE,
                   not i or not j or fort, PP_ALIGN.CENTER if j else PP_ALIGN.LEFT)


def note(s, contenu):
    bloc(s, .52, 5.94, .055, .78, VERT)
    texte(s, .76, 5.88, 11.95, .88, contenu, 16, ENCRE)


def f(v, dec=2, signe=False):
    return (f"{v:+.{dec}f}" if signe else f"{v:.{dec}f}").replace(".", ",").replace("-", "−")


def moy(l, k):
    d = 3 if k == "r2" else 2
    return f"{f(l[k], d)} ± {f(l[k + '_std'], d)}"


def main():
    jeux = {j: pd.read_csv(BENCH / j / "resume.csv", index_col="modele") for j in JEUX}
    macro = pd.read_csv(BENCH / "moyennes_cibles.csv", index_col="modele")
    premier = macro.index[0]
    s = page("Synthèse", f"{premier} obtient le meilleur RMSE moyen sur les trois cibles",
             "Les cinq configurations retenues sur FD001 sont évaluées sur 607 moteurs cibles, sans réentraîner les modèles.")
    tableau(s, ["Modèle", "FD002", "FD003", "FD004", "RMSE moyen", "MAE moyenne", "R² moyen"],
            [[m, *[f(jeux[j].loc[m, "rmse_test"]) for j in JEUX[1:]], f(l.rmse_test), f(l.mae_test), f(l.r2, 3)]
             for m, l in macro.iterrows()], [1.4, 1, 1, 1, 1.18, 1.18, 1])
    note(s, "Les colonnes FD002 à FD004 donnent le RMSE en cycles. Chaque jeu pèse un tiers dans la moyenne. "
         "Les poids restent figés. La normalisation utilise les capteurs et réglages cibles sans étiquettes.")

    s = page("Protocole", "Un entraînement sur FD001, trois tests de transfert",
             "Chaque configuration est entraînée avec les graines 1, 2 et 3. Les scores sont calculés séparément puis moyennés.")
    for i, (titre, corps) in enumerate([
        ("Entraînement", "80 moteurs FD001 pour apprendre les poids et 20 pour choisir l’époque ou le nombre d’arbres. "
         "Les cinq fichiers joblib conservent chacun les trois modèles et le normaliseur FD001."),
        ("Normalisation", "Les six conditions de vol de FD002 et FD004 incluent cinq conditions absentes de FD001. "
         "Le z-score par condition utilise 208, 80 et 199 moteurs d’entraînement sans étiquettes sur FD002, FD003 et FD004."),
        ("Prédiction", "La dernière fenêtre de 30 cycles contient les 24 variables. La première observation est répétée "
         "pour les 6 fenêtres courtes de FD002 et les 11 de FD004. Tous les moteurs de test sont conservés."),
        ("Évaluation", "La RUL de référence est plafonnée à 125 cycles. Le RMSE pénalise les grandes erreurs. "
         "La MAE donne l’erreur absolue moyenne. Le R² vaut zéro pour une prédiction constante égale à la moyenne du jeu.")]):
        y = 1.85 + 1.22*i
        bloc(s, .52, y, 12.28, .012, "D3DBE8")
        texte(s, .52, y+.05, 2.45, 1.03, titre, 17, INDIGO, True)
        texte(s, 3.03, y+.05, 9.72, 1.03, corps, 15)

    s = page("Comparaison", "Comment le classement évolue-t-il selon le jeu de test ?",
             "FD001 sert de référence. Les teintes foncées indiquent un RMSE plus faible ou un R² plus élevé.")
    s.shapes.add_picture(str(BENCH / "synthese.png"), Inches(.68), Inches(1.95), width=Inches(12))
    texte(s, .7, 6.36, 12, .4, "Les valeurs en gras désignent le meilleur score de chaque colonne. Les lignes suivent le classement moyen des trois cibles.", 13, GRIS)

    descriptions = {"FD001": "1 condition de vol et 1 mode de panne", "FD002": "6 conditions de vol et 1 mode de panne",
                    "FD003": "1 condition de vol et 2 modes de panne", "FD004": "6 conditions de vol et 2 modes de panne"}
    for jeu, r in jeux.items():
        meta = json.loads((DOSSIER / "resultats" / jeu / "pipeline.json").read_text(encoding="utf-8"))
        m = r.index[0]
        s = page(f"{jeu}   /   {'Référence' if jeu == 'FD001' else 'Zero-shot'}",
                 f"{jeu}     {m} arrive en tête avec un RMSE de {f(r.rmse_test.iloc[0])} cycles",
                 f"{meta['moteurs_test']} moteurs de test, dont {meta['moteurs_critiques']} à 50 cycles ou moins de la panne. "
                 f"Le jeu comporte {descriptions[jeu]}.")
        tableau(s, ["Modèle", "RMSE", "MAE", "R²", "RMSE brute", "RMSE ≤ 50", "Biais"],
                [[nom, *[moy(l, k) for k in ("rmse_test", "mae_test", "r2", "rmse_brut", "rmse_critique", "biais")]]
                 for nom, l in r.iterrows()], [1.1, 1.1, 1.1, 1.24, 1.1, 1.1, 1.13], taille=13)
        note(s, f"Sur les moteurs proches de la panne, {r.rmse_critique.idxmin()} obtient le meilleur RMSE "
             f"({f(r.rmse_critique.min())} cycles). Le biais est positif quand la durée de vie est surestimée. "
             "Les écarts-types mesurent la dispersion entre graines.")

    s = page("Incertitude", "Écarts de RMSE par rapport au premier de chaque jeu",
             "Le bootstrap apparié rééchantillonne les mêmes moteurs pour tous les modèles, sur 10 000 tirages par cible.")
    comp = {j: pd.read_csv(BENCH / j / "comparaisons.csv", index_col="modele") for j in JEUX[1:]}

    def ecart(m, tab):
        if m not in tab.index:
            return "Référence"
        l = tab.loc[m]
        return f"{f(l.ecart_rmse, signe=True)}   [{f(l.ic95_bas)} à {f(l.ic95_haut)}]"

    tableau(s, ["Modèle", *JEUX[1:]], [[m, *[ecart(m, t) for t in comp.values()]] for m in macro.index],
            [1.2, 2, 2, 2], premier=False)
    note(s, "Chaque cellule indique l’écart en cycles et son intervalle à 95 %. Si l’intervalle contient zéro, "
         "ce test ne permet pas de départager les deux modèles. Les erreurs quadratiques sont moyennées par moteur sur les graines.")

    ctrl = pd.read_csv(BENCH / "FD003_stats_FD001/resume.csv", index_col="modele")
    s = page("Contrôle sur FD003", "Que change le choix des statistiques de normalisation ?",
             "La condition de vol commune à FD001 et FD003 permet de conserver aussi le normaliseur source.")
    tableau(s, ["Modèle", "RMSE stats FD003", "RMSE stats FD001", "Écart", "R² stats FD003", "R² stats FD001"],
            [[m, f(l.rmse_test), f(ctrl.loc[m, "rmse_test"]), f(ctrl.loc[m, "rmse_test"]-l.rmse_test, signe=True),
              f(l.r2, 3), f(ctrl.loc[m, "r2"], 3)] for m, l in jeux["FD003"].iterrows()],
            [1.25, 1.35, 1.35, .9, 1.2, 1.2], premier=False)
    note(s, "Un écart positif indique une hausse de l’erreur quand on garde les statistiques de FD001. "
         "Ce contrôle utilise les mêmes poids et les mêmes 100 moteurs de test. Il est exclu du classement principal.")

    for jeu in JEUX[1:]:
        s = page("Prédictions individuelles", f"{jeu}     RUL prédite et RUL réelle",
                 "Chaque point représente un moteur. Les prédictions sont moyennées sur les trois graines.")
        s.shapes.add_picture(str(BENCH / jeu / "predictions.png"), Inches(2.42), Inches(1.66), height=Inches(5.32))
    pres.save(DOSSIER / "Benchmark_zero_shot_FD001.pptx")


if __name__ == "__main__":
    main()
