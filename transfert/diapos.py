"""Mise en page des diapositives, à l'identique de Benchmark_FD001_resultats.pptx : mêmes
dispositions du modèle ISAE-SUPAERO, mêmes tailles, couleurs et polices, mêmes tableaux."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

VIOLET = RGBColor(0x2B, 0x20, 0x71)
TEXTE = RGBColor(0x1F, 0x1F, 0x1F)
GRIS = RGBColor(0x70, 0x6F, 0x6F)
BLANC = RGBColor(0xFF, 0xFF, 0xFF)
SURLIGNE = RGBColor(0xE7, 0xF6, 0xF4)
BANDE = RGBColor(0xF4, 0xF6, 0xFA)
POLICE = "Aptos"

DISPOSITIONS = {"titre": 0, "contenu": 5, "deux": 6, "vide": 19, "fin": 21}
ZONE = (Emu(502920), Emu(1207008), Emu(11155680), Emu(4663440))  # gauche, haut, largeur, hauteur


class Deck:
    def __init__(self, modele: Path, pied: str):
        self.prs = Presentation(str(modele))
        self.pied = pied
        liste = self.prs.slides._sldIdLst
        for sld in list(liste):
            self.prs.part.drop_rel(sld.rId)
            liste.remove(sld)

    def sauver(self, chemin: Path) -> None:
        self.prs.save(str(chemin))

    # ---------------------------------------------------------------- outils texte
    @staticmethod
    def _runs(paragraphe, texte: str, taille: float, couleur: RGBColor, gras: bool = False) -> None:
        """Texte avec segments **gras**."""
        for i, morceau in enumerate(re.split(r"\*\*", texte)):
            if not morceau:
                continue
            r = paragraphe.add_run()
            r.text = morceau
            r.font.size = Pt(taille)
            r.font.bold = gras or (i % 2 == 1)
            r.font.color.rgb = VIOLET if (i % 2 == 1 and not gras) else couleur

    def _remplir(self, ph, lignes: list[str] | str, taille: float, couleur: RGBColor = TEXTE,
                 gras: bool = False) -> None:
        tf = ph.text_frame
        lignes = [lignes] if isinstance(lignes, str) else lignes
        for i, ligne in enumerate(lignes):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            niveau = 0
            if ligne.startswith("  - "):
                niveau, ligne = 1, ligne[4:]
            p.level = niveau
            self._runs(p, ligne, taille - (2 if niveau else 0), couleur, gras)

    def _entete(self, diapo, num: str, titre: str, idx_num: int) -> None:
        ph = {p.placeholder_format.idx: p for p in diapo.placeholders}
        self._remplir(ph[idx_num], num, 20, VIOLET, gras=True)
        self._remplir(ph[14], titre, 26, VIOLET, gras=True)
        self._remplir(ph[31], self.pied, 11, GRIS)

    # ---------------------------------------------------------------- dispositions
    def titre(self, titre: str, sous_titre: str, image: Path | None = None, date: str = "") -> None:
        d = self.prs.slides.add_slide(self.prs.slide_layouts[DISPOSITIONS["titre"]])
        ph = {p.placeholder_format.idx: p for p in d.placeholders}
        self._remplir(ph[16], titre, 30, VIOLET, gras=True)
        self._remplir(ph[17], sous_titre, 16, GRIS)
        if 10 in ph:
            self._remplir(ph[10], date, 12, GRIS)
        if image is not None:
            ph[14].insert_picture(str(image))
        else:
            ph[14]._element.getparent().remove(ph[14]._element)

    def contenu(self, num: str, titre: str, sous_titre: str, puces: list[str], taille: float = 18) -> None:
        d = self.prs.slides.add_slide(self.prs.slide_layouts[DISPOSITIONS["contenu"]])
        self._entete(d, num, titre, 49)
        ph = {p.placeholder_format.idx: p for p in d.placeholders}
        self._remplir(ph[19], sous_titre, 15, GRIS)
        self._remplir(ph[16], puces, taille)

    def deux(self, num: str, titre: str, sous_titre: str, gauche: list[str], droite: list[str],
             taille: float = 15) -> None:
        d = self.prs.slides.add_slide(self.prs.slide_layouts[DISPOSITIONS["deux"]])
        self._entete(d, num, titre, 49)
        ph = {p.placeholder_format.idx: p for p in d.placeholders}
        self._remplir(ph[20], sous_titre, 15, GRIS)
        self._remplir(ph[19], gauche, taille)
        self._remplir(ph[16], droite, taille)

    def _vide(self, num: str, titre: str):
        d = self.prs.slides.add_slide(self.prs.slide_layouts[DISPOSITIONS["vide"]])
        self._entete(d, num, titre, 55)
        return d

    def _image(self, diapo, image: Path, gauche, haut, largeur, hauteur) -> None:
        with Image.open(image) as im:
            ratio = im.width / im.height
        if largeur / hauteur > ratio:
            l, h = int(hauteur * ratio), hauteur
        else:
            l, h = largeur, int(largeur / ratio)
        diapo.shapes.add_picture(str(image), gauche + (largeur - l) // 2, haut + (hauteur - h) // 2, l, h)

    def _legende(self, diapo, texte: list[str] | str, gauche, haut, largeur, hauteur, taille: float = 13,
                 couleur: RGBColor = GRIS) -> None:
        tb = diapo.shapes.add_textbox(gauche, haut, largeur, hauteur)
        tf = tb.text_frame
        tf.word_wrap = True
        lignes = [texte] if isinstance(texte, str) else texte
        for i, ligne in enumerate(lignes):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(6)
            self._runs(p, ligne, taille, couleur)
            for r in p.runs:
                r.font.name = POLICE

    def image(self, num: str, titre: str, image: Path, legende: list[str] | str, hauteur_legende: int = 700000) -> None:
        d = self._vide(num, titre)
        g, h, l, H = ZONE
        self._image(d, image, g, h, l, H - hauteur_legende)
        self._legende(d, legende, g, h + H - hauteur_legende + 60000, Emu(int(l * 0.82)), Emu(hauteur_legende))

    def image_texte(self, num: str, titre: str, image: Path, texte: list[str], part_image: float = 0.68,
                    taille: float = 14) -> None:
        d = self._vide(num, titre)
        g, h, l, H = Emu(182880), Emu(1192204), Emu(11704320), Emu(5029200)
        li = int(l * part_image)
        self._image(d, image, g, h, li, H)
        self._legende(d, texte, g + li + 150000, h + 130000, l - li - 150000, H - 200000, taille=taille,
                      couleur=TEXTE)

    def tableau(self, num: str, titre: str, entetes: list[str], lignes: list[list[str]], legende: list[str] | str,
                surligner: set[int] = frozenset(), largeurs: list[float] | None = None, taille: float = 12,
                hauteur_ligne: int = 520000, taille_legende: float = 13) -> None:
        d = self._vide(num, titre)
        g, h, l, _ = ZONE
        n_l, n_c = len(lignes) + 1, len(entetes)
        forme = d.shapes.add_table(n_l, n_c, g, h + 120000, l, Emu(hauteur_ligne * n_l))
        tab = forme.table
        largeurs = largeurs or [1] * n_c
        for j, w in enumerate(largeurs):
            tab.columns[j].width = Emu(int(l * w / sum(largeurs)))
        for i in range(n_l):
            tab.rows[i].height = Emu(hauteur_ligne)
            for j in range(n_c):
                cell = tab.cell(i, j)
                cell.margin_left = cell.margin_right = Emu(70000)
                cell.margin_top = cell.margin_bottom = Emu(40000)
                cell.vertical_anchor = 3  # milieu
                if i == 0:
                    fond, couleur, gras, t = VIOLET, BLANC, True, entetes[j]
                elif (i - 1) in surligner:
                    fond, couleur, gras, t = SURLIGNE, VIOLET, True, lignes[i - 1][j]
                else:
                    fond = BLANC if i % 2 == 1 else BANDE
                    couleur, gras, t = TEXTE, j == 0, lignes[i - 1][j]
                cell.fill.solid()
                cell.fill.fore_color.rgb = fond
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = str(t)
                r.font.size = Pt(taille - 1 if i == 0 else taille)
                r.font.bold = gras
                r.font.color.rgb = couleur
                r.font.name = POLICE
        haut_legende = h + 120000 + hauteur_ligne * n_l + 150000
        self._legende(d, legende, g, haut_legende, l, Emu(max(400000, 6300000 - haut_legende)), taille=taille_legende)

    def fin(self, texte: str) -> None:
        d = self.prs.slides.add_slide(self.prs.slide_layouts[DISPOSITIONS["fin"]])
        ph = {p.placeholder_format.idx: p for p in d.placeholders}
        self._remplir(ph[12], texte, 28, VIOLET, gras=True)


def fr(x: float, decimales: int = 2, signe: bool = False) -> str:
    """Nombre au format français (virgule décimale, signe moins typographique)."""
    if x is None or x != x:
        return "—"
    s = f"{x:+.{decimales}f}" if signe else f"{x:.{decimales}f}"
    return s.replace("-", "−").replace(".", ",")


def pm(m: float, s: float, decimales: int = 2) -> str:
    return f"{fr(m, decimales)} ± {fr(s, decimales)}"
