"""Outils communs aux scripts d'étapes : accès au package cmapss_tl, arguments et affichage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

# Sous Windows, une sortie redirigée est encodée en cp1252 par défaut : on force l'UTF-8
# pour que les accents s'affichent correctement partout.
for _flux in (sys.stdout, sys.stderr):
    if hasattr(_flux, "reconfigure"):
        _flux.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402

from cmapss_tl import SUBSETS  # noqa: E402

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def titre(texte: str) -> None:
    print(f"\n{texte}\n{'=' * len(texte)}")


def parser(description: str, cible: bool = True, budget: bool = False) -> argparse.ArgumentParser:
    """Arguments communs : jeu source, jeu cible et budget few-shot."""
    p = argparse.ArgumentParser(description=description.strip().splitlines()[0])
    p.add_argument("--source", default="FD001", choices=SUBSETS, help="jeu source (défaut : FD001)")
    if cible:
        p.add_argument("--cible", default="FD002", choices=SUBSETS, help="jeu cible (défaut : FD002)")
    if budget:
        p.add_argument("--budget", default="5", type=lire_budget,
                       help="moteurs cibles étiquetés : entier, fraction du réservoir, ou 'tout' (défaut : 5)")
        p.add_argument("--graine-fewshot", default=0, type=int,
                       help="graine du tirage des moteurs cibles (défaut : 0)")
    return p


def lire_budget(texte: str) -> int | float | None:
    """'5' -> 5 moteurs, '0.1' -> 10 % du réservoir, 'tout' -> tout le réservoir."""
    if texte.lower() in ("tout", "all", "none"):
        return None
    return float(texte) if "." in texte else int(texte)


def afficher(df: pd.DataFrame) -> None:
    print(df.to_string())
