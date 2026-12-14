"""Rejoue l'inférence avec les exports et les seuls fichiers test_FD00x, sans RUL ni fit."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch

from entrainer import EXPORTS, GRAINES, MODELES, RACINE, predire
from evaluer import JEUX, RESULTATS
from cmapss_tl.constants import RAW_COLS
from cmapss_tl.preprocessing import assign_conditions
from cmapss_tl.windowing import make_windows


def fenetres_test(jeu):
    meta = json.loads((RESULTATS / jeu / "pipeline.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    brut = pd.read_csv(RACINE / "data/test_data" / f"test_{jeu[:5]}.txt", sep=r"\s+", header=None)
    brut.columns = RAW_COLS
    conditions = assign_conditions(brut)
    colonnes = meta["colonnes"]
    valeurs = brut[colonnes].to_numpy(dtype=float, copy=True)
    for condition in np.unique(conditions):
        stats = meta["stats_par_condition"][str(condition)]
        masque = conditions == condition
        valeurs[masque] = (valeurs[masque] - stats["moyenne"]) / stats["echelle"]
    brut[colonnes] = valeurs
    # make_windows demande cette colonne pour construire y. Seul X sert à prédire.
    brut["RUL"] = 0
    return make_windows(brut, colonnes, cfg["window"], last_only=True, pad=cfg["pad"])


def main():
    torch.set_num_threads(2)
    manifeste = json.loads((RESULTATS / "exports.json").read_text(encoding="utf-8"))
    paquets = {}
    for nom in MODELES:
        fichier = EXPORTS / f"FD001_{nom}.joblib"
        if hashlib.sha256(fichier.read_bytes()).hexdigest() != manifeste[fichier.name]["sha256"]:
            raise ValueError(f"{fichier} a changé depuis l'évaluation")
        paquets[nom] = joblib.load(fichier)
    for jeu in JEUX:
        test = fenetres_test(jeu)
        p = pd.read_csv(RESULTATS / jeu / "predictions.csv")
        for nom, paquet in paquets.items():
            for graine in GRAINES:
                reference = p[(p.modele == paquet["modele"]) & (p.graine == graine)].sort_values("moteur")
                calcul = predire(nom, paquet["modeles"][graine], test, paquet["config"]["rul_cap"])
                np.testing.assert_array_equal(test.unit, reference.moteur)
                np.testing.assert_array_equal(test.end_cycle, reference.dernier_cycle)
                np.testing.assert_array_equal(test.n_pad, reference.padding)
                np.testing.assert_allclose(calcul, reference.rul_predite, rtol=1e-6, atol=1e-5)
        print(f"{jeu} | {len(p)} prédictions reproduites à partir des exports")


if __name__ == "__main__":
    main()
