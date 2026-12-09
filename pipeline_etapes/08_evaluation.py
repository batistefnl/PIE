"""Étape 8 - Évaluation : RMSE, MAE et score NASA, et plancher de référence.

Les prédictions sont faites sur la dernière fenêtre de chaque moteur de test, en cycles.
`evaluate` compare à deux références :

- la RUL réelle plafonnée à 125 (`*_capped`), comme la plupart des publications ;
- la RUL réelle non plafonnée (`*_raw`).

Le score NASA pénalise plus les prédictions en retard que celles en avance ; c'est une
somme sur les moteurs, donc `nasa_*_mean` sert à comparer des jeux de tailles différentes.

Le script calcule le plancher que tout modèle doit battre : prédire une RUL constante
(la cible d'entraînement moyenne de la source, ou celle des moteurs cibles du budget),
sur plusieurs budgets et plusieurs tirages.

Utilisation : python pipeline_etapes/08_evaluation.py --source FD001 --cible FD002
"""

import _commun
from cmapss_tl import build_transfer_data, evaluate

import numpy as np
import pandas as pd


def main() -> None:
    args = _commun.parser(__doc__).parse_args()

    _commun.titre(f"Étape 8 - Plancher de référence : RUL constante ({args.source} -> {args.cible})")
    resultats = []
    for n in (1, 2, 5, 10, None):
        for graine in range(5):
            data = build_transfer_data(source=args.source, target=args.cible,
                                       target_n_train=n, fewshot_seed=graine)
            test = data.target.test
            for bras, train in (("source seule", data.source.train), ("cible seule", data.target.train)):
                prediction = np.full(len(test), train.y.mean())
                resultats.append({**data.run_info(), "bras": bras,
                                  **evaluate(test.rul, prediction, data.config.rul_cap)})

    resultats = pd.DataFrame(resultats)
    resultats["budget"] = resultats["n_target_engines"]
    table = (resultats.groupby(["bras", "budget"])[["rmse_capped", "nasa_capped_mean", "rmse_raw"]]
             .agg(["mean", "std"]).round(1))
    _commun.afficher(table)
    print("\nChaque ligne de résultats contient aussi :",
          ", ".join(["scenario", "n_target_engines", "fewshot_seed", "config_hash", "data_sha256"]))


if __name__ == "__main__":
    main()
