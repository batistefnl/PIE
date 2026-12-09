"""Étape 6 - Fenêtres glissantes et cible plafonnée.

Chaque exemple est une fenêtre de 30 cycles consécutifs (24 variables normalisées),
étiquetée par la RUL à son dernier cycle, plafonnée à 125 cycles (RUL linéaire par
morceaux).

- Train et validation : toutes les fenêtres glissantes de chaque moteur.
- Test : une seule fenêtre par moteur, finissant à son dernier cycle observé (protocole
  officiel). Les moteurs de test de moins de 30 cycles (6 dans FD002, 11 dans FD004) sont
  complétés en répétant leur premier cycle, pour que tous les moteurs soient évalués.

Format obtenu : X de forme (fenêtres, 30, 24), y de forme (fenêtres,).

Utilisation : python pipeline_etapes/06_fenetres.py --source FD004
"""

import _commun
from cmapss_tl import Normalizer, PipelineConfig, assign_conditions, load_subset, make_windows, split_units

import numpy as np

FENETRE = 30
PLAFOND = 125
VARIABLES = PipelineConfig().feature_columns  # par défaut : les 24 colonnes


def main() -> None:
    args = _commun.parser(__doc__, cible=False).parse_args()

    r = load_subset(args.source)
    train = r.train.assign(condition=assign_conditions(r.train))
    test = r.test.assign(condition=assign_conditions(r.test))
    moteurs_train, _ = split_units(train["unit"].unique(), 0.2, 42)
    norm = Normalizer("condition", VARIABLES).fit(train[train["unit"].isin(moteurs_train)])

    _commun.titre(f"Étape 6 - Fenêtres de {FENETRE} cycles ({args.source})")
    fen_train = make_windows(norm.transform(train[train["unit"].isin(moteurs_train)]), VARIABLES,
                             FENETRE, rul_cap=PLAFOND, domain=args.source, split="train")
    fen_test = make_windows(norm.transform(test), VARIABLES, FENETRE, last_only=True, pad="edge",
                            rul_cap=PLAFOND, domain=args.source, split="test")
    print(fen_train)
    print(fen_test)
    print(f"\nTrain : X {fen_train.X.shape}, y entre {fen_train.y.min():.0f} et {fen_train.y.max():.0f} "
          f"(RUL réelle jusqu'à {fen_train.rul.max():.0f})")
    print(f"Test  : X {fen_test.X.shape}, {int((fen_test.n_pad > 0).sum())} moteurs complétés "
          f"sur {fen_test.n_units}")

    _commun.titre("Exemple : première fenêtre d'entraînement")
    print(f"Moteur {fen_train.unit[0]}, cycles {fen_train.end_cycle[0] - FENETRE + 1} à "
          f"{fen_train.end_cycle[0]}, cible y = {fen_train.y[0]:.0f} (RUL réelle {fen_train.rul[0]:.0f})")
    print(f"Trois premiers cycles, variables {VARIABLES[3:8]} :")
    print(np.round(fen_train.X[0, :3, 3:8], 3))

    if (fen_test.n_pad > 0).any():
        i = int(np.flatnonzero(fen_test.n_pad > 0)[0])
        print(f"\nMoteur de test {fen_test.unit[i]} : {FENETRE - fen_test.n_pad[i]} cycles observés, "
              f"{fen_test.n_pad[i]} cycles de complétion, RUL réelle {fen_test.rul[i]:.0f}")


if __name__ == "__main__":
    main()
