"""Étape 2 - Attribution de la condition de vol de chaque cycle.

Les trois réglages (altitude, Mach, angle de manette des gaz) prennent six valeurs fixes,
les mêmes dans tous les jeux : FD001 et FD003 volent uniquement en condition 0 (niveau de
la mer), FD002 et FD004 passent par les six. `assign_conditions` associe chaque cycle au
centroïde connu le plus proche : aucun ajustement (pas de k-means), aucune fuite de
données, et un même numéro désigne la même condition dans la source et dans la cible.

Utilisation : python pipeline_etapes/02_conditions_de_vol.py
"""

import _commun
from cmapss_tl import OPERATING_CONDITIONS, SUBSETS, assign_conditions, load_subset

import numpy as np
import pandas as pd


def main() -> None:
    _commun.parser(__doc__, cible=False).parse_args()

    _commun.titre("Étape 2 - Nombre de cycles par condition de vol (train + test)")
    comptes = {}
    for jeu in SUBSETS:
        r = load_subset(jeu)
        cond = assign_conditions(pd.concat([r.train, r.test]))
        comptes[jeu] = np.bincount(cond, minlength=len(OPERATING_CONDITIONS))
    table = pd.DataFrame(comptes, index=pd.Index(range(len(OPERATING_CONDITIONS)), name="condition"))
    table.insert(0, "altitude (kft), Mach, TRA", [str(c) for c in OPERATING_CONDITIONS])
    _commun.afficher(table)

    _commun.titre("Aperçu : condition attribuée aux premiers cycles du moteur 1 de FD002")
    r = load_subset("FD002")
    apercu = r.train[["unit", "cycle", "setting1", "setting2", "setting3"]].head(8).copy()
    apercu["condition"] = assign_conditions(apercu)
    _commun.afficher(apercu)


if __name__ == "__main__":
    main()
