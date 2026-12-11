"""Étape 3 - Variables d'entrée : toutes les colonnes sont gardées.

Aucun capteur n'est retiré : la pipeline garde les 24 colonnes (3 réglages + 21 capteurs,
`features="all24"`, valeur par défaut). `features="sensors21"` garde les 21 capteurs sans
les réglages.

Le tableau indique, pour chaque variable, combien de valeurs distinctes elle prend à
condition de vol fixée (pire cas sur les conditions de chaque jeu). Une variable constante
à condition fixée (1 valeur) vaut 0 partout après la normalisation par condition.

Utilisation : python pipeline_etapes/03_selection_variables.py
"""

import _commun
from cmapss_tl import FEATURE_SETS, SENSOR_DESCRIPTIONS, SUBSETS, PipelineConfig, assign_conditions, load_subset

import pandas as pd

DESCRIPTIONS_REGLAGES = {
    "setting1": "altitude",
    "setting2": "nombre de Mach",
    "setting3": "angle de manette des gaz (TRA)",
}


def main() -> None:
    _commun.parser(__doc__, cible=False).parse_args()
    variables = PipelineConfig().feature_columns

    _commun.titre(f"Étape 3 - Les {len(variables)} variables d'entrée et leurs valeurs distinctes à condition fixée")
    distinct = {}
    for jeu in SUBSETS:
        r = load_subset(jeu)
        df = r.train.assign(condition=assign_conditions(r.train))
        distinct[jeu] = df.groupby("condition")[variables].nunique().max()
    table = pd.DataFrame(distinct)
    table.insert(0, "description", [{**DESCRIPTIONS_REGLAGES, **SENSOR_DESCRIPTIONS}[c] for c in table.index])
    table["constante (vaut 0)"] = ["oui" if (table.loc[c, list(SUBSETS)] == 1).all() else ""
                                   for c in table.index]
    _commun.afficher(table)

    _commun.titre("Jeux de variables disponibles")
    for nom, colonnes in FEATURE_SETS.items():
        print(f"{nom:<10} ({len(colonnes):>2} variables) : {', '.join(colonnes)}")


if __name__ == "__main__":
    main()
