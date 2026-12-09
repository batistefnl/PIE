"""Étape 3 - Choix des variables d'entrée.

À condition de vol fixée, sept capteurs (s1, s5, s6, s10, s16, s18, s19) sont constants ou
ne prennent qu'une poignée de valeurs discrètes : ils portent peu d'information sur la
dégradation. Les 14 autres forment le jeu par défaut ("sensors14"), celui de la plupart
des travaux sur C-MAPSS. Les variables doivent être les mêmes pour la source et la cible,
ce qui exclut une sélection propre à chaque jeu.

Jeux disponibles (paramètre `features` de PipelineConfig) : "sensors14" (défaut),
"sensors21", "all24" (3 réglages + 21 capteurs), ou une liste explicite de colonnes.

Utilisation : python pipeline_etapes/03_selection_variables.py
"""

import _commun
from cmapss_tl import FEATURE_SETS, SENSOR_DESCRIPTIONS, SENSORS_14, SUBSETS, assign_conditions, load_subset
from cmapss_tl.constants import SENSOR_COLS

import pandas as pd


def main() -> None:
    _commun.parser(__doc__, cible=False).parse_args()

    _commun.titre("Étape 3 - Valeurs distinctes de chaque capteur à condition de vol fixée")
    distinct = {}
    for jeu in SUBSETS:
        r = load_subset(jeu)
        df = r.train.assign(condition=assign_conditions(r.train))
        distinct[jeu] = df.groupby("condition")[SENSOR_COLS].nunique().max()
    table = pd.DataFrame(distinct)
    table.insert(0, "capteur", [SENSOR_DESCRIPTIONS[c] for c in table.index])
    table["gardé"] = ["oui" if c in SENSORS_14 else "" for c in table.index]
    _commun.afficher(table)

    _commun.titre("Jeux de variables disponibles")
    for nom, colonnes in FEATURE_SETS.items():
        print(f"{nom:<10} ({len(colonnes):>2} variables) : {', '.join(colonnes)}")


if __name__ == "__main__":
    main()
