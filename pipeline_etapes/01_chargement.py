"""Étape 1 - Chargement des fichiers bruts, contrôles d'intégrité et calcul de la RUL.

Pour chaque jeu FD001 à FD004, `load_subset` lit les trois fichiers texte
(train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt), vérifie la structure (nombre de
moteurs, 26 colonnes, cycles 1, 2, 3... sans trou, aucune valeur manquante, une RUL par
moteur de test) et ajoute la colonne RUL :

- moteurs d'entraînement (jusqu'à la panne) : RUL = dernier cycle - cycle ;
- moteurs de test (arrêtés avant la panne) : RUL = dernier cycle + RUL du fichier - cycle.

Utilisation : python pipeline_etapes/01_chargement.py
"""

import _commun
from cmapss_tl import SUBSETS, load_subset
from cmapss_tl.constants import SUBSET_DESCRIPTIONS

import pandas as pd


def main() -> None:
    _commun.parser(__doc__, cible=False).parse_args()

    _commun.titre("Étape 1 - Chargement des quatre jeux C-MAPSS")
    lignes = []
    for jeu in SUBSETS:
        r = load_subset(jeu)
        duree = r.train.groupby("unit")["cycle"].max()
        longueur_test = r.test.groupby("unit")["cycle"].max()
        rul_test = r.test.groupby("unit")["RUL"].min()
        lignes.append({
            "jeu": jeu,
            "conditions": SUBSET_DESCRIPTIONS[jeu]["conditions"],
            "modes de panne": SUBSET_DESCRIPTIONS[jeu]["fault_modes"],
            "moteurs train": r.n_train_units,
            "moteurs test": r.n_test_units,
            "durée de vie train": f"{duree.min()}-{duree.max()}",
            "longueur test": f"{longueur_test.min()}-{longueur_test.max()}",
            "RUL test": f"{rul_test.min()}-{rul_test.max()}",
            "sha256": r.sha256[:12],
        })
    _commun.afficher(pd.DataFrame(lignes).set_index("jeu"))
    print("\nTous les fichiers ont passé les contrôles d'intégrité.")

    _commun.titre("Aperçu : début du moteur 1 de FD001 (train), avec la RUL calculée")
    r = load_subset("FD001")
    _commun.afficher(r.train[["unit", "cycle", "setting1", "s2", "s3", "s4", "RUL"]].head())


if __name__ == "__main__":
    main()
