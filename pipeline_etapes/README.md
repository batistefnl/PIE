# Pipeline de données, étape par étape (scripts Python)

La même pipeline que [`pipeline_compact.ipynb`](../notebooks/2_preparation_donnees/pipeline_compact.ipynb),
en scripts Python classiques : un fichier par étape, dans l'ordre où la pipeline les exécute.
Chaque script fonctionne seul et affiche ce que fait son étape ; le calcul lui-même est
celui du package [`cmapss_tl`](../cmapss_tl), donc identique à celui des notebooks.

| script | étape |
|---|---|
| `01_chargement.py` | lecture des fichiers bruts, contrôles d'intégrité, calcul de la RUL |
| `02_conditions_de_vol.py` | attribution de l'une des 6 conditions de vol fixes à chaque cycle |
| `03_selection_variables.py` | variables d'entrée : les 24 colonnes sont gardées, description de chacune |
| `04_decoupage_par_moteur.py` | train / validation par moteur, tirage du budget few-shot cible |
| `05_normalisation.py` | z-score par condition de vol, ajusté sur les moteurs d'entraînement |
| `06_fenetres.py` | fenêtres de 30 cycles, RUL plafonnée à 125, complétion des moteurs de test courts |
| `07_assemblage.py` | enchaînement manuel des étapes, puis vérification que `build_transfer_data` donne les mêmes tableaux |
| `08_evaluation.py` | métriques (RMSE, MAE) et plancher de référence (RUL constante) |
| `executer_pipeline.py` | toute la pipeline pour un scénario, export en `.npz` + `.json` |

## Lancer

Depuis la racine du dépôt :

```bash
python pipeline_etapes/01_chargement.py
python pipeline_etapes/04_decoupage_par_moteur.py --source FD001 --cible FD002 --budget 5
python pipeline_etapes/07_assemblage.py --source FD001 --cible FD004 --budget 10 --graine-fewshot 1
```

`--help` donne les options de chaque script. Arguments communs :

- `--source`, `--cible` : jeux FD001 à FD004 ;
- `--budget` : nombre de moteurs cibles étiquetés (`5`), fraction du réservoir (`0.1`) ou `tout` ;
- `--graine-fewshot` : graine du tirage des moteurs cibles.

## Exporter les données d'un scénario

```bash
python pipeline_etapes/executer_pipeline.py --source FD001 --cible FD002 --budget 5 --graine-fewshot 0
```

écrit `sorties/FD001-FD002_n5_s0.npz` (tableaux) et `sorties/FD001-FD002_n5_s0.json`
(configuration, empreintes, numéros des moteurs de chaque jeu). Le dossier `sorties/` n'est pas
versionné.

```python
import numpy as np
d = np.load("sorties/FD001-FD002_n5_s0.npz")
X_train, y_train = d["source_train_X"], d["source_train_y"]   # (N, 30, 24), (N,)
X_test, rul_test = d["target_test_X"], d["target_test_rul"]   # une fenêtre par moteur de test
```

Pour entraîner un modèle, le plus simple reste d'importer le package dans le notebook
(`from cmapss_tl import build_transfer_data`) : voir la section 7 du notebook de la pipeline.
