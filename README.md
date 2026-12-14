# PIE MSXS-03 — Adaptation frugale d'un modèle ML à un domaine connexe

Projet Ingénierie & Entreprise (PIE), ISAE-SUPAERO 2026/2027.

**Objectif :** adapter un modèle déjà entraîné sur un domaine vers un domaine proche disposant de
peu de données (transfer learning), plutôt que de repartir de zéro.
**Cas d'usage :** prédire la **RUL** (Remaining Useful Life, nombre de cycles restants avant panne)
de turboréacteurs à partir du jeu de données NASA **C-MAPSS**.

> Ce dépôt contient **le code et le dataset**. Les comptes rendus, présentations et documents
> du projet sont sur le **Google Drive** de l'équipe (`MyDrive/PIE/`).

## Organisation

Les dossiers de notebooks sont numérotés dans l'ordre de lecture.

```
cmapss_tl/                                  Pipeline de données commune (package Python testé, voir plus bas)
pipeline_etapes/                            Même pipeline en scripts Python, une étape par fichier (01_… à 08_…)
modeles/                                    Un script par modèle (Transformer, LSTM, MLP, TCN, XGBoost), branché sur la pipeline
benchmark.py                                Compare les modèles à partir de leurs résultats (Lot 3, FD001)
transfert/                                  Lot 4 : transfert FD001 → FD002/3/4 (zéro-shot, fine-tuning du LSTM)
results/                                    Résultats : un sous-dossier par modèle, benchmark/ (Lot 3) et lot4/
tests/                                      Tests de la pipeline (pytest)
data/                                       Dataset NASA C-MAPSS (voir plus bas)
├── readme.txt                              Description officielle des données
├── train_data/                             train_FD001.txt … train_FD004.txt
└── test_data/                              test_FD00x.txt + RUL_FD00x.txt (RUL réelle)

notebooks/
├── 1_exploration/
│   ├── exploration_initiale.ipynb          Premier chargement et exploration des données
│   └── comparaison_FD001-FD004.ipynb       Comparaison des 4 sous-jeux (capteurs constants, RUL…)
├── 2_preparation_donnees/
│   └── pipeline_compact.ipynb              Pipeline commune du benchmark (transfert FD00x → FD00y), justifiée et vérifiée
├── 3_machine_learning/
│   └── xgboost.ipynb                       Gradient boosting (XGBoost) + Optuna
└── 4_deep_learning/                        (PyTorch)
    ├── mlp.ipynb                           MLP (préparation des données incluse)
    ├── mlp_modele_seul.ipynb               Définition / entraînement du MLP seul
    ├── main_MLP.py, MLP_functions.py       MLP en scripts Python
    ├── lstm.ipynb                          LSTM + Optuna
    ├── tcn.ipynb                           Temporal Convolutional Network + Optuna
    └── transformer.ipynb                   Transformer 24 variables + successive halving + tests de transfert FD00x
```

## Pipeline de données commune : `cmapss_tl`

Tous les modèles du benchmark (LSTM, TCN, Transformer, MLP) doivent charger leurs données
avec ce package, pour être comparés sur exactement les mêmes données. Chaque choix est
justifié et vérifié dans [`pipeline_compact.ipynb`](notebooks/2_preparation_donnees/pipeline_compact.ipynb).
La même démarche existe en scripts Python classiques, une étape par fichier, dans
[`pipeline_etapes/`](pipeline_etapes/README.md) (avec un export des tableaux en `.npz`).

```python
from cmapss_tl import build_transfer_data, evaluate
from cmapss_tl.torch_utils import make_loader, predict, seed_everything

data = build_transfer_data(source="FD001", target="FD002", target_n_train=5, fewshot_seed=0)
data.source.train.X          # (N, 30, 24) : fenêtres × cycles × variables
train_loader = make_loader(data.source.train, shuffle=True, seed=0, target_scale=125)
# ... pré-entraînement sur la source, fine-tuning sur data.target.train ...
metrics = evaluate(data.target.test.rul, predict(model, data.target.test, target_scale=125))
results.append({**data.run_info(), "model": "LSTM", **metrics})
```

- **Conditions de vol** : les 6 conditions sont les mêmes points physiques dans les 4 jeux
  (FD001/FD003 = condition 0) ; elles sont attribuées par centroïdes fixes, sans k-means.
- **Normalisation** z-score par condition de vol, ajustée sur les moteurs d'entraînement uniquement.
- **Variables** : toutes les colonnes sont gardées (3 réglages + 21 capteurs = 24 variables),
  aucun capteur n'est retiré.
  Les capteurs sont nommés `s1`…`s21` (anciennement `m1`…`m21`).
- **Fenêtres** de 30 cycles, RUL plafonnée à 125 ; test = dernière fenêtre de chaque moteur.
  Les moteurs de test plus courts que la fenêtre (6 dans FD002, 11 dans FD004) sont complétés
  (padding) au lieu d'être supprimés : tous les moteurs de test sont évalués.
- **Transfert** : découpages par moteur, budget cible en nombre de moteurs (`target_n_train`),
  tirages emboîtés et reproductibles (`fewshot_seed`).
- **Évaluation** : RMSE et MAE, sur la RUL plafonnée (comparable à la littérature)
  et non plafonnée ; `run_info()` donne les empreintes de configuration et de données à
  stocker avec chaque résultat.

Tests : `pip install pytest` puis `pytest` à la racine du dépôt.

## Modèles en scripts : `modeles/` et benchmark

Un script autonome par modèle, qui charge ses données avec `build_transfer_data` :
[`transformer.py`](modeles/transformer.py), [`lstm.py`](modeles/lstm.py), [`mlp.py`](modeles/mlp.py),
[`tcn.py`](modeles/tcn.py) et [`xgb.py`](modeles/xgb.py). Chacun entraîne son modèle sur la source
avec 3 graines (1, 2, 3) et l'évalue sur le test source ; si une cible est donnée (`--cible`), il
l'évalue aussi sans adaptation, après fine-tuning sur les moteurs du budget, et le compare à un
modèle entraîné sur ces seuls moteurs. Les quatre réseaux suivent le même protocole (AdamW, arrêt
anticipé sur la validation, 30 époques au plus, patience de 7) : ils ne diffèrent que par leur
architecture.

`--recherche` choisit les hyperparamètres par *successive halving* sur la validation source : pour
les réseaux, 9 configurations entraînées 3 époques, les 3 meilleures poursuivies jusqu'à 9, la
meilleure jusqu'à 27 ; pour XGBoost, 27 candidats entraînés avec 100, puis 300, puis 1500 arbres.

Chaque script écrit ses résultats dans `results/<modele>/` :

- `FD001_resultats.csv` : une ligne par graine et par bras (`run_info()`, hyperparamètres `hp_*`,
  nombre de paramètres ou d'arbres, durée, RMSE et MAE de test) ;
- `FD001_predictions.csv` : la RUL prédite pour chaque moteur de test ;
- avec `--recherche` : `FD001_params.json` (à réutiliser avec `--params`) et, pour les réseaux,
  `FD001_recherche.csv`.

Avec une cible, les fichiers portent le nom du scénario, par exemple `FD001-FD002_n5_s0_resultats.csv`.

[`benchmark.py`](benchmark.py) relit ces fichiers et compare les modèles. Il vérifie que tous ont vu
les mêmes données (même `config_hash`, mêmes moteurs de test), résume chaque modèle sur ses graines
(RMSE, MAE, RMSE des moteurs proches de la panne, biais, taille, durée) et compare chaque modèle au
meilleur par un bootstrap apparié sur les moteurs de test. Il écrit tableaux et figures dans
`results/benchmark/` :

```bash
python modeles/transformer.py --recherche
python modeles/lstm.py --recherche
python modeles/mlp.py --recherche
python modeles/tcn.py --recherche
python modeles/xgb.py --recherche
python benchmark.py                     # -> results/benchmark/FD001_benchmark.md, figures .png
```

## Lot 4 — transfert : `transfert/`

Les résultats du Lot 3 (`results/<modele>/`, `results/benchmark/`) ne sont pas modifiés ; tout ce
qui suit écrit dans `results/lot4/`. Diaporama : `Lot4_Transfert_resultats.pptx`.

- **A4.1, sans adaptation** — [`zero_shot.py`](transfert/zero_shot.py) réentraîne les 5 modèles du
  Lot 3 sur FD001 (mêmes hyperparamètres, graines 1, 2, 3) et les applique à FD002, FD003 et FD004.
  La normalisation par condition est ajustée sur les moteurs cibles **non étiquetés** (5 des 6
  conditions de FD002/FD004 n'existent pas dans FD001) ; sur FD003, la normalisation FD001 est
  aussi testée. Référence : le même modèle entraîné sur toute la cible.
- **A4.2 à A4.4, fine-tuning du LSTM FD001 → FD002** — [`lstm_fd002.py`](transfert/lstm_fd002.py),
  quatre bras : cible seule (poids aléatoires), FT complet, FT partiel (deux premières couches LSTM
  gelées), FT tête (LSTM gelé). Budgets de 1 à 208 moteurs étiquetés, tirages emboîtés (10 tirages
  pour n ≤ 20, 5 pour n = 50, 3 pour n = 100), 3 graines par tirage. Phases :
  `lr` (taux d'apprentissage par bras, sur la validation et des tirages réservés), `principal`
  (courbe de frugalité), `echantillonnage` (tirage aléatoire ou stratifié par régime de panne ou
  par durée de vie), `normalisation` (statistiques des seuls moteurs étiquetés).
- [`analyse.py`](transfert/analyse.py) — tableaux, tests (bootstrap apparié, Student, Wilcoxon,
  correction de Holm) et figures dans `results/lot4/analyse/`, résumé dans `resume.json`.
- [`presentation.py`](transfert/presentation.py) — le diaporama, sur le modèle de
  `Benchmark_FD001_resultats.pptx`.

```bash
python transfert/zero_shot.py                               # A4.1 (5 modèles × 3 graines × 4 jeux)
python transfert/lstm_fd002.py --phase lr                   # puis : principal, echantillonnage, normalisation
python transfert/analyse.py
python transfert/presentation.py
```

Les tâches tournent en parallèle (`--workers`, un thread par processus) et chaque phase reprend là
où elle s'est arrêtée : une ligne par tâche dans `*_resultats.csv`, les prédictions par moteur dans
`*_predictions.csv` et, pour le LSTM, les courbes d'apprentissage dans `*_trajectoires.csv`. Les
poids des modèles (`modeles_source/`, `modeles_cible/`) ne sont pas versionnés : ils se
régénèrent à l'identique.

## Démarche commune (notebooks existants)

1. Chargement de `train_FD00x`, `test_FD00x`, `RUL_FD00x`
2. Calcul de la RUL par moteur, découpage train/validation **par moteur**
3. Suppression des capteurs constants, normalisation Z-score
4. Fenêtres glissantes de 30 cycles
5. Plafonnement de la RUL
6. Entraînement et recherche d'hyperparamètres (Optuna)
7. Évaluation : RMSE et score NASA

### Résultats indicatifs (FD001)

| Modèle | RMSE test | Score NASA |
|--------|-----------|------------|
| TCN    | 14.8 ± 0.4 | 398 ± 63 |
| LSTM   | 15.5 ± 0.4 | 507 ± 37 |

Comparaison complète : présentation `resultats_modeles.pptx` sur le Drive.

## Données C-MAPSS

| Jeu   | Moteurs train / test | Conditions de vol | Modes de panne |
|-------|----------------------|-------------------|----------------|
| FD001 | 100 / 100            | 1                 | 1 (HPC)        |
| FD002 | 260 / 259            | 6                 | 1 (HPC)        |
| FD003 | 100 / 100            | 1                 | 2 (HPC + Fan)  |
| FD004 | 249 / 248            | 6                 | 2 (HPC + Fan)  |

Source : [Kaggle — CMAPSS Jet Engine Simulated Data](https://www.kaggle.com/datasets/palbha/cmapss-jet-engine-simulated-data).

Chaque ligne = un cycle moteur : id moteur, cycle, 3 réglages opérationnels, 21 capteurs.
Les fichiers sont dans `data/` (≈ 43 Mo) ; `cmapss_tl` les lit là par défaut. Les anciens
notebooks les lisent sur le Drive (`MyDrive/PIE/CMAPSS_dataset/`), qui a la même structure
`train_data/` / `test_data/`.

## Lancer un notebook

**Sur Google Colab** : ouvrir le notebook depuis GitHub (*Fichier → Ouvrir un notebook → GitHub*).
`pipeline_compact.ipynb` clone le dépôt (code + données) dans sa première cellule : pas de
montage du Drive. Si le dépôt est privé, mettre un jeton GitHub dans `REPO_URL`. Les anciens
notebooks montent le Drive dans leur première cellule.

**En local** :

```bash
pip install -r requirements.txt
jupyter notebook
```

`pipeline_compact.ipynb` trouve seul le package et les données. Pour les anciens notebooks,
remplacer le chemin `/content/drive/MyDrive/PIE/CMAPSS_dataset` en tête du notebook par
`../../data` (chemin du dossier `data/` vu depuis un notebook).
