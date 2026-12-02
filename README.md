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
data/                                       Dataset NASA C-MAPSS (voir plus bas)
├── readme.txt                              Description officielle des données
├── train_data/                             train_FD001.txt … train_FD004.txt
└── test_data/                              test_FD00x.txt + RUL_FD00x.txt (RUL réelle)

notebooks/
├── 1_exploration/
│   ├── exploration_initiale.ipynb          Premier chargement et exploration des données
│   └── comparaison_FD001-FD004.ipynb       Comparaison des 4 sous-jeux (capteurs constants, RUL…)
├── 2_preparation_donnees/
│   ├── pipeline_detaille.ipynb             Préparation commune, version commentée et expliquée
│   └── pipeline_compact.ipynb              Même préparation, version courte à réutiliser
├── 3_machine_learning/
│   ├── sklearn_regression.ipynb            Régressions scikit-learn (MLP, Random Forest, SVR)
│   ├── sklearn_regression_rapide.ipynb     Même chose, version optimisée + score par zone de RUL
│   ├── sklearn_regression_gridsearch.ipynb Recherche d'hyperparamètres (GridSearchCV)
│   └── xgboost.ipynb                       XGBoost + Optuna
└── 4_deep_learning/                        (PyTorch)
    ├── mlp.ipynb                           MLP (préparation des données incluse)
    ├── mlp_modele_seul.ipynb               Définition / entraînement du MLP seul
    ├── lstm.ipynb                          LSTM + Optuna
    ├── tcn.ipynb                           Temporal Convolutional Network + Optuna
    ├── transformer.ipynb                   Transformer sur variables filtrées + Optuna
    └── transformer_toutes_variables.ipynb  Transformer 24 variables + tests de transfert FD00x
```

## Démarche commune

1. Chargement de `train_FD00x`, `test_FD00x`, `RUL_FD00x`
2. Calcul de la RUL par moteur, découpage train/validation **par moteur**
3. Suppression des capteurs constants, normalisation Z-score
4. Fenêtres glissantes de 30 cycles
5. Plafonnement de la RUL
6. Entraînement et recherche d'hyperparamètres (Optuna / GridSearchCV)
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
| FD004 | 248 / 249            | 6                 | 2 (HPC + Fan)  |

Source : [Kaggle — CMAPSS Jet Engine Simulated Data](https://www.kaggle.com/datasets/palbha/cmapss-jet-engine-simulated-data).

Chaque ligne = un cycle moteur : id moteur, cycle, 3 réglages opérationnels, 21 capteurs.
Les fichiers sont dans `data/` (≈ 43 Mo). Les notebooks les lisent par défaut sur le Drive
(`MyDrive/PIE/CMAPSS_dataset/`), qui a la même structure `train_data/` / `test_data/`.

## Lancer un notebook

**Sur Google Colab (recommandé)** : ouvrir le notebook depuis GitHub (*Fichier → Ouvrir un notebook → GitHub*),
puis exécuter ; la première cellule monte le Drive.

**En local** :

```bash
pip install -r requirements.txt
jupyter notebook
```

puis remplacer le chemin `/content/drive/MyDrive/PIE/CMAPSS_dataset` en tête du notebook par
`../../data` (chemin du dossier `data/` vu depuis un notebook).
