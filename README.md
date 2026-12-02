# PIE MSXS-03 — Adaptation frugale d'un modèle ML à un domaine connexe

Projet Ingénierie & Entreprise (PIE) ISAE-SUPAERO 2026/2027.

**Objectif :** au lieu de réentraîner un modèle de zéro avec peu de données, adapter un modèle
déjà appris sur un domaine source vers un domaine connexe (transfer learning).
Le cas d'usage est la prédiction de la **RUL** (Remaining Useful Life, nombre de cycles restants
avant panne) de turboréacteurs à partir du jeu de données NASA **C-MAPSS**.

**Livrables :** méthodologie générique documentée d'adaptation de modèle + code Python lisible et reproductible.

## Données C-MAPSS

| Jeu   | Moteurs train / test | Conditions de vol | Modes de panne      |
|-------|----------------------|-------------------|---------------------|
| FD001 | 100 / 100            | 1 (niveau mer)    | 1 (HPC)             |
| FD002 | 260 / 259            | 6                 | 1 (HPC)             |
| FD003 | 100 / 100            | 1 (niveau mer)    | 2 (HPC + Fan)       |
| FD004 | 248 / 249            | 6                 | 2 (HPC + Fan)       |

Chaque ligne = un cycle : id moteur, cycle, 3 réglages opérationnels, 21 capteurs.
Les fichiers `RUL_FD00x.txt` donnent la RUL réelle à la fin de chaque série de test.
Détails : `CMAPSS_dataset/test_data/readme.txt` et `CMAPSS_dataset/Damage Propagation Modeling.pdf`.

## Organisation

```
.
├── PIE_MSXS-03.pdf                  # Sujet du projet
├── MSXS-03_PdD.docx                 # Plan de développement
├── ISAE-PIE-PlanProjetAdaptatif-*.docx
├── diapo/                           # Présentations (sprints, modèles, résultats)
└── CMAPSS_dataset/
    ├── train_data/  test_data/      # Données NASA C-MAPSS (FD001–FD004)
    ├── notebook_PIE.ipynb           # Exploration initiale
    ├── comparaison_dataset.ipynb    # Comparaison des 4 sous-jeux (colonnes constantes, RUL…)
    ├── CR/  Avancement/             # Comptes rendus et suivi
    └── modeles/
        ├── pipeline.ipynb, pipeline_compacte.ipynb   # Préparation commune (RUL, normalisation, fenêtres 30 cycles)
        ├── MLP/                     # MLP + pipelines de régression scikit-learn (GridSearchCV)
        ├── XGBoost.ipynb
        ├── LSTM.ipynb
        ├── Modele03TCN_EN.ipynb     # Temporal Convolutional Network
        ├── transformer.ipynb
        └── transformer_toutes_vars_pipeline (1).ipynb  # Transformer 24 variables + tests de transfert FD00x
```

## Pipeline commun aux modèles

1. Chargement de `train_FD00x` / `test_FD00x` / `RUL_FD00x`
2. Calcul de la RUL par moteur et split train/validation **par moteur**
3. Suppression des capteurs constants, normalisation Z-score
4. Fenêtres glissantes de 30 cycles
5. Plafonnement de la RUL (piecewise linear)
6. Entraînement + optimisation des hyperparamètres (Optuna / GridSearchCV)
7. Évaluation : RMSE et score NASA

## Résultats indicatifs (FD001, d'après les sorties des notebooks)

| Modèle | RMSE test | Score NASA |
|--------|-----------|------------|
| TCN    | 14.8 ± 0.4 | 398 ± 63 |
| LSTM   | 15.5 ± 0.4 | 507 ± 37 |

Voir `diapo/resultats_modeles.pptx` pour la comparaison complète.

## Utilisation

Les notebooks sont prévus pour **Google Colab** avec le dossier monté dans
`/content/drive/MyDrive/PIE/`. Cloner ce dépôt à cet emplacement conserve les chemins.

En local :

```bash
pip install -r requirements.txt
jupyter notebook
```

puis adapter la variable de chemin (`/content/drive/MyDrive/PIE/CMAPSS_dataset`) en tête de notebook.
