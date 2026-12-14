# CLAUDE.md

PIE MSXS-03 (ISAE-SUPAERO 2026/2027, client Airbus Helicopters) : adapter par transfer learning
un modèle de prédiction de RUL appris sur NASA C-MAPSS FD001 vers FD002, FD003 et FD004, avec le
moins possible de données cibles. Le livrable client est une méthodologie chiffrée, avec le code.

Contexte, planning, décisions, risques et avancement : [suivi_projet/](suivi_projet/README.md).
Lire `suivi_projet/README.md` et `suivi_projet/decisions.md` avant un travail qui touche à la
méthode.

## Langue et style

- Tout est en français : code (noms de variables, docstrings, commentaires), README, messages de
  commit, documents. Garder le vocabulaire déjà en place (`graine`, `cible`, `jeu`, `bras`…).
- Aucun emoji ni smiley, nulle part (code, docs, diapos, commits).
- Diapos et documents : épurés, peu d'éléments, aucune répétition d'une diapo à l'autre.

## Organisation du dépôt

| Chemin | Rôle |
|---|---|
| `cmapss_tl/` | Pipeline de données commune (package testé). Tous les modèles passent par elle. |
| `pipeline_etapes/` | La même pipeline en scripts, une étape par fichier |
| `modeles/` | Un script par modèle : `lstm.py`, `mlp.py`, `tcn.py`, `transformer.py`, `xgb.py` |
| `benchmark.py` | Compare les modèles à partir de `results/<modele>/` et écrit `results/benchmark/` |
| `zero_shot_FD001/` | Évaluation sans adaptation des modèles FD001 sur FD002 à FD004 (activité A4.1, en cours) |
| `slurm/` | Lancement des expériences sur le cluster CPU de l'ISAE |
| `notebooks/` | Exploration et premiers modèles (anciens, certains utilisent encore le score NASA) |
| `data/` | Fichiers C-MAPSS bruts (`train_data/`, `test_data/`) |
| `suivi_projet/` | Suivi du projet en Markdown |

Les documents (comptes rendus, présentations) sont sur le Google Drive de l'équipe, pas dans le
dépôt. `*.pdf`, `*.xlsx`, `*.joblib`, `*.pt` et `sorties/` sont ignorés par Git.

## Commandes

Environnement conda local : `C:/Users/batis/miniconda3/envs/PIE/python.exe`. Les dépendances
sont dans `requirements.txt` et `uv.lock`.

```bash
pytest                                   # tests de la pipeline, à la racine
python modeles/lstm.py --recherche       # recherche d'hyperparamètres + 3 graines sur FD001
python modeles/lstm.py --params results/lstm/FD001_params.json --cible FD002 --budget 5   # transfert, 5 moteurs cibles
python benchmark.py                      # -> results/benchmark/FD001_benchmark.md
```

## Règles de méthode (ne pas changer sans décision d'équipe)

- Toujours charger les données avec `cmapss_tl.build_transfer_data` : jamais de prétraitement
  propre à un modèle. Les adaptations de forme (transpose pour le TCN, flatten pour le MLP) se font
  dans le code du modèle.
- Pas de fuite de données : découpage train / validation **par moteur** (80/20, graine 42), et
  normalisation ajustée sur les moteurs train uniquement.
- z-score **par condition de vol** (6 conditions, attribuées par centroïdes fixes).
- Les 24 variables sont gardées (3 réglages + 21 capteurs `s1`…`s21`), même constantes.
- Fenêtres de 30 cycles, pas de 1. RUL plafonnée à 125. En test : dernière fenêtre de chaque
  moteur, et les moteurs trop courts sont complétés, pas supprimés.
- Métriques : RMSE et MAE, sur la RUL plafonnée et brute. **Le score NASA est abandonné** : ne
  pas le réintroduire.
- Graines 1, 2, 3 pour les entraînements. Un résultat de transfert se moyenne sur au moins
  5 tirages de moteurs cibles (`fewshot_seed`). Toujours comparer au modèle entraîné de zéro sur
  les mêmes moteurs cibles.
- Stocker `run_info()` (empreintes de configuration et de données) avec chaque résultat ;
  `benchmark.py` refuse de comparer des résultats faits sur des données différentes.

## Git

- Branche principale : `main`. Chaque membre a sa branche (par exemple `batiste`, `manef`), puis
  fusion dans `main`.
- Ne commiter ni données générées, ni modèles entraînés, ni documents Office lourds sans demande.

## Tenir le suivi à jour

Après un résultat ou une décision importante, proposer de mettre à jour `suivi_projet/` :
`avancement.md` (état, résultats), `decisions.md` (décision et raison), `risques.md`,
`reunions.md`. Dates au format JJ/MM/AAAA.
