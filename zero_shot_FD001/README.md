# C-MAPSS · Transfert zero-shot depuis FD001

[Présentation PowerPoint](Benchmark_zero_shot_FD001.pptx) · [Synthèse](benchmark/synthese.md) · [Tableau complet](benchmark/synthese.csv) · [Cinq exports](joblib/)

## Résultats du transfert

**XGBoost obtient le meilleur RMSE sur les trois jeux cibles.** Sa moyenne à poids égal par jeu est de 19,37 cycles, contre 24,47 pour le LSTM, deuxième sur chaque cible. Sur les moteurs à 50 cycles ou moins de la panne, ces moyennes passent respectivement à 14,85 et 31,91 cycles.

| Jeu | RMSE XGBoost | MAE XGBoost | R² XGBoost | IC à 95 % de l’écart de RMSE du LSTM à XGBoost |
|---|---:|---:|---:|---:|
| FD002 | 18,31 | 14,50 | 0,818 | +2,54 à +7,36 cycles |
| FD003 | 19,05 | 14,59 | 0,763 | +0,95 à +6,47 cycles |
| FD004 | 20,76 | 16,29 | 0,767 | +3,60 à +10,29 cycles |

Le RMSE de XGBoost sur FD001 est de 13,53 cycles après réentraînement, contre 13,08 initialement. Sur FD003, le choix du normaliseur a peu d’effet pour XGBoost (18,92 cycles avec les statistiques FD001), mais beaucoup pour les réseaux. Par exemple, le LSTM passe de 22,63 cycles avec les statistiques FD003 à 40,01 avec celles de FD001.

## Protocole

Les cinq configurations proviennent des fichiers `results/<modèle>/FD001_params.json` du dépôt. Le script vérifie les valeurs contre les colonnes `hp_*` et les empreintes des données et de la configuration du benchmark initial. Chaque candidat est réentraîné sur FD001 avec les graines 1, 2 et 3, sans relancer la recherche d’hyperparamètres.

- Le découpage par moteur de graine 42 réserve 80 moteurs FD001 à l’apprentissage et 20 à la validation. Le test FD001 reste indépendant.
- Les réseaux utilisent AdamW et conservent les poids de la meilleure époque de validation, avec un maximum de 30 époques et une patience de 7. XGBoost utilise au maximum 1 500 arbres et une patience de 50.
- Les cinq fichiers joblib contiennent chacun les trois modèles en mémoire CPU, le normaliseur FD001, les paramètres, les 24 colonnes dans l’ordre, la configuration, les moteurs d’entraînement et de validation et les versions logicielles. L’export compare les prédictions FD001 avant et après rechargement pour chaque graine.
- Pour chaque moteur de test, la pipeline commune utilise les 30 derniers cycles, avec répétition du premier cycle en cas d’historique court. Les prédictions restent en cycles, sans écrêtage. La RUL de référence est plafonnée à 125 pour le classement. Les colonnes brutes utilisent la RUL originale.
- Le RMSE, la MAE, le R², le biais et le RMSE à 50 cycles ou moins de la panne sont calculés par graine. Les tableaux rapportent ensuite les moyennes et écarts-types sur les trois graines. Les nuages de points montrent la prédiction moyenne de chaque moteur. Les intervalles à 95 % utilisent le bootstrap apparié du dépôt, avec 10 000 tirages et la graine 0.

## Ce que signifie zero-shot ici

Les cinq modèles conservent leurs poids FD001. Le budget d’apprentissage cible est nul (`target_n_train=0`). La normalisation par condition de vol suit le mode `target_norm_stats="target_unlabeled"` de `cmapss_tl`. Il s’agit d’une adaptation non supervisée de la normalisation. Elle requiert des observations cibles sans étiquettes. Aucune RUL cible ne sert à apprendre, choisir les paramètres ou normaliser les entrées. Le test ne contribue à aucune statistique de normalisation.

| Jeu | Moteurs utilisés pour la normalisation | Moteurs de test | Fenêtres complétées |
|---|---:|---:|---:|
| [FD001](benchmark/FD001/benchmark.md) | 80 sources | 100 | 0 |
| [FD002](benchmark/FD002/benchmark.md) | 208 cibles | 259 | 6 |
| [FD003](benchmark/FD003/benchmark.md) | 80 cibles | 100 | 0 |
| [FD004](benchmark/FD004/benchmark.md) | 199 cibles | 248 | 11 |

FD001 couvre une des six conditions de FD002 et FD004. Son normaliseur ne connaît ni les moyennes ni les écarts-types des cinq autres. FD003 permet un [contrôle supplémentaire avec le normaliseur FD001 figé](benchmark/FD003_stats_FD001/benchmark.md). Les trois cibles principales utilisent la même règle de normalisation. Le contrôle est exclu du classement moyen.

## Reproduire les calculs

Depuis la racine du dépôt, dans l’environnement Python du projet, les commandes suivantes réutilisent les cinq exports existants. La création du PowerPoint demande aussi `python-pptx` (version utilisée 1.0.2).

```powershell
python zero_shot_FD001/evaluer.py
python zero_shot_FD001/verifier.py
python zero_shot_FD001/comparer.py
python zero_shot_FD001/presentation.py
```

- `evaluer.py` recharge les fichiers joblib, applique la pipeline puis écrit les prédictions par moteur, les scores par graine et les paramètres de normalisation dans `resultats/<jeu>/`. Les champs `rmse_val` et `duree_s` concernent toujours l’entraînement sur FD001.
- `verifier.py` reproduit les prédictions à partir des fichiers de test, des statistiques archivées et des modèles, sans relire les données d’entraînement ni les fichiers RUL. Il vérifie également les empreintes des cinq exports.
- `comparer.py` relit les CSV et recalcule les métriques contre les fichiers RUL officiels. Il reprend les fonctions de `benchmark.py`, ajoute le R² plafonné et brut, et produit les rapports, figures et tableaux dans `benchmark/`.
- [Le manifeste](resultats/exports.json) précise les hyperparamètres exacts, les versions Python et bibliothèques, les empreintes SHA-256 et les durées. Les calculs CPU ont utilisé deux threads par entraînement. Certains entraînements ont tourné simultanément, ce qui affecte les durées. Le matériel et les versions diffèrent du benchmark initial.

Pour **remplacer** les exports par de nouveaux entraînements sur FD001, exécuter `python zero_shot_FD001/entrainer.py` avant les quatre commandes. L’option `--modeles lstm xgb` permet par exemple de limiter les modèles réentraînés. Les fichiers d’origine de `results/` restent intacts.

## Réutiliser un export

Exemple depuis la racine du dépôt pour la première graine du LSTM sur FD002.

```python
import joblib
from cmapss_tl import build_transfer_data
from zero_shot_FD001.entrainer import predire

paquet = joblib.load("zero_shot_FD001/joblib/FD001_lstm.joblib")
donnees = build_transfer_data(source="FD001", target="FD002", target_n_train=0,
                              target_norm_stats="target_unlabeled")
rul = predire(paquet["nom"], paquet["modeles"][1], donnees.target.test,
              paquet["config"]["rul_cap"])
```

Les exports dépendent des classes de `modeles/` et `cmapss_tl/` du dépôt. Les cinq fichiers binaires de ce benchmark sont versionnés dans [joblib/](joblib/). La règle générale du `.gitignore` reste en place pour les nouveaux fichiers `.joblib`.
