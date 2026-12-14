# Avancement

Mettre à jour chaque semaine : la date, l'état, les résultats et le tableau de bord. Garder les
anciens états en bas, dans l'historique.

## État au 14/12/2026 (revue technique)

- **Terminé :** L2 (données, protocole) et L3 (modèle de référence FD001). Stories US01 à US07.
- **En cours :** A4.1, évaluation sans adaptation des modèles FD001 sur FD002, FD003 et FD004
  ([zero_shot_FD001/](../zero_shot_FD001/)). Fin prévue le 04/12 : **à confirmer**.
- **Suivant :** A4.2 fine-tuning FD001 → FD002 et A4.4 stratégies d'échantillonnage, puis A4.3
  courbe de frugalité, pour le pilotage du 13/01/2027.

À compléter par l'équipe : état réel d'A4.1, heures consommées depuis le 03/12.

## Résultats obtenus

### Benchmark FD001 (A3.2)

5 familles, 3 graines chacune, mêmes données pour tous. RMSE sur la RUL plafonnée à 125, en cycles.
Détail : [results/benchmark/FD001_benchmark.md](../results/benchmark/FD001_benchmark.md).

| Modèle | RMSE test | MAE test | Taille |
|---|---|---|---|
| XGBoost | 13,08 ± 0,10 | 10,17 | 1 185 arbres |
| MLP | 14,06 ± 0,43 | 10,84 | 54 529 paramètres |
| LSTM | 14,16 ± 0,35 | 10,09 | 67 137 paramètres |
| TCN | 14,74 ± 0,21 | 10,88 | 51 073 paramètres |
| Transformer | 15,66 ± 0,89 | 11,94 | 37 057 paramètres |

Bootstrap apparié : XGBoost, MLP et LSTM ne sont pas significativement différents. TCN et
Transformer sont significativement moins bons que XGBoost. Pour situer : prédire la moyenne donne
une RMSE d'environ 40 à 44 cycles.

### Évaluation sans adaptation (A4.1, en cours)

Les 5 configurations retenues sont réentraînées sur FD001, puis appliquées telles quelles à FD002,
FD003 et FD004. Un contrôle « FD003 normalisé avec les statistiques de FD001 » sépare l'effet du
domaine de l'effet de la normalisation. Scripts dans [zero_shot_FD001/](../zero_shot_FD001/) :
`entrainer.py`, `evaluer.py`, `verifier.py`, `comparer.py`, `presentation.py`.

Résultats : à reporter ici quand ils sont validés.

## Tableau de bord

| Indicateur | Mesure | Seuil d'alerte |
|---|---|---|
| Avancement | Avancement réalisé (%) comparé à la courbe de référence | Écart > 10 points |
| Délai | Fin réelle ou prévue des activités du chemin critique | Retard > 3 jours ouvrés |
| Charge | Heures consommées / heures prévues (budget 500 h) | Écart > 20 % |
| Performance technique | RMSE transférée et nombre de moteurs cibles, comparés à un entraînement de zéro | Gain visible seulement avec 3/4 des moteurs cibles |
| Risques | Risques ouverts de niveau ≥ 12 | ≥ 3 |

| Indicateur | Prévu | Réalisé | Écart |
|---|---|---|---|
| Avancement | 34,7 % au 03/12 | L2 et L3 terminés, A4.1 en cours | Conforme au 03/12 |
| Charge | 161 h au 03/12 | 150 h sur 500 h | -7 %, conforme |
| Risques ≥ 12 | | R01 (15), R10 (12) | Conforme, R06 clos |
| Prochain jalon | Pilotage MVP du 13/01/2027 | | A4.1 à A4.3 à finir, sans marge |

## Historique

- **03/12/2026 :** fin de L3, A4.1 en cours. 150 h consommées. Plan prédictif rédigé.
- **27/11/2026 :** L3 terminé : benchmark FD001 des 5 familles, modèles retenus.
- **06/11/2026 :** L2 terminé : pipeline commune et protocole d'évaluation.
