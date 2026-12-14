# Transfert de FD001 vers les trois jeux cibles

Les cinq modèles utilisent les poids appris sur FD001. Chaque score est la moyenne des scores des trois graines. Pour les trois cibles, seuls les réglages et capteurs du réservoir d’entraînement sans étiquettes servent à calculer la normalisation par condition. Aucun poids n’est ajusté sur cible.

![RMSE et R² par jeu](synthese.png)

Les teintes foncées indiquent les meilleurs résultats. FD001 sert de référence. La RUL de référence est plafonnée à 125 cycles. Le R² se compare à la prédiction constante de la moyenne du jeu évalué. Un R² négatif indique une erreur quadratique supérieure à celle de cette constante.

## Classement moyen sur les trois cibles

Chaque jeu a le même poids, quel que soit son nombre de moteurs. Le R² moyen est une moyenne des scores par jeu. Les résultats détaillés restent nécessaires pour choisir un modèle par domaine.

| Modèle | RMSE | MAE | R² | RMSE ≤ 50 | Biais |
|---|---|---|---|---|---|
| XGBoost | 19.37 | 15.13 | 0.783 | 14.85 | -1.15 |
| LSTM | 24.47 | 18.75 | 0.654 | 31.91 | +7.54 |
| MLP | 30.35 | 22.17 | 0.465 | 38.17 | +15.27 |
| Transformer | 30.61 | 24.50 | 0.447 | 29.97 | +3.61 |
| TCN | 32.20 | 25.23 | 0.387 | 39.02 | +11.38 |

## Résultats par jeu

| Jeu | Rang | Modèle | RMSE | MAE | R² | Écart RMSE vs FD001 |
|---|---|---|---|---|---|---|
| [FD001](FD001/benchmark.md) | 1 | XGBoost | 13.53 ± 0.30 | 10.39 ± 0.51 | 0.886 ± 0.005 | +0.00 |
| [FD001](FD001/benchmark.md) | 2 | TCN | 14.65 ± 0.47 | 10.93 ± 0.23 | 0.866 ± 0.009 | +0.00 |
| [FD001](FD001/benchmark.md) | 3 | LSTM | 14.66 ± 0.93 | 11.01 ± 1.01 | 0.866 ± 0.017 | +0.00 |
| [FD001](FD001/benchmark.md) | 4 | MLP | 14.72 ± 0.45 | 11.21 ± 0.49 | 0.865 ± 0.008 | +0.00 |
| [FD001](FD001/benchmark.md) | 5 | Transformer | 15.51 ± 0.78 | 11.92 ± 0.75 | 0.850 ± 0.015 | +0.00 |
| [FD002](FD002/benchmark.md) | 1 | XGBoost | 18.31 ± 0.77 | 14.50 ± 0.47 | 0.818 ± 0.015 | +4.78 |
| [FD002](FD002/benchmark.md) | 2 | LSTM | 23.21 ± 1.23 | 17.19 ± 0.93 | 0.707 ± 0.031 | +8.55 |
| [FD002](FD002/benchmark.md) | 3 | MLP | 27.58 ± 0.48 | 20.11 ± 0.37 | 0.587 ± 0.014 | +12.86 |
| [FD002](FD002/benchmark.md) | 4 | TCN | 28.01 ± 2.48 | 21.44 ± 2.08 | 0.572 ± 0.077 | +13.36 |
| [FD002](FD002/benchmark.md) | 5 | Transformer | 29.05 ± 3.76 | 23.29 ± 2.57 | 0.537 ± 0.120 | +13.54 |
| [FD003](FD003/benchmark.md) | 1 | XGBoost | 19.05 ± 0.54 | 14.59 ± 0.64 | 0.763 ± 0.014 | +5.51 |
| [FD003](FD003/benchmark.md) | 2 | LSTM | 22.63 ± 1.60 | 18.17 ± 0.95 | 0.665 ± 0.047 | +7.97 |
| [FD003](FD003/benchmark.md) | 3 | MLP | 28.86 ± 0.73 | 22.83 ± 1.72 | 0.457 ± 0.028 | +14.14 |
| [FD003](FD003/benchmark.md) | 4 | TCN | 32.73 ± 4.74 | 26.69 ± 4.64 | 0.292 ± 0.203 | +18.08 |
| [FD003](FD003/benchmark.md) | 5 | Transformer | 32.85 ± 2.36 | 25.93 ± 1.80 | 0.294 ± 0.101 | +17.34 |
| [FD004](FD004/benchmark.md) | 1 | XGBoost | 20.76 ± 0.53 | 16.29 ± 0.49 | 0.767 ± 0.012 | +7.22 |
| [FD004](FD004/benchmark.md) | 2 | LSTM | 27.56 ± 0.23 | 20.89 ± 0.58 | 0.589 ± 0.007 | +12.89 |
| [FD004](FD004/benchmark.md) | 3 | Transformer | 29.92 ± 3.90 | 24.29 ± 3.47 | 0.510 ± 0.125 | +14.42 |
| [FD004](FD004/benchmark.md) | 4 | MLP | 34.62 ± 1.35 | 23.55 ± 0.95 | 0.350 ± 0.050 | +19.91 |
| [FD004](FD004/benchmark.md) | 5 | TCN | 35.84 ± 4.37 | 27.57 ± 3.27 | 0.298 ± 0.173 | +21.19 |

## Contrôle de la normalisation sur FD003

FD003 permet de conserver les statistiques de FD001 car la condition de vol est identique. FD002 et FD004 comportent cinq conditions absentes de FD001. La pipeline par condition ne peut donc pas leur appliquer directement ce normaliseur. Le contrôle ci-dessous est exclu des moyennes.

| Modèle | RMSE stats FD003 | RMSE stats FD001 | R² stats FD003 | R² stats FD001 |
|---|---|---|---|---|
| XGBoost | 19.05 ± 0.54 | 18.92 ± 0.47 | 0.763 ± 0.014 | 0.767 ± 0.012 |
| LSTM | 22.63 ± 1.60 | 40.01 ± 5.42 | 0.665 ± 0.047 | -0.057 ± 0.280 |
| Transformer | 32.85 ± 2.36 | 44.79 ± 12.53 | 0.294 ± 0.101 | -0.376 ± 0.772 |
| MLP | 28.86 ± 0.73 | 90.79 ± 11.89 | 0.457 ± 0.028 | -4.435 ± 1.447 |
| TCN | 32.73 ± 4.74 | 116.17 ± 26.61 | 0.292 ± 0.203 | -8.105 ± 4.220 |

[Résultats complets du contrôle](FD003_stats_FD001/benchmark.md)

## Reproduction du benchmark source

La configuration, les graines et les données correspondent au benchmark initial. Les versions des bibliothèques et le matériel diffèrent. Les écarts de transfert utilisent le nouveau RMSE FD001.

| Modèle | RMSE initial | RMSE réentraîné | Écart |
|---|---|---|---|
| XGBoost | 13.08 ± 0.10 | 13.53 ± 0.30 | +0.45 |
| TCN | 14.74 ± 0.21 | 14.65 ± 0.47 | -0.09 |
| LSTM | 14.16 ± 0.35 | 14.66 ± 0.93 | +0.50 |
| MLP | 14.06 ± 0.43 | 14.72 ± 0.45 | +0.65 |
| Transformer | 15.66 ± 0.89 | 15.51 ± 0.78 | -0.15 |
