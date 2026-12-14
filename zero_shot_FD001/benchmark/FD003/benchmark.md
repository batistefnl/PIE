# Benchmark FD003

Le test couvre 100 moteurs, dont 29 à 50 cycles ou moins de la panne. La pipeline a complété 0 fenêtres courtes.
Normalisation par condition de vol sur 80 moteurs cibles du réservoir, sans étiquettes.
Configuration 47e31636b027 et données 365ba98da1a3.

Les scores sont des moyennes ± écart-type sur les graines 1, 2 et 3. La RUL réelle est plafonnée à 125 cycles sauf pour les mesures brutes. Les prédictions restent libres. Un biais positif indique une surestimation de la durée de vie restante. Le R² est sans unité.

| Modèle | RMSE | MAE | R² | RMSE brute | MAE brute | R² brut | RMSE ≤ 50 | Biais |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 19.05 ± 0.54 | 14.59 ± 0.64 | 0.763 ± 0.014 | 20.71 ± 0.52 | 16.15 ± 0.64 | 0.750 ± 0.013 | 15.74 ± 0.98 | 0.82 ± 0.62 |
| LSTM | 22.63 ± 1.60 | 18.17 ± 0.95 | 0.665 ± 0.047 | 23.80 ± 1.59 | 19.69 ± 0.98 | 0.669 ± 0.044 | 29.04 ± 5.08 | 9.08 ± 1.26 |
| MLP | 28.86 ± 0.73 | 22.83 ± 1.72 | 0.457 ± 0.028 | 29.25 ± 0.63 | 23.95 ± 1.43 | 0.500 ± 0.022 | 27.65 ± 2.96 | 19.14 ± 2.55 |
| TCN | 32.73 ± 4.74 | 26.69 ± 4.64 | 0.292 ± 0.203 | 33.28 ± 4.52 | 27.05 ± 4.37 | 0.346 ± 0.175 | 35.04 ± 10.58 | 14.76 ± 7.29 |
| Transformer | 32.85 ± 2.36 | 25.93 ± 1.80 | 0.294 ± 0.101 | 32.84 ± 2.38 | 25.98 ± 2.24 | 0.369 ± 0.090 | 35.16 ± 8.79 | 18.30 ± 1.68 |

![RMSE par graine](rmse.png)

## Écarts au meilleur RMSE

Le bootstrap apparié reprend les 10 000 tirages du protocole FD001. Pour chaque moteur, on moyenne les erreurs quadratiques des trois graines avant de calculer la racine de la moyenne sur les moteurs. L’écart peut donc différer légèrement de la différence des RMSE du tableau. Un intervalle contenant zéro ne permet pas de départager les modèles à ce seuil.

| Modèle | Écart à XGBoost | IC à 95 % | Part de victoires de la référence |
|---|---|---|---|
| LSTM | +3.62 | [+0.95, +6.47] | 99.6% |
| MLP | +9.81 | [+6.43, +13.43] | 100.0% |
| Transformer | +13.86 | [+11.28, +16.45] | 100.0% |
| TCN | +13.91 | [+9.24, +18.42] | 100.0% |

![Prédictions par moteur](predictions.png)

## Entraînement sur FD001

La validation et les durées ci-dessous concernent uniquement FD001. Les durées incluent la validation et dépendent des calculs exécutés simultanément.

| Modèle | Taille | RMSE validation FD001 | Durée par graine | Calcul |
|---|---|---|---|---|
| XGBoost | 956 arbres | 13.42 ± 0.05 | 70.3 s | cpu (2 threads) |
| LSTM | 67 137 paramètres | 13.14 ± 0.41 | 99.7 s | cpu (2 threads) |
| MLP | 54 529 paramètres | 12.76 ± 0.26 | 12.2 s | cpu (2 threads) |
| TCN | 51 073 paramètres | 14.21 ± 0.56 | 156.2 s | cpu (2 threads) |
| Transformer | 37 057 paramètres | 14.12 ± 0.34 | 167.2 s | cpu (2 threads) |

## Configurations retenues

- **LSTM** — dropout=0.3912, lr=0.002086, weight_decay=0.0003604, batch_size=128, hidden_size=32, n_layers=3, bidirectional=True
- **MLP** — dropout=0.1756, lr=0.001855, weight_decay=0.0002482, batch_size=64, hidden_size=64, n_layers=3
- **TCN** — channels=32, n_blocks=5, kernel_size=5, dropout=0.1865, lr=0.0007726, weight_decay=1.903e-05, batch_size=128
- **Transformer** — dropout=0.2427, lr=0.0001686, weight_decay=0.0002186, batch_size=128, n_layers=1, d_model=64, n_heads=2
- **XGBoost** — max_depth=6, learning_rate=0.05587, subsample=0.6905, colsample_bytree=0.4412, min_child_weight=14, reg_lambda=0.7778, reg_alpha=0.01217, gamma=0.4382

[Prédictions individuelles](../../resultats/FD003/predictions.csv) · [Détails de la pipeline](../../resultats/FD003/pipeline.json)
