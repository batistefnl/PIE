# Benchmark FD004

Le test couvre 248 moteurs, dont 80 à 50 cycles ou moins de la panne. La pipeline a complété 11 fenêtres courtes.
Normalisation par condition de vol sur 199 moteurs cibles du réservoir, sans étiquettes.
Configuration de13d472262b et données 5b4db1368636.

Les scores sont des moyennes ± écart-type sur les graines 1, 2 et 3. La RUL réelle est plafonnée à 125 cycles sauf pour les mesures brutes. Les prédictions restent libres. Un biais positif indique une surestimation de la durée de vie restante. Le R² est sans unité.

| Modèle | RMSE | MAE | R² | RMSE brute | MAE brute | R² brut | RMSE ≤ 50 | Biais |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 20.76 ± 0.53 | 16.29 ± 0.49 | 0.767 ± 0.012 | 32.94 ± 0.50 | 24.91 ± 0.44 | 0.635 ± 0.011 | 15.92 ± 0.25 | -2.35 ± 0.32 |
| LSTM | 27.56 ± 0.23 | 20.89 ± 0.58 | 0.589 ± 0.007 | 36.47 ± 0.54 | 29.23 ± 0.77 | 0.553 ± 0.013 | 38.78 ± 1.00 | 9.00 ± 0.92 |
| Transformer | 29.92 ± 3.90 | 24.29 ± 3.47 | 0.510 ± 0.125 | 38.02 ± 3.04 | 30.81 ± 2.86 | 0.512 ± 0.076 | 32.66 ± 6.53 | 5.31 ± 3.37 |
| MLP | 34.62 ± 1.35 | 23.55 ± 0.95 | 0.350 ± 0.050 | 40.57 ± 0.80 | 31.48 ± 0.35 | 0.446 ± 0.022 | 51.46 ± 2.50 | 16.62 ± 2.61 |
| TCN | 35.84 ± 4.37 | 27.57 ± 3.27 | 0.298 ± 0.173 | 42.28 ± 3.26 | 32.98 ± 2.89 | 0.396 ± 0.093 | 46.78 ± 8.89 | 12.43 ± 6.20 |

![RMSE par graine](rmse.png)

## Écarts au meilleur RMSE

Le bootstrap apparié reprend les 10 000 tirages du protocole FD001. Pour chaque moteur, on moyenne les erreurs quadratiques des trois graines avant de calculer la racine de la moyenne sur les moteurs. L’écart peut donc différer légèrement de la différence des RMSE du tableau. Un intervalle contenant zéro ne permet pas de départager les modèles à ce seuil.

| Modèle | Écart à XGBoost | IC à 95 % | Part de victoires de la référence |
|---|---|---|---|
| LSTM | +6.80 | [+3.60, +10.29] | 100.0% |
| Transformer | +9.33 | [+7.42, +11.26] | 100.0% |
| MLP | +13.88 | [+9.37, +18.41] | 100.0% |
| TCN | +15.26 | [+11.45, +19.23] | 100.0% |

![Prédictions par moteur](predictions.png)

## Entraînement sur FD001

La validation et les durées ci-dessous concernent uniquement FD001. Les durées incluent la validation et dépendent des calculs exécutés simultanément.

| Modèle | Taille | RMSE validation FD001 | Durée par graine | Calcul |
|---|---|---|---|---|
| XGBoost | 956 arbres | 13.42 ± 0.05 | 70.3 s | cpu (2 threads) |
| LSTM | 67 137 paramètres | 13.14 ± 0.41 | 99.7 s | cpu (2 threads) |
| Transformer | 37 057 paramètres | 14.12 ± 0.34 | 167.2 s | cpu (2 threads) |
| MLP | 54 529 paramètres | 12.76 ± 0.26 | 12.2 s | cpu (2 threads) |
| TCN | 51 073 paramètres | 14.21 ± 0.56 | 156.2 s | cpu (2 threads) |

## Configurations retenues

- **LSTM** — dropout=0.3912, lr=0.002086, weight_decay=0.0003604, batch_size=128, hidden_size=32, n_layers=3, bidirectional=True
- **MLP** — dropout=0.1756, lr=0.001855, weight_decay=0.0002482, batch_size=64, hidden_size=64, n_layers=3
- **TCN** — channels=32, n_blocks=5, kernel_size=5, dropout=0.1865, lr=0.0007726, weight_decay=1.903e-05, batch_size=128
- **Transformer** — dropout=0.2427, lr=0.0001686, weight_decay=0.0002186, batch_size=128, n_layers=1, d_model=64, n_heads=2
- **XGBoost** — max_depth=6, learning_rate=0.05587, subsample=0.6905, colsample_bytree=0.4412, min_child_weight=14, reg_lambda=0.7778, reg_alpha=0.01217, gamma=0.4382

[Prédictions individuelles](../../resultats/FD004/predictions.csv) · [Détails de la pipeline](../../resultats/FD004/pipeline.json)
