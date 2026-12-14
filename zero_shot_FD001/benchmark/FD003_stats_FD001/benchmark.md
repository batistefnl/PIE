# Benchmark FD003 avec le normaliseur FD001

Le test couvre 100 moteurs, dont 29 à 50 cycles ou moins de la panne. La pipeline a complété 0 fenêtres courtes.
Normalisation par condition de vol sur moteurs d'entraînement source.
Configuration 1aaa4f931fae et données 365ba98da1a3.

Les scores sont des moyennes ± écart-type sur les graines 1, 2 et 3. La RUL réelle est plafonnée à 125 cycles sauf pour les mesures brutes. Les prédictions restent libres. Un biais positif indique une surestimation de la durée de vie restante. Le R² est sans unité.

| Modèle | RMSE | MAE | R² | RMSE brute | MAE brute | R² brut | RMSE ≤ 50 | Biais |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 18.92 ± 0.47 | 13.48 ± 0.32 | 0.767 ± 0.012 | 19.94 ± 0.47 | 14.84 ± 0.31 | 0.768 ± 0.011 | 16.25 ± 0.44 | 2.83 ± 0.09 |
| LSTM | 40.01 ± 5.42 | 26.96 ± 2.45 | -0.057 ± 0.280 | 40.87 ± 5.21 | 28.52 ± 2.45 | 0.015 ± 0.246 | 66.45 ± 11.07 | 17.38 ± 4.34 |
| Transformer | 44.79 ± 12.53 | 30.61 ± 7.93 | -0.376 ± 0.772 | 46.03 ± 11.55 | 31.64 ± 7.43 | -0.288 ± 0.649 | 44.65 ± 44.26 | 4.63 ± 27.22 |
| MLP | 90.79 ± 11.89 | 59.71 ± 7.22 | -4.435 ± 1.447 | 92.20 ± 11.84 | 61.21 ± 7.24 | -4.015 ± 1.310 | 86.80 ± 17.29 | -51.20 ± 7.27 |
| TCN | 116.17 ± 26.61 | 75.54 ± 17.43 | -8.105 ± 4.220 | 115.71 ± 26.49 | 75.46 ± 17.45 | -7.086 ± 3.743 | 177.84 ± 31.40 | 71.96 ± 17.29 |

![RMSE par graine](rmse.png)

## Écarts au meilleur RMSE

Le bootstrap apparié reprend les 10 000 tirages du protocole FD001. Pour chaque moteur, on moyenne les erreurs quadratiques des trois graines avant de calculer la racine de la moyenne sur les moteurs. L’écart peut donc différer légèrement de la différence des RMSE du tableau. Un intervalle contenant zéro ne permet pas de départager les modèles à ce seuil.

| Modèle | Écart à XGBoost | IC à 95 % | Part de victoires de la référence |
|---|---|---|---|
| LSTM | +21.34 | [+13.10, +29.22] | 100.0% |
| Transformer | +27.03 | [+20.49, +33.59] | 100.0% |
| MLP | +72.39 | [+57.76, +86.77] | 100.0% |
| TCN | +99.26 | [+81.21, +116.50] | 100.0% |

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

[Prédictions individuelles](../../resultats/FD003_stats_FD001/predictions.csv) · [Détails de la pipeline](../../resultats/FD003_stats_FD001/pipeline.json)
