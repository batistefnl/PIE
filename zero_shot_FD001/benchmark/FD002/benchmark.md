# Benchmark FD002

Le test couvre 259 moteurs, dont 88 à 50 cycles ou moins de la panne. La pipeline a complété 6 fenêtres courtes.
Normalisation par condition de vol sur 208 moteurs cibles du réservoir, sans étiquettes.
Configuration 033a20cda7b5 et données 9997813fb320.

Les scores sont des moyennes ± écart-type sur les graines 1, 2 et 3. La RUL réelle est plafonnée à 125 cycles sauf pour les mesures brutes. Les prédictions restent libres. Un biais positif indique une surestimation de la durée de vie restante. Le R² est sans unité.

| Modèle | RMSE | MAE | R² | RMSE brute | MAE brute | R² brut | RMSE ≤ 50 | Biais |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 18.31 ± 0.77 | 14.50 ± 0.47 | 0.818 ± 0.015 | 30.60 ± 0.37 | 21.93 ± 0.46 | 0.676 ± 0.008 | 12.88 ± 0.38 | -1.91 ± 0.10 |
| LSTM | 23.21 ± 1.23 | 17.19 ± 0.93 | 0.707 ± 0.031 | 32.84 ± 0.88 | 24.47 ± 0.92 | 0.627 ± 0.020 | 27.89 ± 1.49 | 4.54 ± 1.21 |
| MLP | 27.58 ± 0.48 | 20.11 ± 0.37 | 0.587 ± 0.014 | 35.39 ± 0.50 | 27.53 ± 0.44 | 0.567 ± 0.012 | 35.41 ± 0.63 | 10.04 ± 0.57 |
| TCN | 28.01 ± 2.48 | 21.44 ± 2.08 | 0.572 ± 0.077 | 37.09 ± 1.71 | 28.55 ± 1.93 | 0.524 ± 0.044 | 35.23 ± 4.99 | 6.96 ± 3.36 |
| Transformer | 29.05 ± 3.76 | 23.29 ± 2.57 | 0.537 ± 0.120 | 40.11 ± 4.32 | 30.48 ± 2.90 | 0.439 ± 0.120 | 22.09 ± 2.04 | -12.80 ± 7.82 |

![RMSE par graine](rmse.png)

## Écarts au meilleur RMSE

Le bootstrap apparié reprend les 10 000 tirages du protocole FD001. Pour chaque moteur, on moyenne les erreurs quadratiques des trois graines avant de calculer la racine de la moyenne sur les moteurs. L’écart peut donc différer légèrement de la différence des RMSE du tableau. Un intervalle contenant zéro ne permet pas de départager les modèles à ce seuil.

| Modèle | Écart à XGBoost | IC à 95 % | Part de victoires de la référence |
|---|---|---|---|
| LSTM | +4.91 | [+2.54, +7.36] | 100.0% |
| MLP | +9.26 | [+6.34, +12.20] | 100.0% |
| TCN | +9.76 | [+6.48, +13.50] | 100.0% |
| Transformer | +10.89 | [+9.15, +12.80] | 100.0% |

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

[Prédictions individuelles](../../resultats/FD002/predictions.csv) · [Détails de la pipeline](../../resultats/FD002/pipeline.json)
