# Benchmark FD001

Le test couvre 100 moteurs, dont 33 à 50 cycles ou moins de la panne. La pipeline a complété 0 fenêtres courtes.
Normalisation par condition de vol sur moteurs d'entraînement source.
Configuration 8806bfe95b4f et données 60f657fb21db.

Les scores sont des moyennes ± écart-type sur les graines 1, 2 et 3. La RUL réelle est plafonnée à 125 cycles sauf pour les mesures brutes. Les prédictions restent libres. Un biais positif indique une surestimation de la durée de vie restante. Le R² est sans unité.

| Modèle | RMSE | MAE | R² | RMSE brute | MAE brute | R² brut | RMSE ≤ 50 | Biais |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 13.53 ± 0.30 | 10.39 ± 0.51 | 0.886 ± 0.005 | 14.73 ± 0.28 | 11.42 ± 0.56 | 0.874 ± 0.005 | 7.66 ± 0.89 | 1.48 ± 0.30 |
| TCN | 14.65 ± 0.47 | 10.93 ± 0.23 | 0.866 ± 0.009 | 15.95 ± 0.24 | 11.98 ± 0.21 | 0.853 ± 0.004 | 7.61 ± 1.95 | 1.02 ± 0.94 |
| LSTM | 14.66 ± 0.93 | 11.01 ± 1.01 | 0.866 ± 0.017 | 15.93 ± 0.96 | 12.01 ± 1.06 | 0.853 ± 0.017 | 7.69 ± 0.87 | 0.13 ± 2.43 |
| MLP | 14.72 ± 0.45 | 11.21 ± 0.49 | 0.865 ± 0.008 | 15.82 ± 0.29 | 12.27 ± 0.50 | 0.855 ± 0.005 | 7.69 ± 0.72 | 4.35 ± 1.15 |
| Transformer | 15.51 ± 0.78 | 11.92 ± 0.75 | 0.850 ± 0.015 | 16.56 ± 0.81 | 12.84 ± 0.83 | 0.841 ± 0.016 | 8.94 ± 2.65 | 2.45 ± 0.21 |

![RMSE par graine](rmse.png)

## Écarts au meilleur RMSE

Le bootstrap apparié reprend les 10 000 tirages du protocole FD001. Pour chaque moteur, on moyenne les erreurs quadratiques des trois graines avant de calculer la racine de la moyenne sur les moteurs. L’écart peut donc différer légèrement de la différence des RMSE du tableau. Un intervalle contenant zéro ne permet pas de départager les modèles à ce seuil.

| Modèle | Écart à XGBoost | IC à 95 % | Part de victoires de la référence |
|---|---|---|---|
| TCN | +1.12 | [+0.01, +2.19] | 97.7% |
| LSTM | +1.15 | [-0.17, +2.50] | 95.5% |
| MLP | +1.19 | [-0.20, +2.56] | 95.1% |
| Transformer | +1.99 | [+0.99, +2.99] | 100.0% |

![Prédictions par moteur](predictions.png)

## Entraînement sur FD001

La validation et les durées ci-dessous concernent uniquement FD001. Les durées incluent la validation et dépendent des calculs exécutés simultanément.

| Modèle | Taille | RMSE validation FD001 | Durée par graine | Calcul |
|---|---|---|---|---|
| XGBoost | 956 arbres | 13.42 ± 0.05 | 70.3 s | cpu (2 threads) |
| TCN | 51 073 paramètres | 14.21 ± 0.56 | 156.2 s | cpu (2 threads) |
| LSTM | 67 137 paramètres | 13.14 ± 0.41 | 99.7 s | cpu (2 threads) |
| MLP | 54 529 paramètres | 12.76 ± 0.26 | 12.2 s | cpu (2 threads) |
| Transformer | 37 057 paramètres | 14.12 ± 0.34 | 167.2 s | cpu (2 threads) |

## Configurations retenues

- **LSTM** — dropout=0.3912, lr=0.002086, weight_decay=0.0003604, batch_size=128, hidden_size=32, n_layers=3, bidirectional=True
- **MLP** — dropout=0.1756, lr=0.001855, weight_decay=0.0002482, batch_size=64, hidden_size=64, n_layers=3
- **TCN** — channels=32, n_blocks=5, kernel_size=5, dropout=0.1865, lr=0.0007726, weight_decay=1.903e-05, batch_size=128
- **Transformer** — dropout=0.2427, lr=0.0001686, weight_decay=0.0002186, batch_size=128, n_layers=1, d_model=64, n_heads=2
- **XGBoost** — max_depth=6, learning_rate=0.05587, subsample=0.6905, colsample_bytree=0.4412, min_child_weight=14, reg_lambda=0.7778, reg_alpha=0.01217, gamma=0.4382

[Prédictions individuelles](../../resultats/FD001/predictions.csv) · [Détails de la pipeline](../../resultats/FD001/pipeline.json)
