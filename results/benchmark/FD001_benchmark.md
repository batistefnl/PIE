# Benchmark FD001 (bras « source »)

100 moteurs de test ; tous les modèles ont vu les mêmes données (config_hash 8806bfe95b4f, data_sha256 60f657fb21db).
Moyenne ± écart-type sur les graines. Erreurs en cycles, sur la RUL réelle plafonnée à 125 sauf « RUL brute ». Biais = moyenne de (prédit − réel) : positif, le modèle surestime la RUL, donc annonce la panne trop tard.

| Modèle | Graines | RMSE test | MAE test | RMSE test (RUL brute) | RMSE RUL ≤ 50 | Biais | RMSE val | Taille | Durée / graine |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 3 | 13.08 ± 0.10 | 10.17 ± 0.28 | 14.36 ± 0.14 | 6.74 ± 0.66 | 1.79 ± 0.34 | 13.41 ± 0.05 | 1185 arbres | 29 s |
| MLP | 3 | 14.06 ± 0.43 | 10.84 ± 0.22 | 15.43 ± 0.43 | 7.48 ± 0.47 | 2.94 ± 0.31 | 12.90 ± 0.29 | 54 529 paramètres | 6 s |
| LSTM | 3 | 14.16 ± 0.35 | 10.09 ± 0.11 | 15.43 ± 0.39 | 6.77 ± 0.50 | -0.51 ± 2.02 | 13.06 ± 0.30 | 67 137 paramètres | 31 s |
| TCN | 3 | 14.74 ± 0.21 | 10.88 ± 0.29 | 16.09 ± 0.18 | 8.56 ± 0.55 | 1.06 ± 0.76 | 14.25 ± 0.26 | 51 073 paramètres | 50 s |
| Transformer | 3 | 15.66 ± 0.89 | 11.94 ± 0.72 | 16.70 ± 0.84 | 9.05 ± 2.42 | 3.01 ± 0.76 | 14.17 ± 0.36 | 37 057 paramètres | 32 s |

Durée : entraînement d'une graine, validation comprise (XGBoost : cpu (24 threads), MLP : cpu (8 threads), LSTM : cpu (8 threads), TCN : cpu (8 threads), Transformer : cpu (8 threads)).

## Écart au meilleur modèle

Bootstrap apparié (10000 tirages avec remise des 100 moteurs de test, les mêmes pour les deux modèles) sur l'erreur quadratique de chaque moteur, moyennée sur les graines. L'écart est significatif si son intervalle de confiance à 95 % ne contient pas 0.

| Modèle | Écart de RMSE à XGBoost | IC 95 % | Tirages où XGBoost est meilleur | Significatif |
|---|---|---|---|---|
| MLP | +0.98 | [-0.20 ; +2.19] | 95% | non |
| LSTM | +1.08 | [-0.21 ; +2.29] | 95% | non |
| TCN | +1.66 | [+0.43 ; +2.87] | 100% | oui |
| Transformer | +2.60 | [+1.59 ; +3.59] | 100% | oui |

## Hyperparamètres

- **LSTM** : hidden_size=32, n_layers=3, bidirectional=True, dropout=0.3912, lr=0.002086, weight_decay=0.0003604, batch_size=128
- **MLP** : hidden_size=64, n_layers=3, dropout=0.1756, lr=0.001855, weight_decay=0.0002482, batch_size=64
- **TCN** : dropout=0.1865, lr=0.0007726, weight_decay=1.903e-05, batch_size=128, channels=32, n_blocks=5, kernel_size=5
- **Transformer** : n_layers=1, dropout=0.2427, lr=0.0001686, weight_decay=0.0002186, batch_size=128, d_model=64, n_heads=2
- **XGBoost** : max_depth=6, learning_rate=0.05587, subsample=0.6905, colsample_bytree=0.4412, min_child_weight=14, reg_lambda=0.7778, reg_alpha=0.01217, gamma=0.4382
