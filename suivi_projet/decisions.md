# Décisions

Une ligne par décision, la plus récente en haut. Indiquer la raison : c'est elle qu'on oublie.

| Date | Décision | Raison |
|---|---|---|
| 03/12/2026 | Passage au plan prédictif (lots L1 à L8, activités, baseline de 464 h) | Exigé par l'école après le plan adaptatif (Scrum) |
| 03/12/2026 | Responsables par activité fixés dans la matrice RAM (voir [planning.md](planning.md)) | Un responsable unique par livrable |
| 27/11/2026 | 5 familles retenues pour le transfert : MLP, LSTM, TCN, Transformer, XGBoost | Benchmark FD001 sur le même protocole, 3 graines chacune |
| 23/11/2026 | Abandon du score NASA, seules RMSE et MAE sont gardées | Le score est asymétrique et peu lisible ; la RMSE est la référence demandée |
| Novembre 2026 | Les 24 variables sont gardées (3 réglages et 21 capteurs), constantes comprises | Même entrée pour tous les sous-jeux : une variable constante sur FD001 ne l'est pas forcément ailleurs |
| 02/11/2026 | Tâche fixée : régression de la RUL, métrique RMSE | Demande du client, cadre standard sur C-MAPSS |
| 02/11/2026 | Pipeline commune `cmapss_tl` obligatoire pour tous les modèles | Comparaison équitable, mêmes données à l'octet près (hash vérifié) |
| 02/11/2026 | Découpage train / validation 80/20 **par moteur**, graine 42 | Éviter la fuite : un moteur n'est jamais coupé en deux |
| 02/11/2026 | RUL plafonnée à 125 cycles | Un moteur sain ne montre pas d'usure, la RUL n'y est pas prédictible |
| 02/11/2026 | z-score **par condition de vol**, calculé sur les moteurs train seuls | Les 6 conditions décalent les capteurs bien plus que l'usure ; aucune information du test |
| 02/11/2026 | Fenêtres glissantes de 30 cycles, pas de 1 ; en test, la dernière fenêtre de chaque moteur | Format commun (N, 30, 24) pour les 4 familles de réseaux |
| 05/10/2026 | Aucune donnée Airbus, uniquement NASA C-MAPSS | Confidentialité ; projet sans NDA |
