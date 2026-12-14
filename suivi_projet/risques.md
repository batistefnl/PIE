# Registre des risques

P = probabilité, G = gravité, chacune de 1 à 5. Niveau = P × G (1 à 25) : 1 à 6 faible,
8 à 12 moyen, 15 à 25 élevé. Alerte si 3 risques ou plus sont ouverts à un niveau ≥ 12.

Stratégies : **Ev** évitement, **At** atténuation, **Ac** acceptation, **Tr** transfert.

Revoir le registre à chaque point d'avancement : mettre à jour P et G, clore ce qui est passé.

| Id | Risque | Impact | P | G | Niv. | Strat. | État |
|---|---|---|---|---|---|---|---|
| R01 | Écart de domaine trop grand (FD002 et FD004 : 6 régimes) | Le transfert ne fait pas mieux qu'un entraînement de zéro | 3 | 5 | **15** | At | Ouvert |
| R02 | Surapprentissage avec très peu de données cibles | Résultats instables | 2 | 4 | 8 | At | Ouvert |
| R03 | Fuite de données (découpage non fait par moteur, normalisation sur le test) | Performances surestimées | 1 | 4 | 4 | Ev | Ouvert |
| R04 | Limites de calcul (Colab, GPU) | Expériences retardées | 1 | 2 | 2 | Ac | Ouvert |
| R05 | Disponibilité réduite (examens, cours, stage) | Retard | 4 | 2 | 8 | Ac | Ouvert |
| R06 | Modèles individuels non comparables, sélection longue | Retard de L3 | 3 | 4 | 12 | Ev | **Clos** le 27/11 (L3 terminé) |
| R07 | Attentes du client sur la « méthodologie » mal comprises | Livrable non conforme | 2 | 5 | 10 | Ev | Ouvert |
| R08 | Résultats non reproductibles (graines, versions) | Résultats contestables | 2 | 3 | 6 | Ev | Ouvert |
| R09 | Perte de code ou de résultats | Travail à refaire | 1 | 3 | 3 | Ev | Ouvert |
| R10 | Dérive du chemin critique (36 h de marge, MVP prêt le jour même du pilotage) | Jalons MVP / MMP non tenus | 3 | 4 | **12** | At | Ouvert |
| R11 | Évolution des exigences du client après la baseline | Réplanification | 2 | 3 | 6 | At | Ouvert |

## Réponses

| Id | Réponse | Plan de contingence | Resp. |
|---|---|---|---|
| Rep01 | Normaliser par condition de vol. Toujours comparer à un modèle entraîné de zéro sur la cible. | Adaptation de domaine (CORAL, DANN). Sinon, documenter le résultat négatif dans la méthodologie. | BF |
| Rep02 | Geler les couches basses, régulariser, early stopping. Moyenner sur au moins 5 tirages de moteurs cibles. | Réduire le modèle ou relever le nombre minimal de moteurs cibles. | BF |
| Rep03 | Découpage par moteur imposé dans `cmapss_tl`, normalisation sur le train seul, relecture croisée, tests pytest. | Corriger la pipeline et relancer les expériences concernées. | AJ |
| Rep04 | Modèles légers, données préparées en cache. | Machines de l'école, cluster ([slurm/](../slurm/README.md)), Colab Pro ou PC personnels. | MG |
| Rep05 | Suivre la charge chaque semaine par rapport à la baseline. | Reporter L6, puis réduire A7.3 ; valider en pilotage. | MG |
| Rep06 | Protocole commun obligatoire, critères de sélection fixés avant la comparaison. | Vote d'équipe ; le client tranche. | FU |
| Rep07 | Valider le format de la méthodologie avec le client dès le MVP. | Point dédié avec les clients ; ajuster au pilotage du 13/01. | MG |
| Rep08 | Graines fixées, dépendances figées (`uv.lock`), configurations versionnées, hash des données vérifié. | Relancer les expériences clés depuis Git. | ME |
| Rep09 | Git avec commits fréquents, résultats sur le Drive. | Restaurer depuis Git ou l'historique du Drive. | MG |
| Rep10 | Comparer chaque semaine l'avancement à la courbe de référence ; priorité au chemin critique ; ne pas lancer L6 avant L5. | Réduire ou reporter L6, puis alléger A7.3 ; décision en pilotage. | MG |
| Rep11 | Toute demande de changement passe par le pilotage avec une analyse d'impact. | Nouvelle baseline validée par le client et la coach. | MG |
