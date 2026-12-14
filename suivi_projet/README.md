# Suivi du projet PIE MSXS-03

Adaptation frugale d'un modèle ML appris dans un domaine à un domaine connexe.
PIE ISAE-SUPAERO 2026/2027, pour Airbus Helicopters. Pas de NDA.

Ce dossier sert à reprendre le projet sans tout relire : contexte, décisions, planning,
avancement, risques et réunions. La référence officielle reste le plan projet
(`ISAE-PIE-PlanProjetPrédictif-MSXS-03-2.docx`, à la racine du dépôt, version du 03/12/2026).

| Fichier | Contenu | Mise à jour |
|---|---|---|
| [avancement.md](avancement.md) | Où on en est, résultats obtenus, prochaines étapes, tableau de bord | Chaque semaine |
| [planning.md](planning.md) | Jalons, lots L1 à L8, activités, responsables, charges | Si le plan change |
| [decisions.md](decisions.md) | Choix techniques et de gestion, avec leur raison | À chaque décision |
| [risques.md](risques.md) | Registre des risques et réponses | À chaque point d'avancement |
| [reunions.md](reunions.md) | Journal des réunions et modèle de compte rendu | Après chaque réunion |

## Contexte

L'apprentissage automatique prend de plus en plus de place dans l'aéronautique, mais les données
coûtent cher à collecter. Pour un nouvel appareil ou une nouvelle configuration de vol, on a
souvent très peu de données.

Airbus Helicopters exploite les données de vol de ses hélicoptères (séries temporelles) pour la
maintenance prédictive. Le besoin : ne pas repartir de zéro à chaque nouvelle configuration, mais
réutiliser un modèle appris sur une configuration proche.

Aucune donnée interne Airbus n'est fournie. Le projet utilise le jeu public **NASA C-MAPSS**
(simulations de dégradation de turboréacteurs). Ses 4 sous-jeux servent de domaines connexes :

| Sous-jeu | Conditions de vol | Modes de panne | Moteurs train / test |
|---|---|---|---|
| FD001 | 1 | 1 | 100 / 100 |
| FD002 | 6 | 1 | 260 / 259 |
| FD003 | 1 | 2 | 100 / 100 |
| FD004 | 6 | 2 | 249 / 248 |

## Problème, vision et objectifs

**Problème :** un modèle de prédiction de RUL (Remaining Useful Life, cycles restants avant la
panne) appris sur un domaine se dégrade sur un domaine connexe. Le réentraîner entièrement demande
beaucoup de données cibles.

**Vision :** « Fournir à Airbus Helicopters une méthodologie reproductible et chiffrée pour
adapter, avec le minimum de données cibles, un modèle prédictif appris sur un domaine source à un
domaine connexe. »

- **O1 :** modèle de référence de RUL sur FD001 (régression, RMSE), protocole sans fuite
  (découpage par moteur).
- **O2 :** adapter le modèle par transfer learning et chiffrer le nombre minimal de moteurs cibles
  pour retrouver une performance proche d'un entraînement complet.
- **O3 :** étendre l'approche à un jeu aux capteurs ou à la structure différents (extension).
- **O4 :** livrer une méthodologie de transfer learning (guide décisionnel) et le code.

**MVP** (pilotage du 13/01/2027) : modèle de référence + transfert FD001 → FD002 avec la courbe
de frugalité RMSE = f(nombre de moteurs cibles).
**MMP** (10/02/2027) : transferts vers FD003 et FD004, matrice de transfert FD001 → FD00i,
méthodologie et code documentés.
**Extension** (priorité « Could ») : jeu hétérogène, par exemple N-CMAPSS.

## Hypothèses à garder en tête

- Données publiques uniquement (C-MAPSS, et d'autres jeux publics si besoin).
- Le livrable client est une **méthodologie** avec code et résultats, pas un modèle industrialisé.
- Tâche : régression de la RUL, évaluée par la RMSE. Le score NASA est abandonné.
- Calcul gratuit : Colab, machines de l'école, PC personnels, cluster via [slurm/](../slurm/README.md).
- Disponibilité : 5 h par semaine et par personne jusqu'au 27/11, puis 6 h. Budget de référence :
  500 h, charge planifiée : 464 h.
- Tout changement de périmètre se décide en réunion de pilotage.

## Parties prenantes

| Personne | Organisation | Rôle |
|---|---|---|
| Ammar Mechouche | Airbus Helicopters, expert Big Data Science (IA, séries temporelles) | Client, commanditaire : valide les livrables aux jalons |
| Caroline Del Cistia Gallimard | Airbus Helicopters, Data Engineer, docteure en ML (maintenance prédictive) | Experte métier et technique |
| Florian Simatos | ISAE-SUPAERO | Référent école, revue technique |
| Sylvie Ponthus | Coach en gestion de projet | Plan projet, suivi, risques |
| Sébastien Prothin | ISAE-SUPAERO | Coordinateur des PIE |

## Équipe

| Id | Nom | Rôle dans le plan |
|---|---|---|
| MG | Martin Guyon | Chef de projet, développeur MLP |
| AJ | Amina Jouichat | Développeuse Gradient Boosting (XGBoost), responsable données et protocole |
| FU | Fernando Urquía Cutillas | Développeur TCN, sélection des modèles |
| BF | Batiste Fancellu | Développeur Transformer, responsable transfer learning |
| ME | Manef Elimani | Développeur LSTM, état de l'art et méthodologie |

Le détail par activité est dans [planning.md](planning.md).

## Où sont les choses

- **Code :** ce dépôt. Pipeline commune [cmapss_tl/](../cmapss_tl/), un script par modèle dans
  [modeles/](../modeles/), benchmark FD001 dans [results/benchmark/](../results/benchmark/FD001_benchmark.md),
  évaluation sans adaptation dans [zero_shot_FD001/](../zero_shot_FD001/).
- **Documents** (comptes rendus, présentations, plan) : Google Drive de l'équipe, `MyDrive/PIE/`.
- **Plan projet :** `ISAE-PIE-PlanProjetPrédictif-MSXS-03-2.docx` à la racine.
