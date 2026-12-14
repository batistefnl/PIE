# Planning

Baseline du plan prédictif du 03/12/2026. Calendrier en jours ouvrés, hors 11/11/2026 et du
21/12/2026 au 01/01/2027.

## Jalons

| Date | Jalon | Participants |
|---|---|---|
| 05/10/2026 | Kick-off | Équipe, clients, coach GP, référent |
| 14/10/2026 | Atelier plan de projet | Équipe, coach GP |
| 22/10, 04/11, 23/11/2026 | Points d'étape client | Équipe, clients |
| 02/12/2026 | Point coach GP | Équipe, coach GP |
| **14/12/2026** | **Revue technique** | Équipe, référent école |
| **13/01/2027** | **Réunion de pilotage : jalon MVP** (fin de L4, marge nulle) | Équipe, clients, coach GP, référent |
| **10/02/2027** | **Jalon MMP** (fin de L5), 2e point coach GP | Équipe, coach GP |
| 10/03/2027 | Fin des activités | Équipe |
| **16/03/2027** | **Soutenance finale** | Équipe, clients, coach GP, référent, jury |

Livrables école : plan projet, fiche de synthèse, rapport, présentation et soutenance.

## Lots

| Lot | Contenu | Début | Fin | Charge | Avancement de référence à la fin du lot |
|---|---|---|---|---|---|
| L1 | Gestion de projet | 05/10/2026 | 15/03/2027 | 35 h | 100 % |
| L2 | Données, état de l'art et protocole | 05/10/2026 | 06/11/2026 | 75 h | 19 % |
| L3 | Modèle de référence FD001 | 09/11/2026 | 27/11/2026 | 55 h | 32 % |
| L4 | Transfert FD001 → FD002 (MVP) | 30/11/2026 | 13/01/2027 | 96 h | 57 % |
| L5 | Transferts FD003, FD004 et matrice (MMP) | 14/01/2027 | 10/02/2027 | 80 h | 81 % |
| L6 | Jeu hétérogène (extension, « Could ») | 17/12/2026 | 16/02/2027 | 36 h | 86 % |
| L7 | Méthodologie et code | 28/01/2027 | 24/02/2027 | 43 h | 90 % |
| L8 | Livrables école | 25/02/2027 | 10/03/2027 | 44 h | 100 % |
| | **Total** | | | **464 h** | |

L'avancement d'un lot est pondéré par sa charge. Une activité est plafonnée à 90 % tant que son
livrable n'est pas validé (revue entre pairs, ou par le client pour les activités qu'il approuve).

## Activités

R = responsable de l'activité. Statut au 03/12/2026, à mettre à jour ici et dans
[avancement.md](avancement.md).

| Id | Activité | Livrable | US | Préd. | h | R | Statut |
|---|---|---|---|---|---|---|---|
| A1.1 | Rédaction du plan projet | Plan projet (adaptatif puis prédictif) | | | 10 | MG | En cours |
| A1.2 | Pilotage et réunions | Comptes rendus, tableau de bord, risques | | | 25 | MG | En cours |
| A2.1 | Environnement projet | Git, Drive, Colab, tableur de suivi | US01 | | 8 | BF | Terminé |
| A2.2 | État de l'art RUL et transfer learning | Synthèse bibliographique | US02 | A2.1 | 10 | ME | Terminé |
| A2.3 | Exploration FD001–FD004 | Notebook d'analyse | US03 | A2.1 | 17 | AJ | Terminé |
| A2.4 | Pipeline de préparation | Pipeline commune `cmapss_tl` | US04 | A2.3 | 30 | AJ | Terminé |
| A2.5 | Protocole d'évaluation | Découpage par moteur, RMSE | US05 | A2.3 | 10 | AJ | Terminé |
| A3.1 | Modèles candidats FD001 | MLP, LSTM, TCN, Transformer, XGBoost | US06 | A2.2, A2.4, A2.5 | 45 | FU | Terminé |
| A3.2 | Sélection des modèles de référence | Benchmark FD001 | US07 | A3.1 | 10 | FU | Terminé |
| A4.1 | Évaluation sans adaptation | Perte de performance FD001 → FD002/003/004 | US08 | A3.2 | 18 | FU | En cours |
| A4.2 | Fine-tuning FD001 → FD002 | Modèles adaptés (dernières couches) | US09 | A4.1 | 36 | BF | À venir |
| A4.4 | Stratégies d'échantillonnage | Aléatoire contre stratifié par régime | US11 | A4.1 | 16 | BF | À venir |
| A4.3 | Courbe de frugalité FD002 | RMSE = f(nombre de moteurs cibles) | US10 | A4.2, A4.4 | 26 | BF | À venir |
| A5.1 | Transfert FD001 → FD003 | Résultats FD003 (2 modes de panne) | US12 | A4.3 | 34 | BF | À venir |
| A5.2 | Transfert FD001 → FD004 | Résultats FD004 (6 régimes, 2 modes) | US13 | A4.3 | 34 | FU | À venir |
| A5.3 | Matrice de transfert FD001 → FD00i | Matrice de transfert | US14 | A5.1, A5.2 | 12 | BF | À venir |
| A6.1 | Choix du jeu hétérogène, étude des méthodes | Jeu public retenu, méthodes | US15, US16 | A4.1 | 16 | AJ | À venir |
| A6.2 | Transfert vers le jeu hétérogène | Prototype et analyse | US17 | A6.1 | 20 | FU | À venir |
| A7.1 | Méthodologie (version MMP) | Guide décisionnel | US18 | A5.3 | 15 | ME | À venir |
| A7.2 | Code reproductible | Dépôt documenté, notebooks de démo | US19 | A4.3 | 18 | MG | À venir |
| A7.3 | Compléments méthodologiques | Méthodologie, capteurs différents | US18 | A6.2, A7.1 | 10 | ME | À venir |
| A8.1 | Rapport, fiche de synthèse, présentation | Livrables école | US20 | A7.1, A7.2, A7.3 | 34 | MG | À venir |
| A8.2 | Préparation de la soutenance | Soutenance répétée | US20 | A8.1 | 10 | MG | À venir |

Tout le monde contribue à toutes les activités. Le client approuve A3.2, A4.3, A5.3, A6.2, A7.x et A8.1.

**Chemin critique :** A2.1 → A2.3 → A2.4 → A3.1 → A3.2 → A4.1 → A4.2 → A4.3 → A5.2 → A5.3 →
A7.1 → A7.3 → A8.1 → A8.2. Il n'y a aucune marge pour le MVP : A4.3 doit être fini le 13/01.
A2.2, A2.5, A4.4, A5.1, A6.x et A7.2 ont de la marge. L6 ne doit pas passer avant L5.
