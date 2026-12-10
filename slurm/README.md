# Exécution parallèle CPU sur Slurm (ISAE-SUPAERO)

Soumet les expériences de [`experiments.tsv`](experiments.tsv) en **job array
Slurm CPU**, une tâche par modèle (toutes ses graines à la suite), puis lance
[`benchmark.py`](../benchmark.py) seulement quand les résultats requis sont
disponibles.

Les scripts scientifiques de `modeles/` ne sont **pas** modifiés : ce dossie
n'utilise que leurs options CLI (`--recherche`, `--graines`, `--sortie`,
`--threads` pour les réseaux, etc.).

## Contexte HPC

| Élément | Valeur |
|---|---|
| Cluster | Slurm ISAE-SUPAERO |
| Dépôt | `/home/promo27/m.elimami/PIE` |
| Scratch | `/scratch/students/m.elimami` |
| Environnement Python | `/scratch/students/m.elimami/envs/pie` |
| Python / PyTorch | 3.10.22 / 2.4.1+cpu |
| GPU | aucun |

Campagnes écrites sous `$PIE_RUNS/<campagne>/` (défaut :
`/scratch/students/m.elimami/pie_runs/fd001/`).

## Fichiers

| Fichier | Rôle |
|---|---|
| [`submit.sh`](submit.sh) | Lit `experiments.tsv`, reprend les expériences terminées / en file / en échec, soumet le job array et le benchmark |
| [`run_model.sh`](run_model.sh) | Tâche Slurm : lance un script de `modeles/` ou `benchmark.py`, fixe les threads, publie les résultats |
| [`experiments.tsv`](experiments.tsv) | Une ligne = une tâche (id, script, graines, scénario, arguments) |

## Principe

1. **Une ligne du TSV = une tâche du job array.** Les graines d'un même modèle
   restent dans la même tâche et le même dossier de sortie : on ne les
   parallélise pas (sinon elles écraseraient le même `*_resultats.csv`).
2. **Concurrence limitée** via `--array=1-N%<max>` (défaut : 3 tâches au plus
   en même temps). Les cinq recherches ne partent donc pas toutes ensemble.
3. **CPU respectés** : `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
   `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` et `--threads` (réseaux) sont
   fixés à `--cpus-per-task`.
4. **Sorties sans écrasement** : chaque tentative écrit dans
   `travail/<id>/<jobid>/`, puis un `mv` atomique publie dans `results/<id>/`
   seulement si le script a réussi et a produit les CSV attendus.
5. **Reprise** : une expérience déjà dans `results/<id>/` ou encore dans la
   file Slurm est sautée ; une expérience en échec ou interrompue est
   resoumise.
6. **Benchmark** soumis avec `--dependency=afterok:...` : il ne démarre que si
   toutes les expériences du scénario ont réussi.

## Première soumission

Sur un nœud de connexion, depuis la racine du dépôt :

```bash
cd /home/promo27/m.elimami/PIE
# optionnel : source de l'environnement pour vérifier les imports en local
# source /scratch/students/m.elimami/envs/pie/bin/activate

# Voir le plan sans rien soumettre
slurm/submit.sh --dry-run

# Soumettre la campagne FD001 (3 tâches simultanées au plus, 8 CPU / 16 Go)
slurm/submit.sh
```

Options utiles :

```bash
slurm/submit.sh --max-simultanees 2          # au plus 2 modèles en parallèle
slurm/submit.sh --cpus 4 --mem 8G --temps 04:00:00
slurm/submit.sh --ids lstm,tcn              # sous-ensemble
slurm/submit.sh --sans-benchmark            # expériences seulement
slurm/submit.sh --benchmark-seul            # benchmark si les résultats sont prêts
slurm/submit.sh --partition NOM -- --qos=NOM
```

Variables d'environnement (surchargeables) :

```bash
export PIE_REPO=/home/promo27/m.elimami/PIE
export PIE_ENV=/scratch/students/m.elimami/envs/pie
export PIE_RUNS=/scratch/students/m.elimami/pie_runs
```

## Suivi

Remplacer `JOBS` par les numéros affichés à la soumission (job array et
benchmark) :

```bash
# File d'attente (une ligne par tâche du job array grâce à -r)
squeue -r -j JOBS
squeue -r -u "$USER"

# Historique et codes de retou
sacct -j JOBS --format=JobID%-18,JobName%-26,State,ExitCode,Elapsed,AllocCPUS,MaxRSS

# État des expériences vu par submit.sh (terminé / en file / échec)
slurm/submit.sh --dry-run
```

États Slurm courants : `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`,
`TIMEOUT`, `CANCELLED`. `ExitCode` `0:0` = succès.

## Logs

Sous `$PIE_RUNS/<campagne>/logs/` :

| Fichier | Contenu |
|---|---|
| `pie_<campagne>_<array>_<tâche>.out` / `.err` | stdout / stderr d'une tâche du job array |
| `<id>.out` / `<id>.err` | liens symboliques vers la dernière tentative de l'expérience |
| `pie_<campagne>_benchmark_<job>.out` / `.err` | logs du benchmark |

```bash
CAMP=/scratch/students/m.elimami/pie_runs/fd001
tail -f "$CAMP/logs/lstm.out"
tail -f "$CAMP/logs/lstm.err"
less "$CAMP/logs/pie_fd001_"*.e
```

En cas d'échec, `etat/<id>.echec` contient le code retour, la tâche Slurm et
le chemin du dossier de travail (sorties partielles).

## Reprise après échec ou interruption

```bash
# Annuler une campagne en cours
scancel JOB_ARRAY BENCHMARK_ID

# Voir ce qui reste à faire
slurm/submit.sh --dry-run

# Resoumettre : saute les expériences terminées ou encore dans la file,
# relance les échecs / interruptions, et replanifie le benchmark
slurm/submit.sh
```

Pour relancer uniquement le benchmark une fois tous les modèles terminés :

```bash
slurm/submit.sh --benchmark-seul
```

## Résultats

```
$PIE_RUNS/fd001/
├── results/<id>/                 # publié seulement en cas de succès
│   ├── FD001_resultats.csv
│   ├── FD001_predictions.csv
│   ├── FD001_params.json         # si --recherche
│   └── execution/                # commande, env, pip freeze, commit
├── benchmark/dernier/            # sortie de benchmark.py
├── travail/<id>/<jobid>/         # tentatives non publiées (échec)
├── etat/                         # .soumis, .termine, .echec
├── logs/
└── soumissions/                  # manifeste de chaque soumission
```

Le benchmark lit `$CAMP/results/<id>/` et écrit dans
`$CAMP/benchmark/<jobid>/` (lien `dernier/`).

## Table des expériences

Éditer [`experiments.tsv`](experiments.tsv) (séparateur : **tabulations**).
Colonnes : `id`, `script`, `graines`, `scenario`, `arguments`.

- `graines` : passées à `--graines`, exécutées **séquentiellement** dans la
  tâche.
- `scenario` : préfixe des fichiers écrits (`FD001`, ou
  `FD001-FD002_n5_s0` avec `--cible`).
- Ne pas mettre `--sortie`, `--graines` ni `--threads` dans `arguments` :
  `run_model.sh` les fixe.

Exemple de transfert (commenté dans le TSV) :

```text
lstm_fd002_n5	lstm	1 2 3	FD001-FD002_n5_s0	--cible FD002 --budget 5 --graine-fewshot 0 --recherche
```

## Valeurs par défaut

| Paramètre | Défaut |
|---|---|
| Campagne | `fd001` |
| Tâches simultanées | 3 |
| CPU / mémoire / temps par modèle | 8 / 16G / 08:00:00 |
| CPU / mémoire / temps du benchmark | 2 / 4G / 00:30:00 |
| Scénario / bras du benchmark | `FD001` / `source` |
| Graines | `1 2 3` (reproductibles, fixées dans le TSV) |
