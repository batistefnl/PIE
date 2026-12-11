#!/usr/bin/env bash
# Tâche Slurm soumise par slurm/submit.sh, qui fixe les ressources ; ne pas la soumettre à la main.
#
#   run_model.sh experience DOSSIER_CAMPAGNE MANIFESTE [INDEX]
#       Lance la ligne INDEX du manifeste (défaut : $SLURM_ARRAY_TASK_ID) : un script de
#       modeles/ avec toutes ses graines, dans un dossier de travail propre à la tentative,
#       publié dans DOSSIER_CAMPAGNE/results/<id>/ seulement si le script réussit et écrit ses
#       fichiers de résultats et de prédictions.
#   run_model.sh benchmark DOSSIER_CAMPAGNE SCENARIO BRAS ID...
#       Lance benchmark.py sur DOSSIER_CAMPAGNE/results/<ID>/ si tous les résultats sont là.
#
# Code retour : celui du script Python s'il échoue, 1 si la tâche elle-même échoue (manifeste
# illisible, fichiers de résultats absents, publication impossible), 0 sinon. Hors de Slurm
# (test local), INDEX est obligatoire et le nombre de CPU est celui de la machine.

set -euo pipefail

PIE_REPO="${PIE_REPO:-/home/promo27/m.elimami/PIE}"
PIE_ENV="${PIE_ENV:-/scratch/students/m.elimami/envs/pie}"
PY="$PIE_ENV/bin/python"

journal() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
echec() { journal "ÉCHEC : $1" >&2; exit "${2:-1}"; }

# CPU et threads : toutes les bibliothèques de calcul sont limitées aux CPU alloués par Slurm.
# nproc tient compte de OMP_NUM_THREADS : on le retire pour compter les CPU réellement visibles.
preparer_environnement() {
    VISIBLES=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
    CPUS=${SLURM_CPUS_PER_TASK:-$VISIBLES}
    export OMP_NUM_THREADS=$CPUS MKL_NUM_THREADS=$CPUS OPENBLAS_NUM_THREADS=$CPUS
    export NUMEXPR_NUM_THREADS=$CPUS NUMEXPR_MAX_THREADS=$CPUS
    export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib_${SLURM_JOB_ID:-$$}"
    export PATH="$PIE_ENV/bin:$PATH"
    [[ -x $PY ]] || echec "Python introuvable : $PY (variable PIE_ENV)"
    [[ -d $PIE_REPO/modeles ]] || echec "dépôt introuvable : $PIE_REPO (variable PIE_REPO)"
    cd "$PIE_REPO"

    local affinite=""
    if command -v taskset >/dev/null 2>&1; then affinite=$(taskset -cp $$ 2>/dev/null | sed 's/.*: //' || true); fi
    journal "nœud $(hostname) | job ${SLURM_JOB_ID:-local} | CPU alloués ${SLURM_CPUS_PER_TASK:-?}, visibles $VISIBLES${affinite:+ ($affinite)} | mémoire ${SLURM_MEM_PER_NODE:-?} Mo"
    journal "threads : OMP=$OMP_NUM_THREADS MKL=$MKL_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS NUMEXPR=$NUMEXPR_NUM_THREADS"
    if [[ $VISIBLES -gt $CPUS ]]; then
        journal "Attention : $VISIBLES CPU visibles pour $CPUS alloués (cgroups Slurm non confinés) ; les threads restent limités à $CPUS."
    fi
    journal "dépôt $PIE_REPO @ $(git rev-parse --short HEAD 2>/dev/null || echo inconnu)"
}

# Trace de l'exécution, publiée avec les résultats : commande, variables, versions, commit.
tracer() {
    local dossier="$1/execution"
    shift
    mkdir -p "$dossier"
    printf '%q ' "$@" > "$dossier/commande.sh"
    printf '\n' >> "$dossier/commande.sh"
    env | grep -E '^(SLURM_|OMP_|MKL_|OPENBLAS_|NUMEXPR_|PYTHON)' | sort > "$dossier/environnement.txt" || true
    "$PY" -m pip freeze > "$dossier/pip_freeze.txt" 2>/dev/null || true
    { git rev-parse HEAD; git status --porcelain --untracked-files=no; } > "$dossier/git.txt" 2>/dev/null || true
    git diff HEAD > "$dossier/git_diff.patch" 2>/dev/null || true
}

# --------------------------------------------------------------------------------------
# Une expérience (une tâche du job array)
# --------------------------------------------------------------------------------------

ID=""; CAMP=""; REF=""; TRAVAIL=""; LOG=""

# À la sortie, toute erreur (script, tâche, signal de Slurm) est consignée dans etat/<id>.echec,
# lu par submit.sh pour relancer l'expérience.
consigner_echec() {
    local code=$?
    if [[ $code -ne 0 && -n $ID && -d $CAMP/etat ]]; then
        printf 'code\t%s\ntache\t%s\ndate\t%s\nnoeud\t%s\ntravail\t%s\nlog\t%s\n' \
            "$code" "$REF" "$(date '+%F %T')" "$(hostname)" "$TRAVAIL" "$LOG" > "$CAMP/etat/$ID.echec" || true
        journal "échec consigné dans $CAMP/etat/$ID.echec (code $code)" >&2
    fi
}

lier_logs() {
    if [[ -z ${SLURM_ARRAY_JOB_ID:-} || -z ${SLURM_JOB_NAME:-} ]]; then return 0; fi
    mkdir -p "$CAMP/logs"
    local base="${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    LOG="$CAMP/logs/$base.err"
    # Liens relatifs dans logs/ vers les fichiers créés par Slurm (%x_%A_%a).
    ln -sfn "$base.out" "$CAMP/logs/$ID.out" 2>/dev/null || true
    ln -sfn "$base.err" "$CAMP/logs/$ID.err" 2>/dev/null || true
}

lancer_experience() {
    [[ $# -ge 2 ]] || echec "usage : run_model.sh experience DOSSIER_CAMPAGNE MANIFESTE [INDEX]"
    CAMP=$1
    local manifeste=$2 index=${3:-${SLURM_ARRAY_TASK_ID:-}}
    local ligne script graines scenario arguments
    [[ $index =~ ^[1-9][0-9]*$ ]] || echec "index de tâche invalide : « $index »"
    [[ -f $manifeste ]] || echec "manifeste introuvable : $manifeste"
    ligne=$(sed -n "${index}p" "$manifeste")
    [[ -n $ligne ]] || echec "ligne $index absente de $manifeste"
    IFS=$'\t' read -r ID script graines scenario arguments <<< "$ligne"
    if [[ $arguments == - ]]; then arguments=""; fi
    REF="${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-$index}"

    local final="$CAMP/results/$ID"
    if [[ -e $final ]]; then
        journal "$ID déjà terminée ($final existe) : rien à faire."
        exit 0
    fi
    TRAVAIL="$CAMP/travail/$ID/${SLURM_JOB_ID:-local_$$}"
    mkdir -p "$TRAVAIL" "$CAMP/etat" "$CAMP/results" "$CAMP/logs"
    trap consigner_echec EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    lier_logs
    journal "expérience $ID (tâche $REF) : modeles/$script.py, graines $graines, scénario $scenario"
    preparer_environnement

    local -a liste_graines=() liste_arguments=() commande=()
    read -r -a liste_graines <<< "$graines"
    read -r -a liste_arguments <<< "$arguments"
    commande=("$PY" "modeles/$script.py" ${liste_arguments[@]+"${liste_arguments[@]}"}
              --graines "${liste_graines[@]}" --sortie "$TRAVAIL")
    if grep -qF -- '"--threads"' "modeles/$script.py"; then commande+=(--threads "$CPUS"); fi
    tracer "$TRAVAIL" "${commande[@]}"
    journal "commande : ${commande[*]}"

    local debut=$SECONDS code=0
    "${commande[@]}" || code=$?
    [[ $code -eq 0 ]] || echec "modeles/$script.py s'est terminé avec le code $code ; sorties partielles dans $TRAVAIL" "$code"

    local suffixe
    for suffixe in resultats predictions; do
        [[ -s $TRAVAIL/${scenario}_$suffixe.csv ]] || echec "${scenario}_$suffixe.csv absent de $TRAVAIL : la colonne scenario de l'expérience ne correspond pas aux fichiers écrits par le script"
    done

    # Publication atomique (rename sur le même système de fichiers) : results/<id>/ n'existe
    # que complet, et mv -T refuse d'écraser un dossier déjà publié.
    mv -T "$TRAVAIL" "$final" 2>/dev/null || echec "publication impossible dans $final (déjà publié par une autre tâche ?) ; résultats laissés dans $TRAVAIL"
    rmdir "$CAMP/travail/$ID" 2>/dev/null || true
    TRAVAIL=$final
    printf 'tache\t%s\ndate\t%s\nnoeud\t%s\nduree_s\t%s\ncpus\t%s\n' \
        "$REF" "$(date '+%F %T')" "$(hostname)" "$((SECONDS - debut))" "$CPUS" > "$CAMP/etat/$ID.termine"
    rm -f "$CAMP/etat/$ID.echec"
    journal "terminée en $((SECONDS - debut)) s : $final"
}

# --------------------------------------------------------------------------------------
# Benchmark (job dépendant du job array)
# --------------------------------------------------------------------------------------

lancer_benchmark() {
    [[ $# -ge 4 ]] || echec "usage : run_model.sh benchmark DOSSIER_CAMPAGNE SCENARIO BRAS ID..."
    CAMP=$1
    local scenario=$2 bras=$3
    shift 3
    local -a ids=("$@") manquants=() commande=()
    local id suffixe
    for id in "${ids[@]}"; do
        for suffixe in resultats predictions; do
            if [[ ! -s $CAMP/results/$id/${scenario}_$suffixe.csv ]]; then manquants+=("$id/${scenario}_$suffixe.csv"); fi
        done
    done
    [[ ${#manquants[@]} -eq 0 ]] || echec "résultats absents de $CAMP/results : ${manquants[*]} ; benchmark non lancé"

    preparer_environnement
    local sortie="$CAMP/benchmark/${SLURM_JOB_ID:-local_$$}"
    mkdir -p "$sortie"
    commande=("$PY" benchmark.py --resultats "$CAMP/results" --modeles "${ids[@]}"
              --scenario "$scenario" --bras "$bras" --sortie "$sortie")
    tracer "$sortie" "${commande[@]}"
    journal "commande : ${commande[*]}"
    local code=0
    "${commande[@]}" || code=$?
    [[ $code -eq 0 ]] || echec "benchmark.py s'est terminé avec le code $code" "$code"
    ln -sfn "$(basename "$sortie")" "$CAMP/benchmark/dernier"
    journal "benchmark écrit dans $sortie (lien $CAMP/benchmark/dernier)"
}

case ${1:-} in
    experience) shift; lancer_experience "$@" ;;
    benchmark) shift; lancer_benchmark "$@" ;;
    *) echec "usage : run_model.sh experience DOSSIER_CAMPAGNE MANIFESTE [INDEX] | benchmark DOSSIER_CAMPAGNE SCENARIO BRAS ID..." ;;
esac
