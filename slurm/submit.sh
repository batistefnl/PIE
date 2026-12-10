#!/usr/bin/env bash
# Soumet les expériences de slurm/experiments.tsv en job array Slurm (CPU), puis le benchmark
# des modèles, qui ne démarre qu'une fois toutes les expériences nécessaires réussies.
#
# Une ligne du fichier = une tâche du job array = un script de modeles/ lancé avec toutes ses
# graines, à la suite, dans un dossier qui n'appartient qu'à cette tâche. Les expériences déjà
# terminées ou encore dans la file Slurm sont sautées : relancer la même commande reprend une
# campagne interrompue et relance les expériences en échec.
#
# Exemples, depuis la racine du dépôt :
#   slurm/submit.sh --dry-run
#   slurm/submit.sh
#   slurm/submit.sh --ids lstm,tcn --max-simultanees 2
#   slurm/submit.sh --benchmark-seul
#   slurm/submit.sh --partition NOM -- --qos=NOM
# Détails : slurm/README.md, ou slurm/submit.sh --help.

set -euo pipefail

ICI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIE_REPO="${PIE_REPO:-$(cd "$ICI/.." && pwd)}"
PIE_ENV="${PIE_ENV:-/scratch/students/m.elimami/envs/pie}"
PIE_RUNS="${PIE_RUNS:-/scratch/students/m.elimami/pie_runs}"
export PIE_REPO PIE_ENV

CAMPAGNE=fd001
FICHIER="$ICI/experiments.tsv"
IDS=""
MAX_SIMULTANEES=3
CPUS=8
MEM=16G
TEMPS=08:00:00
PARTITION=""
SCENARIO_BENCHMARK=FD001
BRAS_BENCHMARK=source
BENCHMARK=oui
DRY_RUN=0
SBATCH_EXTRA=()

# Le benchmark lit des CSV et fait un bootstrap : quelques minutes sur 2 CPU.
BENCHMARK_CPUS=2
BENCHMARK_MEM=4G
BENCHMARK_TEMPS=00:30:00

RE_NOM='^[A-Za-z0-9][A-Za-z0-9._-]*$'
RE_ENTIER='^[1-9][0-9]*$'
RE_GRAINE='^[0-9]+$'
RE_MEM='^[1-9][0-9]*[KMGT]?$'
RE_TEMPS='^([0-9]+-)?[0-9]+(:[0-9]{2}){0,2}$'
RE_SCENARIO='^FD00[1-4](-FD00[1-4]_n[0-9]+_s[0-9]+)?$'

usage() {
    cat <<'EOF'
Usage : slurm/submit.sh [options] [-- options sbatch supplémentaires]

Soumet les expériences de slurm/experiments.tsv en job array Slurm CPU, puis benchmark.py
quand toutes les expériences du scénario comparé ont réussi. Les expériences terminées ou
encore dans la file sont sautées : relancer la même commande reprend la campagne.

  -c, --campagne NOM           campagne, dans $PIE_RUNS/NOM (défaut : fd001)
  -f, --fichier FICHIER        table des expériences (défaut : slurm/experiments.tsv)
  -i, --ids ID[,ID...]         ne soumettre que ces expériences
  -j, --max-simultanees N      tâches du job array exécutées en même temps (défaut : 3)
      --cpus N                 CPU par tâche, et threads des modèles (défaut : 8)
      --mem TAILLE             mémoire par tâche, au format sbatch (défaut : 16G)
      --temps DUREE            durée maximale d'une tâche, au format sbatch (défaut : 08:00:00)
      --partition NOM          partition Slurm (défaut : celle du cluster)
      --benchmark-scenario S   scénario comparé par benchmark.py (défaut : FD001)
      --benchmark-bras B       bras comparé par benchmark.py (défaut : source)
      --sans-benchmark         ne pas soumettre le benchmark
      --benchmark-seul         ne soumettre que le benchmark (expériences terminées ou en file)
  -n, --dry-run                afficher l'état des expériences et les commandes sbatch,
                               sans rien soumettre ni écrire
  -h, --help                   afficher cette aide

Tout ce qui suit « -- » est passé tel quel aux deux sbatch (--qos, --account, --constraint...).

Variables d'environnement :
  PIE_REPO   dépôt PIE (défaut : dossier parent de slurm/)
  PIE_ENV    environnement Python (défaut : /scratch/students/m.elimami/envs/pie)
  PIE_RUNS   racine des campagnes (défaut : /scratch/students/m.elimami/pie_runs)
EOF
}

erreur() { printf 'submit.sh : %s\n' "$*" >&2; exit 1; }
attention() { printf 'Attention : %s\n' "$*" >&2; }
valeur() { [[ $# -ge 2 && -n $2 ]] || erreur "l'option $1 attend une valeur (voir --help)"; }
afficher_commande() { printf '  '; printf '%q ' "$@"; printf '\n'; }

while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--campagne) valeur "$@"; CAMPAGNE=$2; shift 2 ;;
        -f|--fichier) valeur "$@"; FICHIER=$2; shift 2 ;;
        -i|--ids) valeur "$@"; IDS=$2; shift 2 ;;
        -j|--max-simultanees) valeur "$@"; MAX_SIMULTANEES=$2; shift 2 ;;
        --cpus) valeur "$@"; CPUS=$2; shift 2 ;;
        --mem) valeur "$@"; MEM=$2; shift 2 ;;
        --temps) valeur "$@"; TEMPS=$2; shift 2 ;;
        --partition) valeur "$@"; PARTITION=$2; shift 2 ;;
        --benchmark-scenario) valeur "$@"; SCENARIO_BENCHMARK=$2; shift 2 ;;
        --benchmark-bras) valeur "$@"; BRAS_BENCHMARK=$2; shift 2 ;;
        --sans-benchmark) BENCHMARK=non; shift ;;
        --benchmark-seul) BENCHMARK=seul; shift ;;
        -n|--dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; SBATCH_EXTRA=("$@"); break ;;
        *) erreur "option inconnue : $1 (voir --help)" ;;
    esac
done

[[ $CAMPAGNE =~ $RE_NOM ]] || erreur "nom de campagne invalide : « $CAMPAGNE » (lettres, chiffres, . _ -)"
[[ $MAX_SIMULTANEES =~ $RE_ENTIER ]] || erreur "--max-simultanees attend un entier positif : « $MAX_SIMULTANEES »"
[[ $CPUS =~ $RE_ENTIER ]] || erreur "--cpus attend un entier positif : « $CPUS »"
[[ $MEM =~ $RE_MEM ]] || erreur "--mem attend une taille sbatch (ex. 16G) : « $MEM »"
[[ $TEMPS =~ $RE_TEMPS ]] || erreur "--temps attend une durée sbatch (ex. 08:00:00 ou 1-00:00:00) : « $TEMPS »"
[[ $SCENARIO_BENCHMARK =~ $RE_SCENARIO ]] || erreur "--benchmark-scenario invalide : « $SCENARIO_BENCHMARK »"
[[ -n $BRAS_BENCHMARK ]] || erreur "--benchmark-bras ne peut pas être vide"
[[ -f $FICHIER ]] || erreur "fichier d'expériences introuvable : $FICHIER"
[[ -f $PIE_REPO/benchmark.py && -d $PIE_REPO/modeles ]] || erreur "dépôt PIE introuvable : $PIE_REPO (variable PIE_REPO)"
[[ -f $ICI/run_model.sh ]] || erreur "$ICI/run_model.sh introuvable"
CAMP="$PIE_RUNS/$CAMPAGNE"

# --------------------------------------------------------------------------------------
# Lecture et contrôle de la table des expériences
# --------------------------------------------------------------------------------------

E_ID=(); E_SCRIPT=(); E_GRAINES=(); E_SCENARIO=(); E_ARGS=()
declare -A NUMERO_DE=()

# Vérifie les arguments d'une ligne contre l'interface réelle du script (ses add_argument),
# et que la colonne scenario correspond aux fichiers que le script écrira.
verifier_arguments() {
    local ou=$1 script=$2 scenario=$3 texte=$4
    local fichier="$PIE_REPO/modeles/$script.py"
    local -a mots=()
    local i mot option suivant source=FD001 cible="" fewshot=0 params="" attendu
    read -r -a mots <<< "$texte"
    for ((i = 0; i < ${#mots[@]}; i++)); do
        mot=${mots[i]}
        if [[ $mot != -* ]]; then continue; fi
        option=${mot%%=*}
        case $option in
            --sortie|--graines|--graines-modele|--threads)
                erreur "$ou : $option est fixé par run_model.sh ; le retirer de la colonne arguments" ;;
            -h|--help)
                erreur "$ou : $option n'a pas de sens dans une tâche Slurm" ;;
        esac
        grep -qF -- "\"$option\"" "$fichier" || erreur "$ou : modeles/$script.py n'a pas d'option $option"
        if [[ $mot == *=* ]]; then suivant=${mot#*=}; else suivant=${mots[i + 1]:-}; fi
        case $option in
            --source) source=$suivant ;;
            --cible) cible=$suivant ;;
            --graine-fewshot) fewshot=$suivant ;;
            --params) params=$suivant ;;
        esac
    done
    if [[ -z $cible ]]; then
        [[ $scenario == "$source" ]] || erreur "$ou : sans --cible, le script écrit ${source}_resultats.csv ; scenario attendu « $source », trouvé « $scenario »"
    else
        attendu="^${source}-${cible}_n[0-9]+_s${fewshot}\$"
        [[ $scenario =~ $attendu ]] || erreur "$ou : avec --source $source --cible $cible --graine-fewshot $fewshot, scenario attendu ${source}-${cible}_n<moteurs>_s${fewshot}, trouvé « $scenario »"
    fi
    if [[ -n $params ]]; then
        if [[ $params != /* ]]; then params="$PIE_REPO/$params"; fi
        [[ -f $params ]] || erreur "$ou : fichier --params introuvable : $params"
    fi
}

numero=0
while IFS= read -r ligne || [[ -n $ligne ]]; do
    numero=$((numero + 1))
    ligne=${ligne%$'\r'}
    if [[ $ligne =~ ^[[:space:]]*(#|$) ]]; then continue; fi
    ou="$FICHIER:$numero"
    id="" script="" graines="" scenario="" arguments=""
    IFS=$'\t' read -r id script graines scenario arguments <<< "$ligne"
    if [[ $id == id ]]; then continue; fi
    [[ -n $arguments ]] || erreur "$ou : 5 colonnes attendues, séparées par des tabulations (id, script, graines, scenario, arguments ; « - » si aucun argument)"
    [[ $id =~ $RE_NOM ]] || erreur "$ou : id invalide « $id » (lettres, chiffres, . _ -)"
    [[ $id != benchmark ]] || erreur "$ou : l'id « benchmark » est réservé"
    [[ -z ${NUMERO_DE[$id]+x} ]] || erreur "$ou : id « $id » déjà utilisé ligne ${NUMERO_DE[$id]}"
    [[ $script =~ $RE_NOM && -f $PIE_REPO/modeles/$script.py ]] || erreur "$ou : modeles/$script.py introuvable"
    read -r -a liste <<< "$graines"
    [[ ${#liste[@]} -gt 0 ]] || erreur "$ou : aucune graine"
    for g in "${liste[@]}"; do
        [[ $g =~ $RE_GRAINE ]] || erreur "$ou : graine invalide « $g »"
    done
    [[ $scenario =~ $RE_SCENARIO ]] || erreur "$ou : scenario invalide « $scenario » (FD001, ou FD001-FD002_n5_s0 avec --cible)"
    if [[ $arguments == - ]]; then arguments=""; fi
    verifier_arguments "$ou" "$script" "$scenario" "$arguments"
    NUMERO_DE[$id]=$numero
    E_ID+=("$id"); E_SCRIPT+=("$script"); E_GRAINES+=("${liste[*]}")
    E_SCENARIO+=("$scenario"); E_ARGS+=("$arguments")
done < "$FICHIER"
[[ ${#E_ID[@]} -gt 0 ]] || erreur "aucune expérience dans $FICHIER"

declare -A SELECTION=()
if [[ -n $IDS ]]; then
    IFS=',' read -r -a demandes <<< "$IDS"
    for id in "${demandes[@]}"; do
        [[ -n ${NUMERO_DE[$id]+x} ]] || erreur "--ids : expérience inconnue « $id » (absente de $FICHIER)"
        SELECTION[$id]=1
    done
else
    for id in "${E_ID[@]}"; do SELECTION[$id]=1; done
fi

# Expériences comparées par le benchmark : toutes celles du scénario, sélectionnées ou non.
REQUIS=()
declare -A SCRIPT_REQUIS=()
for ((k = 0; k < ${#E_ID[@]}; k++)); do
    if [[ ${E_SCENARIO[k]} != "$SCENARIO_BENCHMARK" ]]; then continue; fi
    if [[ $BENCHMARK != non && -n ${SCRIPT_REQUIS[${E_SCRIPT[k]}]+x} ]]; then
        erreur "${E_ID[k]} et ${SCRIPT_REQUIS[${E_SCRIPT[k]}]} lancent tous deux modeles/${E_SCRIPT[k]}.py sur $SCENARIO_BENCHMARK : benchmark.py les confondrait (même nom de modèle). Les mettre dans des campagnes différentes, ou --sans-benchmark."
    fi
    SCRIPT_REQUIS[${E_SCRIPT[k]}]=${E_ID[k]}
    REQUIS+=("${E_ID[k]}")
done

# --------------------------------------------------------------------------------------
# Environnement
# --------------------------------------------------------------------------------------

signaler() { if (( DRY_RUN )); then attention "$1"; else erreur "$1"; fi; }

PY="$PIE_ENV/bin/python"
if [[ ! -x $PY ]]; then
    signaler "Python introuvable : $PY (variable PIE_ENV)"
elif ! "$PY" -c 'import numpy, pandas, torch, xgboost, matplotlib' >/dev/null 2>&1; then
    signaler "$PY ne peut pas importer numpy, pandas, torch, xgboost et matplotlib (pip install -r requirements.txt)"
fi
if (( ! DRY_RUN )); then
    command -v sbatch >/dev/null 2>&1 || erreur "sbatch introuvable : lancer submit.sh depuis un nœud de connexion du cluster"
fi
COMMIT=$(git -C "$PIE_REPO" rev-parse --short HEAD 2>/dev/null || echo inconnu)
if [[ -n $(git -C "$PIE_REPO" status --porcelain --untracked-files=no 2>/dev/null || true) ]]; then
    attention "$PIE_REPO contient des modifications non commitées : les tâches exécuteront ce code-là."
fi

# Tâches de l'utilisateur encore connues de Slurm, une ligne par tâche de job array (-r).
declare -A ETAT_SLURM=()
SQUEUE_OK=0
if ! command -v squeue >/dev/null 2>&1; then
    signaler "squeue introuvable : impossible de repérer les tâches déjà dans la file"
elif ! reponse=$(squeue -h -r -u "${USER:-$(id -un)}" -o '%i %T' 2>&1); then
    signaler "squeue a échoué : $reponse"
else
    while read -r ref etat; do
        if [[ -n $ref ]]; then ETAT_SLURM[$ref]=$etat; fi
    done <<< "$reponse"
    SQUEUE_OK=1
fi

# --------------------------------------------------------------------------------------
# État de chaque expérience et plan de soumission
# --------------------------------------------------------------------------------------

# Définit ETAT (terminee, en_cours, echec, interrompue, inconnu, nouvelle), DETAIL et REF.
# results/<id>/ n'apparaît qu'une fois l'expérience réussie (publication atomique pa
# run_model.sh) : son existence suffit à dire qu'elle est terminée.
etat_de() {
    local id=$1 reste
    ETAT=nouvelle; DETAIL=""; REF=""
    if [[ -d $CAMP/results/$id ]]; then ETAT=terminee; return 0; fi
    if [[ -f $CAMP/etat/$id.soumis ]]; then
        IFS=$'\t' read -r REF reste < "$CAMP/etat/$id.soumis" || true
        if (( ! SQUEUE_OK )); then ETAT=inconnu; DETAIL=$REF; return 0; fi
        if [[ -n $REF && -n ${ETAT_SLURM[$REF]+x} ]]; then
            ETAT=en_cours; DETAIL="${ETAT_SLURM[$REF]} $REF"; return 0
        fi
        ETAT=interrompue; DETAIL=$REF
    fi
    if [[ -f $CAMP/etat/$id.echec ]]; then
        ETAT=echec
        DETAIL=$(awk -F'\t' '$1 == "code" {c = $2} $1 == "tache" {t = $2} END {printf "code %s, tâche %s", c, t}' \
            "$CAMP/etat/$id.echec")
    fi
}

libelle() {
    case $ETAT in
        nouvelle) echo "nouvelle" ;;
        terminee) echo "terminée" ;;
        en_cours) echo "dans la file ($DETAIL)" ;;
        echec) echo "échec ($DETAIL)" ;;
        interrompue) echo "interrompue (tâche $DETAIL sortie de la file sans résultat)" ;;
        inconnu) echo "soumise ($DETAIL), état Slurm inconnu" ;;
    esac
}

echo "Campagne $CAMPAGNE : $CAMP"
echo "Dépôt $PIE_REPO @ $COMMIT | Python $PY"
echo "Par tâche : $CPUS CPU, $MEM, $TEMPS au plus ; $MAX_SIMULTANEES tâche(s) simultanée(s) au plus"
if (( DRY_RUN )); then echo "Simulation (--dry-run) : rien n'est soumis ni écrit."; fi
printf '\n  %-16s %-12s %-8s %-20s %s\n' id script graines scenario "état -> action"

A_SOUMETTRE=()
declare -A ETATS=() REFS=() TACHE_DE=()
for ((k = 0; k < ${#E_ID[@]}; k++)); do
    id=${E_ID[k]}
    etat_de "$id"
    ETATS[$id]=$ETAT; REFS[$id]=$REF
    if [[ -z ${SELECTION[$id]+x} ]]; then
        action="non sélectionnée"
    elif [[ $ETAT == terminee || $ETAT == en_cours ]]; then
        action="sautée"
    elif [[ $BENCHMARK == seul ]]; then
        action="non soumise (--benchmark-seul)"
    else
        A_SOUMETTRE+=("$k")
        TACHE_DE[$id]=${#A_SOUMETTRE[@]}
        action="soumise, tâche ${#A_SOUMETTRE[@]} du job array"
    fi
    printf '  %-16s %-12s %-8s %-20s %s -> %s\n' "$id" "${E_SCRIPT[k]}" "${E_GRAINES[k]}" "${E_SCENARIO[k]}" \
        "$(libelle)" "$action"
done
echo

# Le benchmark attend la réussite des expériences requises encore dans la file ou soumises
# maintenant ("@n" = tâche n du job array, dont le numéro n'est connu qu'après sbatch).
SOUMETTRE_BENCHMARK=0
DEPENDANCES=()
if [[ $BENCHMARK != non ]]; then
    if [[ ${#REQUIS[@]} -eq 0 ]]; then
        message="aucune expérience du scénario $SCENARIO_BENCHMARK dans $FICHIER : pas de benchmark"
        if [[ $BENCHMARK == seul ]]; then erreur "$message"; fi
        attention "$message"
    else
        manquants=()
        for id in "${REQUIS[@]}"; do
            case ${ETATS[$id]} in
                terminee) ;;
                en_cours) DEPENDANCES+=("${REFS[$id]}") ;;
                *) if [[ -n ${TACHE_DE[$id]+x} ]]; then DEPENDANCES+=("@${TACHE_DE[$id]}"); else manquants+=("$id"); fi ;;
            esac
        done
        if [[ ${#manquants[@]} -gt 0 ]]; then
            message="benchmark $SCENARIO_BENCHMARK non soumis : ${manquants[*]} ni terminée(s), ni dans la file, ni soumise(s) maintenant"
            if [[ $BENCHMARK == seul ]]; then erreur "$message"; fi
            attention "$message"
        elif [[ $BENCHMARK == oui && ${#A_SOUMETTRE[@]} -eq 0 ]]; then
            echo "Benchmark non soumis : aucune nouvelle tâche (pour le relancer : --benchmark-seul)."
        else
            SOUMETTRE_BENCHMARK=1
        fi
    fi
fi

if [[ ${#A_SOUMETTRE[@]} -eq 0 && $SOUMETTRE_BENCHMARK -eq 0 ]]; then
    echo "Rien à soumettre."
    exit 0
fi

commande_array() {
    CMD=(sbatch --parsable --job-name="pie_$CAMPAGNE" --array="1-${#A_SOUMETTRE[@]}%$MAX_SIMULTANEES"
         --ntasks=1 --cpus-per-task="$CPUS" --mem="$MEM" --time="$TEMPS"
         --output="$CAMP/logs/%x_%A_%a.out" --error="$CAMP/logs/%x_%A_%a.err" --export=ALL)
    if [[ -n $PARTITION ]]; then CMD+=(--partition="$PARTITION"); fi
    CMD+=(${SBATCH_EXTRA[@]+"${SBATCH_EXTRA[@]}"} "$ICI/run_model.sh" experience "$CAMP" "$1")
}

commande_benchmark() {
    CMD=(sbatch --parsable --job-name="pie_${CAMPAGNE}_benchmark" --ntasks=1
         --cpus-per-task="$BENCHMARK_CPUS" --mem="$BENCHMARK_MEM" --time="$BENCHMARK_TEMPS"
         --output="$CAMP/logs/%x_%j.out" --error="$CAMP/logs/%x_%j.err" --export=ALL)
    if [[ -n $1 ]]; then CMD+=(--dependency="afterok:$1" --kill-on-invalid-dep=yes); fi
    if [[ -n $PARTITION ]]; then CMD+=(--partition="$PARTITION"); fi
    CMD+=(${SBATCH_EXTRA[@]+"${SBATCH_EXTRA[@]}"} "$ICI/run_model.sh" benchmark "$CAMP"
          "$SCENARIO_BENCHMARK" "$BRAS_BENCHMARK" "${REQUIS[@]}")
}

# Dépendances du benchmark, "@n" remplacé par <job array>_n.
dependances() {
    local d liste=()
    for d in ${DEPENDANCES[@]+"${DEPENDANCES[@]}"}; do
        if [[ $d == @* ]]; then liste+=("${1}_${d#@}"); else liste+=("$d"); fi
    done
    if [[ ${#liste[@]} -gt 0 ]]; then (IFS=:; echo "${liste[*]}"); fi
}

ecrire_manifeste() {
    local k
    for k in "${A_SOUMETTRE[@]}"; do
        printf '%s\t%s\t%s\t%s\t%s\n' "${E_ID[k]}" "${E_SCRIPT[k]}" "${E_GRAINES[k]}" "${E_SCENARIO[k]}" "${E_ARGS[k]:--}"
    done
}

if (( DRY_RUN )); then
    if [[ ${#A_SOUMETTRE[@]} -gt 0 ]]; then
        echo "Manifeste du job array (ligne n = tâche n) :"
        ecrire_manifeste | sed 's/^/  /'
        echo "Commande du job array :"
        commande_array "$CAMP/soumissions/<horodatage>.tsv"
        afficher_commande "${CMD[@]}"
    fi
    if (( SOUMETTRE_BENCHMARK )); then
        echo "Commande du benchmark (JOB_ARRAY = numéro attribué par sbatch au job array) :"
        commande_benchmark "$(dependances JOB_ARRAY)"
        afficher_commande "${CMD[@]}"
    fi
    exit 0
fi

mkdir -p "$CAMP"/{results,travail,etat,logs,soumissions,benchmark}
ARRAY_ID=""
if [[ ${#A_SOUMETTRE[@]} -gt 0 ]]; then
    MANIFESTE="$CAMP/soumissions/$(date +%Y%m%d_%H%M%S)_$$.tsv"
    ecrire_manifeste > "$MANIFESTE"
    commande_array "$MANIFESTE"
    reponse=$("${CMD[@]}") || erreur "sbatch a refusé le job array (message ci-dessus) : rien n'a été soumis"
    ARRAY_ID=${reponse%%;*}
    [[ $ARRAY_ID =~ ^[0-9]+$ ]] || erreur "réponse inattendue de sbatch : $reponse"
    tache=0
    for k in "${A_SOUMETTRE[@]}"; do
        tache=$((tache + 1))
        printf '%s_%s\t%s\t%s\n' "$ARRAY_ID" "$tache" "$(date '+%F %T')" "$MANIFESTE" > "$CAMP/etat/${E_ID[k]}.soumis"
    done
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$ARRAY_ID" "$COMMIT" "$MANIFESTE" \
        "$(ecrire_manifeste | cut -f1 | paste -sd' ' -)" >> "$CAMP/soumissions/historique.tsv"
    echo "Job array $ARRAY_ID : ${#A_SOUMETTRE[@]} tâche(s), $MAX_SIMULTANEES au plus en même temps (manifeste $MANIFESTE)"
fi

BENCHMARK_ID=""
if (( SOUMETTRE_BENCHMARK )); then
    deps=$(dependances "$ARRAY_ID")
    commande_benchmark "$deps"
    reponse=$("${CMD[@]}") || erreur "sbatch a refusé le benchmark (message ci-dessus)${ARRAY_ID:+ ; le job array $ARRAY_ID reste soumis}"
    BENCHMARK_ID=${reponse%%;*}
    printf '%s\t%s\t%s\tbenchmark %s %s\n' "$(date '+%F %T')" "$BENCHMARK_ID" "$COMMIT" "$SCENARIO_BENCHMARK" \
        "$BRAS_BENCHMARK" >> "$CAMP/soumissions/historique.tsv"
    echo "Benchmark $BENCHMARK_ID : ${REQUIS[*]}${deps:+, après la réussite de ${deps//:/ }}"
fi

JOBS=$ARRAY_ID
if [[ -n $BENCHMARK_ID ]]; then JOBS="${JOBS:+$JOBS,}$BENCHMARK_ID"; fi
cat <<EOF

Suivi :
  squeue -r -j $JOBS
  sacct -j $JOBS --format=JobID%-18,JobName%-26,State,ExitCode,Elapsed,AllocCPUS,MaxRSS
  slurm/submit.sh -c $CAMPAGNE --dry-run      # état des expériences
Logs : $CAMP/logs/  (<id>.out et <id>.err pointent vers la dernière tentative)
Résultats : $CAMP/results/<id>/   Benchmark : $CAMP/benchmark/dernier/
EOF
