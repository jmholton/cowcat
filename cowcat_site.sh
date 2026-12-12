#!/bin/sh
# cowcat_site.sh -- run a cowcat job here or on Slurm, and find PyTorch.
#
#   cowcat_site.sh python             print a Python that can import torch
#   cowcat_site.sh torchrun           print the torchrun command for that Python
#   cowcat_site.sh get VAR            print a setting (env > settings.local > default)
#   cowcat_site.sh info               print what was chosen
#   cowcat_site.sh run CLASS [opts] -- command [args]
#        Slurm present: sbatch --wrap the command (srun with --wait).
#        No Slurm: run the command here, in the foreground.
#   cowcat_site.sh sbatch CLASS [opts] script [args]
#        Slurm present: sbatch the script.  No Slurm: bash script [args].
#
# CLASS is cpu, gpu or refmac and picks the partition/QOS settings.
# opts: --wait --cpus N --gpus N --name NAME --output FILE --time T --partition P
#
# Settings (all optional, see settings.template): COWCAT_CLUSTER, COWCAT_NCPU,
# COWCAT_PARTITION_CPU, COWCAT_PARTITION_GPU, COWCAT_PARTITION_REFMAC,
# COWCAT_ACCOUNT, COWCAT_QOS_CPU, COWCAT_QOS_GPU, COWCAT_EXCLUDE, COWCAT_GPU_TYPE,
# COWCAT_CPUS_GPU, COWCAT_SBATCH_EXTRA, COWCAT_PYTHON.

COWCAT_DIR=$(cd "$(dirname "$0")" && pwd)
. "$COWCAT_DIR/cluster.sh"

cowcat_find_python() {
    if [ -n "${COWCAT_PYTHON:-}" ]; then
        echo "$COWCAT_PYTHON"
        return
    fi
    for _p in python3 python; do
        _q=$(command -v "$_p" 2>/dev/null) || continue
        if "$_q" -c 'import torch' >/dev/null 2>&1; then
            echo "cowcat: using PyTorch from $_q" >&2
            echo "$_q"
            return
        fi
    done
    for _q in /programs/pytorch/envs/pt/bin/python; do
        if [ -x "$_q" ]; then
            echo "cowcat: no torch in the active Python; using $_q" >&2
            echo "$_q"
            return
        fi
    done
    _q=$(command -v python3 2>/dev/null || echo python3)
    echo "cowcat: PyTorch not found (active Python, /programs/pytorch); using $_q anyway - set COWCAT_PYTHON" >&2
    echo "$_q"
}

cowcat_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

# Run or submit.  $1 = run|sbatch, $2 = class, then options, then the command.
cowcat_dispatch() {
    _mode=$1; _class=$2; shift 2
    _wait=0; _cpus=""; _gpus=""; _name=""; _output=""; _time=""; _part=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --wait)      _wait=1 ;;
            --cpus)      _cpus=$2; shift ;;
            --gpus)      _gpus=$2; shift ;;
            --name)      _name=$2; shift ;;
            --output)    _output=$2; shift ;;
            --time)      _time=$2; shift ;;
            --partition) _part=$2; shift ;;
            --)          shift; break ;;
            *)           break ;;
        esac
        shift
    done
    if [ $# -eq 0 ]; then
        echo "cowcat_site.sh $_mode: no command given" >&2
        exit 2
    fi

    if ! cowcat_use_slurm; then
        echo "cowcat: no Slurm found, running ${_name:-$1} locally on $COWCAT_NCPU cores" >&2
        if [ "$_mode" = sbatch ]; then
            exec bash "$@"
        fi
        exec "$@"
    fi

    case "$_class" in
        gpu)    : "${_part:=${COWCAT_PARTITION_GPU:-}}"; _qos=${COWCAT_QOS_GPU:-} ;;
        refmac) : "${_part:=${COWCAT_PARTITION_REFMAC:-${COWCAT_PARTITION_CPU:-}}}"; _qos=${COWCAT_QOS_CPU:-} ;;
        *)      : "${_part:=${COWCAT_PARTITION_CPU:-}}"; _qos=${COWCAT_QOS_CPU:-} ;;
    esac
    if [ "$_class" = gpu ] && [ -n "${COWCAT_CPUS_GPU:-}" ]; then
        if [ -z "$_cpus" ] || [ "$_cpus" -lt "$COWCAT_CPUS_GPU" ]; then
            _cpus=$COWCAT_CPUS_GPU
        fi
    fi
    _flags=""
    [ -n "$_part" ]                && _flags="$_flags --partition=$_part"
    [ -n "${COWCAT_ACCOUNT:-}" ]   && _flags="$_flags --account=$COWCAT_ACCOUNT"
    [ -n "$_qos" ]                 && _flags="$_flags --qos=$_qos"
    [ "$_class" != gpu ] && [ -n "${COWCAT_EXCLUDE:-}" ] && _flags="$_flags --exclude=$COWCAT_EXCLUDE"
    [ -n "$_gpus" ]                && _flags="$_flags --gres=gpu:${COWCAT_GPU_TYPE:+$COWCAT_GPU_TYPE:}$_gpus"
    [ -n "$_cpus" ]                && _flags="$_flags --cpus-per-task=$_cpus"
    [ -n "$_time" ]                && _flags="$_flags --time=$_time"
    [ -n "$_name" ]                && _flags="$_flags --job-name=$_name"
    [ -n "$_output" ]              && _flags="$_flags --output=$_output"
    _flags="$_flags ${COWCAT_SBATCH_EXTRA:-}"

    echo "cowcat: Slurm found, submitting ${_name:-$1} with:$_flags" >&2
    if [ "$_mode" = sbatch ]; then
        exec sbatch $_flags "$@"
    fi
    if [ "$_wait" = 1 ]; then
        exec srun --ntasks=1 $_flags "$@"
    fi
    _wrap=""
    for _a in "$@"; do
        _wrap="$_wrap $(cowcat_quote "$_a")"
    done
    exec sbatch --ntasks=1 $_flags --wrap="${_wrap# }"
}

_cmd=${1:-info}
[ $# -gt 0 ] && shift
case "$_cmd" in
    python)   cowcat_find_python ;;
    torchrun)
        _py=$(cowcat_find_python)
        _tr=$(dirname "$_py")/torchrun
        if [ -x "$_tr" ]; then echo "$_tr"; else echo "$_py -m torch.distributed.run"; fi ;;
    get)
        case "${1:-}" in ''|[0-9]*|*[!A-Za-z0-9_]*) echo "usage: $0 get VAR" >&2; exit 2 ;; esac
        eval "printf '%s\n' \"\${$1:-}\"" ;;
    run|sbatch)
        [ $# -ge 1 ] || { echo "usage: $0 $_cmd cpu|gpu|refmac [opts] [--] command..." >&2; exit 2; }
        cowcat_dispatch "$_cmd" "$@" ;;
    info)
        if cowcat_use_slurm; then
            echo "Slurm found (sbatch: $(command -v sbatch))"
            echo "  CPU partition:    ${COWCAT_PARTITION_CPU:-(Slurm default)}"
            echo "  GPU partition:    ${COWCAT_PARTITION_GPU:-(Slurm default)}"
            echo "  refmac partition: ${COWCAT_PARTITION_REFMAC:-${COWCAT_PARTITION_CPU:-(Slurm default)}}"
            echo "  account:          ${COWCAT_ACCOUNT:-(none)}"
            echo "  exclude:          ${COWCAT_EXCLUDE:-(none)}"
        else
            echo "no Slurm found, running locally on $COWCAT_NCPU cores"
        fi
        echo "settings file: $_cowcat_settings $([ -r "$_cowcat_settings" ] && echo '(read)' || echo '(none)')"
        echo "python: $(cowcat_find_python 2>/dev/null)" ;;
    *)  sed -n '2,21p' "$0"; exit 2 ;;
esac
