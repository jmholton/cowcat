# cluster.sh -- site settings for cowcat's shell wrappers and batch scripts.
#
#   . ./cluster.sh                 # load settings
#   . ./cluster.sh setup_pytorch   # ...and load PyTorch modules, if configured
#   . ./cluster.sh setup_ccp4      # ...and source the CCP4 setup, if configured
#
# Each setting comes from, in order: an environment variable, settings.local
# (next to this file, or the file named by $COWCAT_SETTINGS), detection, and a
# built-in default.  With no settings at all nothing is required: jobs run
# locally on all cores and programs come from PATH.  The knobs are listed in
# settings.template.  The Python scripts read the same settings (cowcat_site.py).

if [ -z "${COWCAT_DIR:-}" ]; then
    if [ -n "${BASH_VERSION:-}" ]; then
        eval 'COWCAT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)'
    else
        COWCAT_DIR=$(pwd)
    fi
fi

_cowcat_settings=${COWCAT_SETTINGS:-$COWCAT_DIR/settings.local}
if [ -r "$_cowcat_settings" ]; then
    . "$_cowcat_settings"
fi

: "${COWCAT_CLUSTER:=auto}"
: "${COWCAT_NCPU:=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)}"

# True (0) if jobs should go to Slurm.
cowcat_use_slurm() {
    case "$COWCAT_CLUSTER" in
        local|none|no|0) return 1 ;;
    esac
    if command -v sbatch >/dev/null 2>&1; then
        return 0
    fi
    if [ "$COWCAT_CLUSTER" = slurm ]; then
        echo "cowcat: COWCAT_CLUSTER=slurm but sbatch is not on PATH; running locally" >&2
    fi
    return 1
}

# Load PyTorch through environment modules if COWCAT_PYTORCH_MODULES is set;
# otherwise do nothing (the active Python is used, see cowcat_site.sh python).
setup_pytorch() {
    [ -n "${COWCAT_PYTORCH_MODULES:-}" ] || return 0
    if [ -r /etc/profile.d/modules.sh ]; then
        . /etc/profile.d/modules.sh
    fi
    if [ -n "${COWCAT_MODULEPATH:-}" ]; then
        export MODULEPATH="${MODULEPATH:+$MODULEPATH:}$COWCAT_MODULEPATH"
    fi
    for _m in $COWCAT_PYTORCH_MODULES; do
        module load --force "$_m"
    done
}

# Source CCP4's setup script if COWCAT_CCP4_SETUP is set; otherwise CCP4 must
# already be on PATH.
setup_ccp4() {
    if [ -n "${COWCAT_CCP4_SETUP:-}" ]; then
        if [ -r "$COWCAT_CCP4_SETUP" ]; then
            . "$COWCAT_CCP4_SETUP"
        else
            echo "cowcat: COWCAT_CCP4_SETUP=$COWCAT_CCP4_SETUP not readable" >&2
        fi
    elif ! command -v refmac5 >/dev/null 2>&1; then
        echo "cowcat: refmac5 not on PATH; source CCP4's ccp4.setup-sh or set COWCAT_CCP4_SETUP" >&2
    fi
}

case "${1:-}" in
    setup_pytorch|setup_ccp4) "$1" ;;
esac
