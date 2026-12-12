#!/bin/bash
#SBATCH --job-name=untangler_1aho
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=100
#SBATCH --output=untangler_1aho_%j.out
#SBATCH --error=untangler_1aho_%j.err
#SBATCH --export=ALL
#
# Run Untangler on 1AHO as one big CPU job.
#   ./slurm_untangler_1aho.sh [args]   # submits itself (100 CPUs, partition
#       COWCAT_PARTITION_UNTANGLER, else COWCAT_PARTITION_CPU); no Slurm: runs here

# Run directly (./SCRIPT or bash SCRIPT): submit to Slurm with the site settings if Slurm is
# here, otherwise run locally.  Inside a Slurm job (or COWCAT_NO_SUBMIT=1) just run.
if [ -z "${SLURM_JOB_ID:-}" ] && [ -z "${COWCAT_NO_SUBMIT:-}" ]; then
    cd "$(dirname "$0")"
    _p=$(sh ./cowcat_site.sh get COWCAT_PARTITION_UNTANGLER)
    COWCAT_NO_SUBMIT=1 exec sh ./cowcat_site.sh sbatch cpu --cpus 100 ${_p:+--partition "$_p"} "$(basename "$0")" "$@"
fi

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

PYTHON=$(sh ./cowcat_site.sh python)
"$PYTHON" run_untangler_1aho.py "$@"
