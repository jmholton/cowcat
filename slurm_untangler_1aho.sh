#!/bin/bash
#SBATCH --job-name=untangler_1aho
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=100
#SBATCH --output=untangler_1aho_%j.out
#SBATCH --error=untangler_1aho_%j.err
#SBATCH --export=ALL
#
# Run Untangler on 1AHO as one big CPU job.
#   ./cowcat_site.sh sbatch cpu [--partition P] slurm_untangler_1aho.sh [args]
#   bash slurm_untangler_1aho.sh [args]       # no Slurm: runs here

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

PYTHON=$(sh ./cowcat_site.sh python)
"$PYTHON" run_untangler_1aho.py "$@"
