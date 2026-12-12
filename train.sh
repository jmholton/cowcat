#!/bin/bash
#SBATCH --job-name=cowcat_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=slurm-train-%j.out
#
# Train on one node, all its visible GPUs, without torchrun.
#
#   ./train.sh --data DIR --outdir checkpoints_x
#       submits itself (2 GPUs) with the partition/account/QOS/GPU type from
#       settings.local (see settings.template); without Slurm it just runs here.
#   A bare "sbatch train.sh" also works but gets only the #SBATCH lines below,
#   i.e. the cluster's default partition and no account.

# Run directly (./SCRIPT or bash SCRIPT): submit to Slurm with the site settings if Slurm is
# here, otherwise run locally.  Inside a Slurm job (or COWCAT_NO_SUBMIT=1) just run.
if [ -z "${SLURM_JOB_ID:-}" ] && [ -z "${COWCAT_NO_SUBMIT:-}" ]; then
    cd "$(dirname "$0")"
    COWCAT_NO_SUBMIT=1 exec sh ./cowcat_site.sh sbatch gpu --gpus 2 "$(basename "$0")" "$@"
fi

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./cluster.sh
setup_pytorch
PYTHON=$(sh ./cowcat_site.sh python)
"$PYTHON" train.py "$@"
