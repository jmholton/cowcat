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
#   ./cowcat_site.sh sbatch gpu --gpus 2 train.sh --data DIR --outdir checkpoints_x
#       submits with the partition/account/QOS/GPU type from settings.local
#       (see settings.template); without Slurm it just runs here.
#   sbatch train.sh ...  or  bash train.sh ...  also work.

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./cluster.sh
setup_pytorch
PYTHON=$(sh ./cowcat_site.sh python)
"$PYTHON" train.py "$@"
