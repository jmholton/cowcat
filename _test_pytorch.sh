#!/bin/bash
#SBATCH --job-name=test_pytorch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=slurm-pytorch-test.out
#
# Check that PyTorch loads and sees a GPU.
#   ./_test_pytorch.sh    # on a Slurm GPU node with the site settings, or here if no Slurm

# Run directly (./SCRIPT or bash SCRIPT): submit to Slurm with the site settings if Slurm is
# here, otherwise run locally.  Inside a Slurm job (or COWCAT_NO_SUBMIT=1) just run.
if [ -z "${SLURM_JOB_ID:-}" ] && [ -z "${COWCAT_NO_SUBMIT:-}" ]; then
    cd "$(dirname "$0")"
    COWCAT_NO_SUBMIT=1 exec sh ./cowcat_site.sh sbatch gpu --gpus 1 "$(basename "$0")" "$@"
fi

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./cluster.sh
setup_pytorch
PYTHON=$(sh ./cowcat_site.sh python)
"$PYTHON" -c "import torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, torch.cuda.get_device_name(0) if ok else '(no GPU)')"
