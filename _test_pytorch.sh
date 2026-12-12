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
#   bash _test_pytorch.sh                                  # here
#   ./cowcat_site.sh sbatch gpu --gpus 1 _test_pytorch.sh  # on a Slurm GPU node

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./cluster.sh
setup_pytorch
PYTHON=$(sh ./cowcat_site.sh python)
"$PYTHON" -c "import torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, torch.cuda.get_device_name(0) if ok else '(no GPU)')"
