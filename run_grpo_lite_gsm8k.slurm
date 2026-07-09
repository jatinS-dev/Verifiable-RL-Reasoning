#!/bin/bash
#SBATCH --job-name=gsm8k_grpo_lite_train
#SBATCH --output=logs/gsm8k_grpo_lite_train_%j.out
#SBATCH --error=logs/gsm8k_grpo_lite_train_%j.err


#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

#SBATCH --partition=hpg-turin
#SBATCH --gpus=1

# Uncomment these only if HiPerGator requires your group account/QOS.
# Check with: slurmInfo
##SBATCH --account=CHANGE_ME
##SBATCH --qos=CHANGE_ME

#SBATCH --no-requeue

set -euo pipefail

echo "======================================================"
echo "GSM8K Baseline Evaluation Job"
echo "======================================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Job name: ${SLURM_JOB_NAME}"
echo "User: ${USER}"
echo "Node list: ${SLURM_JOB_NODELIST}"
echo "Running on node: $(hostname)"
echo "Submit directory: ${SLURM_SUBMIT_DIR}"
echo "Start time: $(date)"
echo "======================================================"

cd "${SLURM_SUBMIT_DIR}"

mkdir -p logs
mkdir -p outputs
mkdir -p cache/hf
mkdir -p cache/torch

# Keep Hugging Face and PyTorch caches inside the project folder.
# This prevents your home directory from filling up.
export HF_HOME="${SLURM_SUBMIT_DIR}/cache/hf"
# export TRANSFORMERS_CACHE="${SLURM_SUBMIT_DIR}/cache/hf/transformers"
export HF_DATASETS_CACHE="${SLURM_SUBMIT_DIR}/cache/hf/datasets"
export TORCH_HOME="${SLURM_SUBMIT_DIR}/cache/torch"

# Avoid tokenizer parallelism warnings.
export TOKENIZERS_PARALLELISM=false

echo "======================================================"
echo "Loading modules"
echo "======================================================"

module load conda

echo "======================================================"
echo "Activating environment"
echo "======================================================"

conda activate rlhf-reasoning

export PYTHONNOUSERSITE=1

echo "======================================================"
echo "Python environment"
echo "======================================================"

which python
python --version
which pip
pip --version

echo "======================================================"
echo "GPU system check"
echo "======================================================"

nvidia-smi || true

echo "======================================================"
echo "PyTorch CUDA check"
echo "======================================================"

python - <<'PY'
import torch

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    print("Current CUDA device:", torch.cuda.current_device())
else:
    print("No CUDA GPU detected by PyTorch.")
PY

echo "======================================================"
echo "Key package versions"
echo "======================================================"

python - <<'PY'
import transformers
import datasets
import pandas
import tqdm

print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("pandas:", pandas.__version__)
print("tqdm:", tqdm.__version__)
PY

echo "======================================================"
echo "Project structure check"
echo "======================================================"

ls -lah
echo ""
echo "src/"
ls -lah src

echo "======================================================"
echo "Running GSM8K GRPO Lite training"
echo "======================================================"

python -m src.train_grpo_lite_gsm8k

echo "======================================================"
echo "Output files"
echo "======================================================"

ls -lah outputs

echo "======================================================"
echo "Job completed successfully"
echo "End time: $(date)"
echo "======================================================"
