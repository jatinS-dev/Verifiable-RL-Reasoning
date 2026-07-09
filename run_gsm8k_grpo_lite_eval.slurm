#!/bin/bash
#SBATCH --job-name=gsm8k_grpo_lite_eval
#SBATCH --output=logs/gsm8k_grpo_lite_eval_%j.out
#SBATCH --error=logs/gsm8k_grpo_lite_eval_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

echo "======================================================"
echo "GSM8K GRPO-lite Evaluation Job"
echo "======================================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Job name: ${SLURM_JOB_NAME}"
echo "User: ${USER}"
echo "Node list: ${SLURM_NODELIST}"
echo "Running on node: $(hostname)"
echo "Submit directory: ${SLURM_SUBMIT_DIR}"
echo "Start time: $(date)"
echo "======================================================"

cd "${SLURM_SUBMIT_DIR}"

mkdir -p logs outputs cache

echo "======================================================"
echo "Loading modules"
echo "======================================================"

module load conda

echo "======================================================"
echo "Activating environment"
echo "======================================================"

conda activate /blue/yonghui.wu/jatin.salve/conda_envs/rlhf-reasoning

export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR=/blue/yonghui.wu/jatin.salve/cache/pip
export HF_HOME=/blue/yonghui.wu/jatin.salve/cache/hf
export HF_DATASETS_CACHE=/blue/yonghui.wu/jatin.salve/cache/hf/datasets
export TORCH_HOME=/blue/yonghui.wu/jatin.salve/cache/torch
export XDG_CACHE_HOME=/blue/yonghui.wu/jatin.salve/cache/xdg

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

nvidia-smi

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
ls -lah src
echo ""
ls -lah outputs

echo "======================================================"
echo "Running GSM8K GRPO-lite evaluation"
echo "======================================================"

python -m src.evaluate_gsm8k_grpo_lite

echo "======================================================"
echo "Output files"
echo "======================================================"

ls -lah outputs

echo "======================================================"
echo "Job completed successfully"
echo "End time: $(date)"
echo "======================================================"
