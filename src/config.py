"""
Project configuration.

This file stores global constants used across the project.
Keeping these values in one place makes the code cleaner and easier to modify.
"""

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_NAME = "openai/gsm8k"

# Start small so evaluation runs quickly.
N_EVAL = 100

# Where evaluation results will be saved.
BASELINE_OUTPUT_PATH = "outputs/qwen_1.5b_gsm8k_baseline_100.csv"