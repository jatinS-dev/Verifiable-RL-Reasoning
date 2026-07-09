# Verifiable RLHF for Mathematical Reasoning

A personal research project exploring how small open-source language models can be improved on mathematical reasoning using **verifiable rewards** instead of human preference labels.

This project builds an end-to-end RLHF-style pipeline for GSM8K:

- sample multiple reasoning traces from a model
- verify final answers automatically
- build chosen/rejected preference pairs
- train LoRA adapters with DPO
- implement a GRPO-inspired verifier-guided variant
- compare Base vs DPO vs GRPO-lite

---

## Results

Evaluated on the first 100 examples of the GSM8K test set.

| Model | Method | Accuracy |
|---|---:|---:|
| Qwen2.5-1.5B-Instruct | Base | 38.0% |
| Qwen2.5-1.5B-Instruct | DPO | 55.0% |
| Qwen2.5-1.5B-Instruct | GRPO-lite | 57.0% |

### Improvements

| Method | Absolute Gain over Base |
|---|---:|
| DPO | +17.0 percentage points |
| GRPO-lite | +19.0 percentage points |

The GRPO-lite variant achieved the best result, improving the base model from **38% to 57%**.

---

## Project Summary

Most RLHF pipelines rely on human preference labels or a learned reward model. For mathematical reasoning, we can use a cheaper and more objective reward signal: whether the final answer is correct.

This project uses GSM8K as a verifiable reasoning benchmark. For each problem, the model generates multiple candidate solutions. Each solution is parsed for a final answer and checked against the gold answer. Correct generations become preferred responses, and incorrect generations become rejected responses.

The resulting preference pairs are used to train the model with preference optimization.

---

## Core Idea

```text
GSM8K question
     |
     v
sample multiple model responses
     |
     v
extract final answer
     |
     v
compare with gold answer
     |
     v
correct response   -> chosen
wrong response     -> rejected
     |
     v
train with DPO / GRPO-lite
```

---

## Methods Implemented

### 1. Baseline Evaluation

The base model is evaluated directly on GSM8K with greedy decoding.

```text
Model: Qwen/Qwen2.5-1.5B-Instruct
Accuracy: 38.0%
```

---

### 2. Verifier-Labeled Preference Generation

For each GSM8K training question, the model samples multiple responses using stochastic decoding.

Generation settings:

```python
N_TRAIN_PREF = 300
NUM_RESPONSES_PER_QUESTION = 6
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 512
```

Preference data statistics:

```text
Questions processed: 300
Total sampled responses: 1800
Correct responses: 735
Wrong responses: 1065
Questions producing preference pairs: 203
Total preference pairs: 609
```

Output dataset:

```text
data/gsm8k_qwen_1.5b_preference_pairs_300_strict.jsonl
```

---

### 3. Strict Answer Parsing

A major challenge was avoiding noisy preference labels.

The initial parser used a loose fallback rule: if no explicit final answer was found, it extracted the last number in the response. This caused false positives when outputs were truncated.

Example failure:

```text
GOLD: 5
PREDICTED: 5
```

But the model response ended at a step number:

```text
5. Determine how much more money Betty needs to buy the wallet:
```

The parser accidentally extracted the step number `5` as the answer.

To fix this, preference generation uses a strict parser that accepts only explicit final-answer formats:

```text
Final Answer: 72
Answer: 72
The answer is 72
\boxed{72}
#### 72
\text{Final Answer: } 72
Final Answer: Weng earned $10.
```

The parser does **not** fall back to arbitrary last-number extraction for preference labeling.

---

### 4. DPO Training

DPO was trained using LoRA on the strict preference dataset.

Training setup:

```text
Base model: Qwen/Qwen2.5-1.5B-Instruct
Preference pairs: 609
Training method: DPO
Fine-tuning method: LoRA
Epochs: 3
GPU: NVIDIA L4
```

LoRA configuration:

```python
r = 16
lora_alpha = 32
lora_dropout = 0.05
target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
```

Training result:

```text
train_runtime: 792.62 sec
train_loss: 0.4229
```

DPO evaluation:

```text
Accuracy: 55.0%
```

---

### 5. GRPO-lite

This project also implements a GRPO-inspired verifier-guided method.

This is **not full GRPO**. Full GRPO directly optimizes a group-relative RL objective. GRPO-lite captures the core idea by using group-relative verifier rewards to build stronger preference pairs.

For each question:

```text
1. sample a group of responses
2. score each response with exact-answer verification
3. compute group mean reward
4. compute group-relative advantage
5. pair high-advantage responses against low-advantage responses
6. train a LoRA adapter using preference optimization
```

GRPO-lite pair fields include:

```text
chosen_reward
rejected_reward
chosen_advantage
rejected_advantage
group_mean_reward
group_std_reward
```

After cleaning parser-related false negatives, GRPO-lite produced:

```text
GRPO-lite pairs: 648
```

GRPO-lite evaluation:

```text
Accuracy: 57.0%
```

---

## Why Not PPO?

PPO was intentionally not used as the first RL method because it requires a heavier training stack:

- policy model
- reference model
- reward model or verifier reward
- value model
- rollout collection
- advantage estimation
- KL penalty
- PPO clipping

DPO and GRPO-lite were better first choices because they use the same verifier-labeled preference data and are easier to debug on limited compute.

---

## Why Not Qwen-Math for Training?

Qwen2.5-Math-1.5B-Instruct was tested as a reference model, but it was too strong for preference generation.

With strict parsing, Qwen-Math produced mostly correct responses:

```text
Total responses: 1800
Correct responses: 1671
Wrong responses: 129
Total preference pairs: 75
```

DPO needs both correct and incorrect responses for the same prompt. Since Qwen-Math generated too few wrong answers, it produced too few useful chosen/rejected pairs.

The general Qwen2.5-1.5B-Instruct model produced a better mix:

```text
Correct responses: 735
Wrong responses: 1065
Total preference pairs: 609
```

Therefore, the main experiments use Qwen2.5-1.5B-Instruct.

---

## Repository Structure

```text
verifiable-rl-reasoning/
├── README.md
├── requirements.txt
├── run_gsm8k_baseline.slurm
├── run_generate_preferences.slurm
├── run_dpo_gsm8k.slurm
├── run_gsm8k_dpo_eval.slurm
├── run_generate_grpo_lite.slurm
├── run_grpo_lite_gsm8k.slurm
├── run_gsm8k_grpo_lite_eval.slurm
├── data/
│   ├── gsm8k_qwen_1.5b_preference_pairs_300_strict.jsonl
│   └── gsm8k_qwen_1.5b_grpo_lite_pairs_300_v2_clean.jsonl
├── outputs/
│   ├── qwen_1.5b_gsm8k_baseline_100.csv
│   ├── dpo_qwen_1.5b_gsm8k_eval_100.csv
│   ├── grpo_lite_qwen_1.5b_gsm8k_eval_100.csv
│   ├── gsm8k_base_dpo_grpo_lite_comparison_100.csv
│   ├── dpo_qwen_1.5b_gsm8k_lora/
│   └── grpo_lite_qwen_1.5b_gsm8k_lora/
├── logs/
└── src/
    ├── config.py
    ├── prompts.py
    ├── parsing.py
    ├── evaluate_gsm8k.py
    ├── generate_preferences_gsm8k.py
    ├── train_dpo_gsm8k.py
    ├── evaluate_gsm8k_dpo.py
    ├── generate_grpo_lite_gsm8k.py
    ├── train_grpo_lite_gsm8k.py
    └── evaluate_gsm8k_grpo_lite.py
```

---

## Setup

```bash
conda create -n rlhf-reasoning python=3.10 -y
conda activate rlhf-reasoning
pip install -r requirements.txt
```

Recommended package versions used in the experiments:

```text
torch==2.5.1+cu121
transformers==4.46.3
datasets==3.1.0
trl==0.12.2
peft==0.13.2
accelerate==1.1.1
pandas
tqdm
sentencepiece
protobuf
```

On shared clusters, disable user-site package leakage:

```bash
export PYTHONNOUSERSITE=1
```

---

## Running the Pipeline

### Baseline Evaluation

```bash
python -m src.evaluate_gsm8k
```

or with Slurm:

```bash
sbatch run_gsm8k_baseline.slurm
```

### Preference Generation

```bash
python -m src.generate_preferences_gsm8k
```

or:

```bash
sbatch run_generate_preferences.slurm
```

### DPO Training

```bash
python -m src.train_dpo_gsm8k
```

or:

```bash
sbatch run_dpo_gsm8k.slurm
```

### DPO Evaluation

```bash
python -m src.evaluate_gsm8k_dpo
```

or:

```bash
sbatch run_gsm8k_dpo_eval.slurm
```

### GRPO-lite Pair Generation

```bash
python -m src.generate_grpo_lite_gsm8k
```

or:

```bash
sbatch run_generate_grpo_lite.slurm
```

### GRPO-lite Training

```bash
python -m src.train_grpo_lite_gsm8k
```

or:

```bash
sbatch run_grpo_lite_gsm8k.slurm
```

### GRPO-lite Evaluation

```bash
python -m src.evaluate_gsm8k_grpo_lite
```

or:

```bash
sbatch run_gsm8k_grpo_lite_eval.slurm
```

---

## Comparison Script

```bash
python - <<'PY'
import pandas as pd

base = pd.read_csv("outputs/qwen_1.5b_gsm8k_baseline_100.csv")
dpo = pd.read_csv("outputs/dpo_qwen_1.5b_gsm8k_eval_100.csv")
grpo = pd.read_csv("outputs/grpo_lite_qwen_1.5b_gsm8k_eval_100.csv")

rows = [
    ["Qwen2.5-1.5B-Instruct", "Base", base["correct"].mean() * 100],
    ["Qwen2.5-1.5B-Instruct", "DPO", dpo["correct"].mean() * 100],
    ["Qwen2.5-1.5B-Instruct", "GRPO-lite", grpo["correct"].mean() * 100],
]

df = pd.DataFrame(rows, columns=["model", "method", "accuracy_percent"])
print(df.to_string(index=False))
df.to_csv("outputs/gsm8k_base_dpo_grpo_lite_comparison_100.csv", index=False)
PY
```

---

## Engineering Challenges

### Parser Noise

Loose final-answer extraction caused fake correct labels. This was fixed with explicit strict answer parsing.

### Parser False Negatives

The strict parser initially rejected correct LaTeX-style answers such as:

```text
\text{Final Answer: } 72
```

and wordy final answers such as:

```text
Final Answer: Weng earned $10.
```

The parser was updated to accept these explicit final-answer formats without using arbitrary fallback extraction.

### Package Leakage

On the cluster, Python sometimes imported packages from `~/.local` instead of the conda environment.

Fix:

```bash
export PYTHONNOUSERSITE=1
```

### B200 Compatibility

The current environment used `torch==2.5.1+cu121`, which does not support NVIDIA B200 `sm_100`. Experiments were run on NVIDIA L4 instead.

### Data Quality vs Regeneration Cost

When parser issues were found, the efficient fix was to re-score and clean existing generations rather than regenerate all model outputs. Future versions should save raw generations separately from preference pairs.

---

## Limitations

- Results are currently reported on the first 100 GSM8K test examples.
- Preference data was generated from 300 training questions.
- GRPO-lite is GRPO-inspired but not a full GRPO implementation.
- The verifier is based on final-answer exact match, so reasoning quality is evaluated indirectly.
- Some formatting-based parser errors are possible despite strict parsing improvements.

---

## Future Work

- Evaluate on the full GSM8K test set.
- Add ORPO as another preference optimization baseline.
- Save raw generations and build parser-independent re-scoring pipelines.
- Add detailed failure analysis: fixed examples, broken examples, arithmetic errors, truncation errors.
- Add plots for training loss, reward margins, and accuracy comparison.
- Implement full GRPO with group-relative advantages and direct policy optimization.
- Test transfer to other reasoning datasets.

---

## Personal Project Highlights

This project demonstrates:

- LLM inference and evaluation
- verifier-based reward design
- preference dataset construction
- answer parsing and data-quality debugging
- LoRA fine-tuning
- DPO training
- GRPO-inspired optimization
- GPU/Slurm experimentation on HPC
- reproducible experiment tracking

---

## Resume Bullet

Built a verifiable RLHF-style reasoning pipeline for GSM8K using Qwen2.5-1.5B, automatically generating verifier-labeled preference pairs from sampled reasoning traces and improving accuracy from 38% to 55% with DPO and 57% with a GRPO-lite verifier-guided method.

---

## Short Description

This project improves a small open-source reasoning model using automatic answer verification instead of human preference labels. It generates multiple GSM8K solutions per problem, verifies final answers, converts them into preference pairs, and trains LoRA adapters with DPO and a GRPO-inspired method. The final system improves Qwen2.5-1.5B-Instruct from 38% to 57% accuracy on the first 100 GSM8K test examples.
