"""
Train a GRPO-lite preference model on GSM8K preference pairs.

This script does not implement full GRPO.

Instead, it trains on GRPO-lite pairs that were created by:
1. Sampling a group of responses per GSM8K question.
2. Scoring each response with exact-answer verification.
3. Computing group-relative reward/advantage.
4. Converting high-reward vs low-reward responses into chosen/rejected pairs.

Training still uses DPOTrainer internally, but the data was generated using
a GRPO-inspired group-relative verifier pipeline.

Run from project root:

    python -m src.train_grpo_lite_gsm8k
"""

import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from src.config import MODEL_NAME


PREFERENCE_DATA_PATH = "data/gsm8k_qwen_1.5b_grpo_lite_pairs_300_v2_clean.jsonl"
OUTPUT_DIR = "outputs/grpo_lite_qwen_1.5b_gsm8k_lora"

MAX_LENGTH = 1024
MAX_PROMPT_LENGTH = 512


def load_tokenizer():
    """
    Load tokenizer and configure padding.
    """

    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


def load_model():
    """
    Load base causal LM for GRPO-lite preference training.
    """

    print(f"Loading model: {MODEL_NAME}")

    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
        )

    # Important for training with gradient checkpointing.
    model.config.use_cache = False

    return model


def main():
    """
    Main GRPO-lite preference training function.
    """

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("GRPO-lite Preference Training")
    print("-----------------------------")
    print(f"Model: {MODEL_NAME}")
    print(f"Preference data: {PREFERENCE_DATA_PATH}")
    print(f"Output dir: {OUTPUT_DIR}")

    print("\nLoading GRPO-lite preference dataset...")
    dataset = load_dataset(
        "json",
        data_files=PREFERENCE_DATA_PATH,
        split="train",
    )

    print(dataset)
    print("First row keys:", dataset[0].keys())
    print("Number of GRPO-lite preference pairs:", len(dataset))

    tokenizer = load_tokenizer()
    model = load_model()

    # LoRA config for Qwen-style transformer blocks.
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    training_args = DPOConfig(
        output_dir=OUTPUT_DIR,

        # Small batch because L4 has 24GB VRAM.
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,

        # Small dataset, so 3 epochs is okay.
        num_train_epochs=3,

        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,

        logging_steps=5,
        save_steps=50,
        save_total_limit=2,

        bf16=False,
        fp16=torch.cuda.is_available(),

        gradient_checkpointing=True,

        max_length=MAX_LENGTH,
        max_prompt_length=MAX_PROMPT_LENGTH,

        remove_unused_columns=False,

        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
    )

    print("\nStarting GRPO-lite preference training...")
    trainer.train()

    print("\nSaving final GRPO-lite LoRA adapter...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\nSaved GRPO-lite LoRA adapter to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()