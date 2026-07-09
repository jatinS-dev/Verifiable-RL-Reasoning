"""
Evaluate DPO-trained Qwen model on GSM8K.

This script:
1. Loads base Qwen2.5-1.5B-Instruct.
2. Loads the trained LoRA DPO adapter.
3. Evaluates on GSM8K test examples.
4. Saves predictions to CSV.

Run from project root:

    python -m src.evaluate_gsm8k_dpo
"""

import os
import time

import pandas as pd
import torch
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import DATASET_NAME, MODEL_NAME, N_EVAL
from src.parsing import (
    extract_gsm8k_gold_answer,
    extract_predicted_answer,
    is_correct,
)
from src.prompts import build_gsm8k_prompt

ADAPTER_PATH = "outputs/grpo_lite_qwen_1.5b_gsm8k_lora"
OUTPUT_PATH = "outputs/grpo_lite_qwen_1.5b_gsm8k_eval_100.csv"


def load_dpo_model_and_tokenizer():
    """
    Load base model, then attach the trained LoRA adapter.
    """

    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model: {MODEL_NAME}")

    if torch.cuda.is_available():
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
        )

    print(f"Loading LoRA adapter: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    model.eval()

    return tokenizer, model


def format_prompt_for_model(tokenizer, prompt: str) -> str:
    """
    Format prompt using chat template if available.
    """

    messages = [{"role": "user", "content": prompt}]

    if tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return prompt


def generate_answer(
    tokenizer,
    model,
    question: str,
    max_new_tokens: int = 256,
) -> tuple[str, int]:
    """
    Generate one answer for one GSM8K question.
    """

    prompt = build_gsm8k_prompt(question)
    text = format_prompt_for_model(tokenizer, prompt)

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    num_generated_tokens = generated_tokens.shape[0]

    decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return decoded, num_generated_tokens


def evaluate():
    """
    Run DPO model evaluation.
    """

    os.makedirs("outputs", exist_ok=True)

    print("Loading GSM8K dataset...")
    dataset = load_dataset(DATASET_NAME, "main")
    test_data = dataset["test"]

    print(f"Test examples available: {len(test_data)}")
    print(f"Evaluating first {N_EVAL} examples")
    print(f"Base model: {MODEL_NAME}")
    print(f"DPO adapter: {ADAPTER_PATH}")

    tokenizer, model = load_dpo_model_and_tokenizer()

    results = []

    total_start_time = time.perf_counter()

    for i in tqdm(range(N_EVAL)):
        item = test_data[i]

        question = item["question"]
        gold = extract_gsm8k_gold_answer(item["answer"])

        example_start_time = time.perf_counter()

        output, num_generated_tokens = generate_answer(
            tokenizer=tokenizer,
            model=model,
            question=question,
        )

        example_end_time = time.perf_counter()
        example_time_sec = example_end_time - example_start_time

        tokens_per_second = (
            num_generated_tokens / example_time_sec
            if example_time_sec > 0
            else 0.0
        )

        pred = extract_predicted_answer(output)
        correct = is_correct(pred, gold)

        results.append(
            {
                "idx": i,
                "question": question,
                "gold": gold,
                "pred": pred,
                "correct": correct,
                "output": output,
                "example_time_sec": example_time_sec,
                "num_generated_tokens": num_generated_tokens,
                "tokens_per_second": tokens_per_second,
            }
        )

    total_end_time = time.perf_counter()
    total_time_sec = total_end_time - total_start_time

    df = pd.DataFrame(results)

    accuracy = df["correct"].mean()

    avg_time_per_example = df["example_time_sec"].mean()
    median_time_per_example = df["example_time_sec"].median()

    avg_generated_tokens = df["num_generated_tokens"].mean()
    median_generated_tokens = df["num_generated_tokens"].median()

    avg_tokens_per_second = df["tokens_per_second"].mean()
    median_tokens_per_second = df["tokens_per_second"].median()

    print("\nDPO Evaluation Results")
    print("----------------------")
    print(f"Base model: {MODEL_NAME}")
    print(f"DPO adapter: {ADAPTER_PATH}")
    print("Dataset: GSM8K test")
    print(f"Examples evaluated: {N_EVAL}")
    print(f"Accuracy: {accuracy:.4f} = {accuracy * 100:.2f}%")

    print("\nTiming")
    print("------")
    print(f"Total runtime: {total_time_sec:.2f} sec = {total_time_sec / 60:.2f} min")
    print(f"Avg time/example: {avg_time_per_example:.2f} sec")
    print(f"Median time/example: {median_time_per_example:.2f} sec")

    print("\nToken Statistics")
    print("----------------")
    print(f"Avg generated tokens/example: {avg_generated_tokens:.2f}")
    print(f"Median generated tokens/example: {median_generated_tokens:.2f}")
    print(f"Avg generation speed: {avg_tokens_per_second:.2f} tokens/sec")
    print(f"Median generation speed: {median_tokens_per_second:.2f} tokens/sec")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved DPO evaluation results to: {OUTPUT_PATH}")

    print("\nFirst 10 predictions:")
    print(
        df[
            [
                "idx",
                "gold",
                "pred",
                "correct",
                "example_time_sec",
                "num_generated_tokens",
                "tokens_per_second",
            ]
        ].head(10)
    )


if __name__ == "__main__":
    evaluate()
