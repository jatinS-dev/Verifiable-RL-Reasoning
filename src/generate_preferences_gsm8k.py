"""
Generate GSM8K preference pairs for DPO.

This script:
1. Loads a model.
2. Loads GSM8K train split.
3. Generates multiple responses per question.
4. Parses each generated final answer.
5. Labels responses as correct or incorrect.
6. Builds chosen/rejected pairs.
7. Saves the preference dataset as JSONL.

Run from project root:

    python -m src.generate_preferences_gsm8k
"""

import json
import os
import random
import time
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import DATASET_NAME, MODEL_NAME
from src.parsing import (
    extract_gsm8k_gold_answer,
    extract_predicted_answer_strict,
    is_correct,
)
from src.prompts import build_gsm8k_prompt


# Start small. Do not use all GSM8K yet.
N_TRAIN_PREF = 300

# Number of sampled responses per question.
NUM_RESPONSES_PER_QUESTION = 6

# Cap pairs so one question does not dominate the dataset.
MAX_PAIRS_PER_QUESTION = 3

# Sampling settings.
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 512

# Output path.
OUTPUT_PATH = "data/gsm8k_qwen_1.5b_preference_pairs_300_strict.jsonl"

# For reproducibility.
SEED = 42


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer():
    """
    Load tokenizer and model.
    """

    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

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

    model.eval()

    return tokenizer, model


def format_prompt_for_model(tokenizer, prompt: str) -> str:
    """
    Format prompt for chat/instruct models when chat template is available.
    Otherwise, use plain prompt.
    """

    messages = [{"role": "user", "content": prompt}]

    if tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return prompt


def generate_one_response(tokenizer, model, question: str) -> tuple[str, int, float]:
    """
    Generate one sampled response for one question.

    Returns:
        output: generated text
        num_generated_tokens: number of generated tokens
        time_sec: generation time
    """

    prompt = build_gsm8k_prompt(question)
    text = format_prompt_for_model(tokenizer, prompt)

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            pad_token_id=tokenizer.eos_token_id,
        )

    end = time.perf_counter()

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    num_generated_tokens = generated_tokens.shape[0]

    decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return decoded, num_generated_tokens, end - start


def deduplicate_responses(responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Remove duplicate generated responses.

    We deduplicate by stripped output text.
    """

    seen = set()
    unique = []

    for response in responses:
        key = response["output"].strip()

        if key in seen:
            continue

        seen.add(key)
        unique.append(response)

    return unique


def build_pairs_for_question(
    prompt: str,
    source_idx: int,
    gold: str,
    responses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Build chosen/rejected pairs from generated responses for one question.

    Correct responses become chosen.
    Incorrect responses become rejected.
    """

    correct_responses = [r for r in responses if r["correct"]]
    wrong_responses = [r for r in responses if not r["correct"]]

    if len(correct_responses) == 0 or len(wrong_responses) == 0:
        return []

    all_pairs = []

    for chosen in correct_responses:
        for rejected in wrong_responses:
            all_pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen["output"],
                    "rejected": rejected["output"],
                    "gold": gold,
                    "chosen_pred": chosen["pred"],
                    "rejected_pred": rejected["pred"],
                    "source_idx": source_idx,
                }
            )

    random.shuffle(all_pairs)

    return all_pairs[:MAX_PAIRS_PER_QUESTION]


def main():
    """
    Main preference generation loop.
    """

    set_seed(SEED)

    os.makedirs("data", exist_ok=True)

    print("Loading GSM8K dataset...")
    dataset = load_dataset(DATASET_NAME, "main")
    train_data = dataset["train"]

    print(f"Train examples available: {len(train_data)}")
    print(f"Processing first {N_TRAIN_PREF} examples")
    print(f"Responses/question: {NUM_RESPONSES_PER_QUESTION}")
    print(f"Output path: {OUTPUT_PATH}")

    tokenizer, model = load_model_and_tokenizer()

    all_pairs = []

    stats = {
        "questions_processed": 0,
        "questions_with_correct": 0,
        "questions_with_wrong": 0,
        "questions_with_pairs": 0,
        "total_responses": 0,
        "total_correct_responses": 0,
        "total_wrong_responses": 0,
        "total_pairs": 0,
        "total_generation_time_sec": 0.0,
        "total_generated_tokens": 0,
    }

    total_start = time.perf_counter()

    for idx in tqdm(range(N_TRAIN_PREF)):
        item = train_data[idx]

        question = item["question"]
        gold = extract_gsm8k_gold_answer(item["answer"])
        prompt = build_gsm8k_prompt(question)

        responses = []

        for _ in range(NUM_RESPONSES_PER_QUESTION):
            output, num_tokens, time_sec = generate_one_response(
                tokenizer=tokenizer,
                model=model,
                question=question,
            )

            pred = extract_predicted_answer_strict(output)
            # If no explicit final answer was found, mark it unusable.
            # We do not want to create DPO pairs from truncated or ambiguous outputs.
            if pred is None:
                correct = False
            else:
                correct = is_correct(pred, gold)
    
            

            responses.append(
                {
                    "output": output,
                    "pred": pred,
                    "correct": correct,
                    "num_generated_tokens": num_tokens,
                    "time_sec": time_sec,
                }
            )

            stats["total_responses"] += 1
            stats["total_generation_time_sec"] += time_sec
            stats["total_generated_tokens"] += num_tokens

            if correct:
                stats["total_correct_responses"] += 1
            else:
                stats["total_wrong_responses"] += 1

        responses = deduplicate_responses(responses)

        has_correct = any(r["correct"] for r in responses)
        has_wrong = any(not r["correct"] for r in responses)

        if has_correct:
            stats["questions_with_correct"] += 1

        if has_wrong:
            stats["questions_with_wrong"] += 1

        pairs = build_pairs_for_question(
            prompt=prompt,
            source_idx=idx,
            gold=gold,
            responses=responses,
        )

        if len(pairs) > 0:
            stats["questions_with_pairs"] += 1
            all_pairs.extend(pairs)

        stats["questions_processed"] += 1
        stats["total_pairs"] = len(all_pairs)

        # Periodic progress summary.
        if (idx + 1) % 25 == 0:
            print("\nProgress summary")
            print("----------------")
            print(f"Questions processed: {stats['questions_processed']}")
            print(f"Total responses: {stats['total_responses']}")
            print(f"Correct responses: {stats['total_correct_responses']}")
            print(f"Wrong responses: {stats['total_wrong_responses']}")
            print(f"Questions with pairs: {stats['questions_with_pairs']}")
            print(f"Total pairs: {stats['total_pairs']}")

    total_end = time.perf_counter()
    total_runtime = total_end - total_start

    with open(OUTPUT_PATH, "w") as f:
        for pair in all_pairs:
            f.write(json.dumps(pair) + "\n")

    avg_time_per_response = (
        stats["total_generation_time_sec"] / stats["total_responses"]
        if stats["total_responses"] > 0
        else 0.0
    )

    avg_tokens_per_response = (
        stats["total_generated_tokens"] / stats["total_responses"]
        if stats["total_responses"] > 0
        else 0.0
    )

    avg_tokens_per_second = (
        stats["total_generated_tokens"] / stats["total_generation_time_sec"]
        if stats["total_generation_time_sec"] > 0
        else 0.0
    )

    print("\nPreference Generation Results")
    print("-----------------------------")
    print(f"Model: {MODEL_NAME}")
    print(f"Questions processed: {stats['questions_processed']}")
    print(f"Responses/question: {NUM_RESPONSES_PER_QUESTION}")
    print(f"Total responses: {stats['total_responses']}")
    print(f"Correct responses: {stats['total_correct_responses']}")
    print(f"Wrong responses: {stats['total_wrong_responses']}")
    print(f"Questions with at least one correct response: {stats['questions_with_correct']}")
    print(f"Questions with at least one wrong response: {stats['questions_with_wrong']}")
    print(f"Questions producing preference pairs: {stats['questions_with_pairs']}")
    print(f"Total preference pairs: {stats['total_pairs']}")
    print(f"Avg time/response: {avg_time_per_response:.2f} sec")
    print(f"Avg tokens/response: {avg_tokens_per_response:.2f}")
    print(f"Avg tokens/sec: {avg_tokens_per_second:.2f}")
    print(f"Total runtime: {total_runtime / 60:.2f} min")
    print(f"Saved preference pairs to: {OUTPUT_PATH}")

    if len(all_pairs) > 0:
        print("\nFirst preference pair:")
        print(json.dumps(all_pairs[0], indent=2)[:2000])


if __name__ == "__main__":
    main()