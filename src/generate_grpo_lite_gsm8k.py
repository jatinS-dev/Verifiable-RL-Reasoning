"""
Generate GRPO-lite preference pairs for GSM8K.

This is not full GRPO. Instead, it is a GRPO-inspired verifier-guided
preference generation pipeline.

For each question:
1. Generate a group of sampled responses.
2. Score each response using exact-answer verification.
3. Compute group-relative rewards / advantages.
4. Convert high-reward vs low-reward responses into preference pairs.
5. Save JSONL pairs for preference optimization.

Run from project root:

    python -m src.generate_grpo_lite_gsm8k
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


N_TRAIN_PREF = 300
GROUP_SIZE = 6
MAX_PAIRS_PER_QUESTION = 3

TEMPERATURE = 0.8
TOP_P = 0.95
MAX_NEW_TOKENS = 512

OUTPUT_PATH = "data/gsm8k_qwen_1.5b_grpo_lite_pairs_300_v2.jsonl"

SEED = 123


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

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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


def generate_one_response(tokenizer, model, question: str) -> tuple[str, int, float]:
    """
    Generate one sampled response.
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
    Remove exact duplicate outputs.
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


def add_group_relative_advantages(responses: list[dict[str, Any]]) -> tuple[float, float]:
    """
    Compute group mean, std, and advantage for each response.

    reward = 1.0 if correct
    reward = 0.0 otherwise

    advantage = (reward - group_mean) / group_std
    """

    rewards = [float(r["reward"]) for r in responses]

    group_mean = sum(rewards) / len(rewards)

    variance = sum((r - group_mean) ** 2 for r in rewards) / len(rewards)
    group_std = variance ** 0.5

    # Avoid divide-by-zero when all responses have the same reward.
    denom = group_std if group_std > 1e-8 else 1.0

    for response in responses:
        response["group_mean_reward"] = group_mean
        response["group_std_reward"] = group_std
        response["advantage"] = (response["reward"] - group_mean) / denom

    return group_mean, group_std


def build_grpo_lite_pairs(
    prompt: str,
    source_idx: int,
    gold: str,
    responses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Build group-relative chosen/rejected pairs.

    Chosen responses are those above group mean.
    Rejected responses are those below group mean.

    This is GRPO-lite because it uses group-relative reward information,
    but converts the group into preference pairs instead of directly
    optimizing a full GRPO objective.
    """

    if len(responses) < 2:
        return []

    group_mean, group_std = add_group_relative_advantages(responses)

    # If all rewards are the same, there is no relative learning signal.
    if group_std <= 1e-8:
        return []

    chosen_candidates = [r for r in responses if r["reward"] > group_mean]
    rejected_candidates = [r for r in responses if r["reward"] < group_mean]

    if len(chosen_candidates) == 0 or len(rejected_candidates) == 0:
        return []

    pairs = []

    for chosen in chosen_candidates:
        for rejected in rejected_candidates:
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen["output"],
                    "rejected": rejected["output"],
                    "gold": gold,
                    "chosen_pred": chosen["pred"],
                    "rejected_pred": rejected["pred"],
                    "chosen_reward": chosen["reward"],
                    "rejected_reward": rejected["reward"],
                    "chosen_advantage": chosen["advantage"],
                    "rejected_advantage": rejected["advantage"],
                    "group_mean_reward": group_mean,
                    "group_std_reward": group_std,
                    "source_idx": source_idx,
                }
            )

    # Prefer strongest margin pairs.
    pairs.sort(
        key=lambda x: x["chosen_advantage"] - x["rejected_advantage"],
        reverse=True,
    )

    return pairs[:MAX_PAIRS_PER_QUESTION]


def main():
    """
    Main GRPO-lite generation loop.
    """

    set_seed(SEED)

    os.makedirs("data", exist_ok=True)

    print("GRPO-lite Pair Generation")
    print("-------------------------")
    print(f"Model: {MODEL_NAME}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Questions: {N_TRAIN_PREF}")
    print(f"Group size: {GROUP_SIZE}")
    print(f"Output path: {OUTPUT_PATH}")

    print("\nLoading GSM8K dataset...")
    dataset = load_dataset(DATASET_NAME, "main")
    train_data = dataset["train"]

    print(f"Train examples available: {len(train_data)}")

    tokenizer, model = load_model_and_tokenizer()

    all_pairs = []

    stats = {
        "questions_processed": 0,
        "total_responses": 0,
        "correct_responses": 0,
        "wrong_or_unusable_responses": 0,
        "questions_with_mixed_rewards": 0,
        "questions_with_pairs": 0,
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

        for _ in range(GROUP_SIZE):
            output, num_tokens, time_sec = generate_one_response(
                tokenizer=tokenizer,
                model=model,
                question=question,
            )

            pred = extract_predicted_answer_strict(output)

            if pred is None:
                correct = False
            else:
                correct = is_correct(pred, gold)

            reward = 1.0 if correct else 0.0

            responses.append(
                {
                    "output": output,
                    "pred": pred,
                    "correct": correct,
                    "reward": reward,
                    "num_generated_tokens": num_tokens,
                    "time_sec": time_sec,
                }
            )

            stats["total_responses"] += 1
            stats["total_generation_time_sec"] += time_sec
            stats["total_generated_tokens"] += num_tokens

            if correct:
                stats["correct_responses"] += 1
            else:
                stats["wrong_or_unusable_responses"] += 1

        responses = deduplicate_responses(responses)

        rewards = [r["reward"] for r in responses]

        if len(set(rewards)) > 1:
            stats["questions_with_mixed_rewards"] += 1

        pairs = build_grpo_lite_pairs(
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

        if (idx + 1) % 25 == 0:
            print("\nProgress summary")
            print("----------------")
            print(f"Questions processed: {stats['questions_processed']}")
            print(f"Total responses: {stats['total_responses']}")
            print(f"Correct responses: {stats['correct_responses']}")
            print(f"Wrong/unusable responses: {stats['wrong_or_unusable_responses']}")
            print(f"Questions with mixed rewards: {stats['questions_with_mixed_rewards']}")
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

    print("\nGRPO-lite Generation Results")
    print("----------------------------")
    print(f"Model: {MODEL_NAME}")
    print(f"Questions processed: {stats['questions_processed']}")
    print(f"Group size: {GROUP_SIZE}")
    print(f"Total responses: {stats['total_responses']}")
    print(f"Correct responses: {stats['correct_responses']}")
    print(f"Wrong/unusable responses: {stats['wrong_or_unusable_responses']}")
    print(f"Questions with mixed rewards: {stats['questions_with_mixed_rewards']}")
    print(f"Questions producing pairs: {stats['questions_with_pairs']}")
    print(f"Total GRPO-lite pairs: {stats['total_pairs']}")
    print(f"Avg time/response: {avg_time_per_response:.2f} sec")
    print(f"Avg tokens/response: {avg_tokens_per_response:.2f}")
    print(f"Avg tokens/sec: {avg_tokens_per_second:.2f}")
    print(f"Total runtime: {total_runtime / 60:.2f} min")
    print(f"Saved GRPO-lite pairs to: {OUTPUT_PATH}")

    if len(all_pairs) > 0:
        print("\nFirst GRPO-lite pair:")
        print(json.dumps(all_pairs[0], indent=2)[:2500])


if __name__ == "__main__":
    main()
