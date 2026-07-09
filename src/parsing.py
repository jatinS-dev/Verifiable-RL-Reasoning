"""
Answer parsing utilities.

These functions extract gold answers from GSM8K and predicted answers from
model outputs.
"""

import re


def clean_number_string(x: str | None) -> str | None:
    """
    Clean a number-like string.

    Handles:
    - commas: "1,000" -> "1000"
    - dollar signs: "$20" -> "20"
    - trailing periods: "20." -> "20"
    - whitespace
    """

    if x is None:
        return None

    x = str(x).strip()
    x = x.replace(",", "")
    x = x.replace("$", "")
    x = x.strip()

    # Remove trailing punctuation that often appears after final answers.
    x = x.rstrip(".")
    x = x.rstrip(",")

    return x.strip()


def extract_gsm8k_gold_answer(answer_text: str) -> str | None:
    """
    Extract the final numeric answer from a GSM8K answer string.

    GSM8K answers usually end with:
        #### 42
    """

    match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_text)

    if match:
        return clean_number_string(match.group(1))

    return None


def extract_boxed_answer(text: str) -> str | None:
    """
    Extract answer from LaTeX boxed format.

    Handles:
        \\boxed{42}
        boxed{42}
        \\boxed{1,000}
    """

    patterns = [
        r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}",
        r"boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return clean_number_string(match.group(1))

    return None


def extract_predicted_answer(model_output: str) -> str | None:
    """
    Extract the final numeric answer from model output.

    We try multiple patterns in order:
    1. Final Answer: 42
    2. Answer: 42
    3. The answer is 42
    4. \\boxed{42}
    5. #### 42
    6. Fallback: last number in output
    """

    if model_output is None:
        return None

    text = str(model_output)

    # 1. Preferred format: Final Answer: 42
    patterns = [
        r"Final Answer:\s*(-?[\d,]+(?:\.\d+)?)",
        r"Final answer:\s*(-?[\d,]+(?:\.\d+)?)",
        r"Answer:\s*(-?[\d,]+(?:\.\d+)?)",
        r"The answer is\s*(-?[\d,]+(?:\.\d+)?)",
        r"the answer is\s*(-?[\d,]+(?:\.\d+)?)",
        r"Therefore,?\s+the answer is\s*(-?[\d,]+(?:\.\d+)?)",
        r"####\s*(-?[\d,]+(?:\.\d+)?)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return clean_number_string(match.group(1))

    # 2. Boxed answer: \boxed{42}
    boxed = extract_boxed_answer(text)
    if boxed is not None:
        return boxed

    # 3. Fallback: use the last number in output.
    # This is imperfect, but useful for baseline evaluation.
    numbers = re.findall(r"-?[\d,]+(?:\.\d+)?", text)

    if numbers:
        return clean_number_string(numbers[-1])

    return None


def normalize_number(x: str | None) -> str | None:
    """
    Normalize numeric strings before comparison.

    Examples:
        "42.0"  -> "42"
        "1,000" -> "1000"
        " 5 "   -> "5"
    """

    if x is None:
        return None

    x = clean_number_string(x)

    if x is None or x == "":
        return None

    try:
        value = float(x)

        if value.is_integer():
            return str(int(value))

        return str(value)

    except ValueError:
        return x


def is_correct(pred: str | None, gold: str | None) -> bool:
    """
    Compare predicted answer and gold answer after normalization.
    """

    return normalize_number(pred) == normalize_number(gold)

def extract_predicted_answer_strict(model_output: str) -> str | None:
    """
    Strict answer extractor for preference-data generation.

    This only accepts explicit answer formats.
    It does NOT fall back to the last number, because that can accidentally
    extract step numbers or intermediate calculations.

    Accepted formats:
        Final Answer: 42
        Answer: 42
        The answer is 42
        \\boxed{42}
        #### 42
    """

    if model_output is None:
        return None

    text = str(model_output)

    patterns = [
        r"Final Answer:\s*(-?[\d,]+(?:\.\d+)?)",
        r"Final answer:\s*(-?[\d,]+(?:\.\d+)?)",
        r"final answer is\s*(-?[\d,]+(?:\.\d+)?)",
        r"final answer is:\s*(-?[\d,]+(?:\.\d+)?)",
        r"final answer is\s*:?\s*(-?[\d,]+(?:\.\d+)?)",
        r"Answer:\s*(-?[\d,]+(?:\.\d+)?)",
        r"The answer is\s*(-?[\d,]+(?:\.\d+)?)",
        r"the answer is\s*(-?[\d,]+(?:\.\d+)?)",
        r"Therefore,?\s+the answer is\s*(-?[\d,]+(?:\.\d+)?)",
        r"####\s*(-?[\d,]+(?:\.\d+)?)",

        # LaTeX text format, e.g. \text{Final Answer: } 72
        r"\\text\{Final Answer:\s*\}\s*(-?[\d,]+(?:\.\d+)?)",
        r"\\text\{Final Answer:\s*(-?[\d,]+(?:\.\d+)?)\s*\}",
        r"\\text\{Answer:\s*\}\s*(-?[\d,]+(?:\.\d+)?)",
        r"\\text\{Answer:\s*(-?[\d,]+(?:\.\d+)?)\s*\}",
        r"Final Answer:\s*[^\d-]*\$?\s*(-?[\d,]+(?:\.\d+)?)",
        r"Answer:\s*[^\d-]*\$?\s*(-?[\d,]+(?:\.\d+)?)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return clean_number_string(match.group(1))

    boxed = extract_boxed_answer(text)
    if boxed is not None:
        return boxed

    return None
