"""
Prompt templates for the project.

This file contains functions that convert raw dataset questions into
model prompts.
"""


def build_gsm8k_prompt(question: str) -> str:
    """
    Build the prompt for GSM8K math problems.

    We ask the model to solve step by step, but we also force a clean final
    answer format so that evaluation is easier.

    Args:
        question: The GSM8K math question.

    Returns:
        A formatted prompt string.
    """

    return f"""Solve the math problem step by step.

Question:
{question}

Give your final answer in this exact format:
Final Answer: <number>
"""