"""Prompt templates: direct answer vs. chain-of-thought on GSM8K."""

# Same in both modes, so metrics.py parses both the same way
FORMAT = "Put your final answer in \\boxed{}."

# The ONLY thing that differs between the two conditions
INSTRUCTIONS = {
    "direct": "Answer immediately. Do not show any working or explanation.",
    "cot": "Think step by step, showing your reasoning before giving the answer.",
}

# Direct answers are short; CoT needs room to reason
MAX_NEW_TOKENS = {"direct": 32, "cot": 512}


def build_messages(question, mode):
    if mode not in INSTRUCTIONS:
        raise ValueError(f"unknown mode {mode!r}, expected one of {sorted(INSTRUCTIONS)}")
    content = f"{question}\n\n{INSTRUCTIONS[mode]} {FORMAT}"
    return [{"role": "user", "content": content}]
