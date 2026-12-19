"""Scoring helpers for GSM8K: answer parsing, accuracy, bootstrap CIs."""

import math
import random
import re
from typing import Optional

# Try the comma form first, otherwise "1,250.50" gets split into 1 and 250.50
NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def last_number(s):
    nums = NUMBER.findall(s)
    if not nums:
        return None
    return float(nums[-1].replace(",", ""))


def find_boxed(text):
    """Contents of each \\boxed{...}. Counts braces so \\frac{1}{2} survives."""
    out = []
    pos = 0
    while (start := text.find(r"\boxed{", pos)) != -1:
        i = start + len(r"\boxed{")
        depth = 1
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[start + len(r"\boxed{") : i - 1])
        pos = i
    return out


def extract_gold(answer):
    # GSM8K puts the final answer after "####"
    if "####" not in answer:
        raise ValueError(f"no #### in gold answer: {answer!r}")
    val = last_number(answer.split("####")[-1])
    if val is None:
        raise ValueError(f"nothing numeric after ####: {answer!r}")
    return val


def strip_latex(s):
    # LaTeX thousands separators: 1{,}250 and 1\,250 should both read as 1250
    return s.replace("{,}", ",").replace("\\,", "").replace("\\$", "").replace("$", "")


def extract_pred(text) -> Optional[float]:
    # Models often box the answer and then keep going ("...or 126 over 7 days"),
    # so the last boxed number wins over the last number in the text.
    for box in reversed(find_boxed(text)):
        val = last_number(strip_latex(box))
        if val is not None:
            return val
    return last_number(strip_latex(text))


def is_correct(pred, gold, tol=1e-6):
    return pred is not None and abs(pred - gold) <= tol


def accuracy(results):
    if not results:
        raise ValueError("empty results")
    return sum(results) / len(results)


def bootstrap_ci(results, n_resamples=1000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for accuracy. alpha=0.05 gives a 95% interval.

    Seeded by default so a rerun reports the same interval.
    """
    if not results:
        raise ValueError("empty results")

    rng = random.Random(seed)
    scores = [int(r) for r in results]
    n = len(scores)
    accs = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(n_resamples))

    lo = math.floor(alpha / 2 * n_resamples)
    hi = math.ceil((1 - alpha / 2) * n_resamples) - 1
    return accs[lo], accs[hi]
