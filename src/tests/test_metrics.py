"""Tests for src/metrics.py.

Your job: write src/metrics.py so every test here passes.

Run from the repo root with either:
    python -m pytest tests/ -v
    python tests/test_metrics.py
"""

import sys
from pathlib import Path

# Let this file import from src/ no matter how it's run
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import accuracy, bootstrap_ci, extract_gold, extract_pred, is_correct  # noqa: E402


# ---------- extract_gold: parse GSM8K reference answers ----------

def test_gold_basic():
    assert extract_gold("Some working out...\n#### 72") == 72.0


def test_gold_with_comma():
    assert extract_gold("Work here\n#### 1,000") == 1000.0


def test_gold_negative():
    assert extract_gold("Work here\n#### -5") == -5.0


# ---------- extract_pred: parse the model's answer ----------

def test_pred_last_number():
    assert extract_pred("She has 16 eggs, uses 7, so the answer is 18.") == 18.0


def test_pred_prefers_boxed_over_later_numbers():
    # Real failure mode: the model boxes its answer, then keeps talking.
    text = r"So she makes \boxed{18} dollars a day, or 126 over 7 days."
    assert extract_pred(text) == 18.0


def test_pred_uses_last_boxed():
    text = r"First guess \boxed{12}. Wait, recheck: \boxed{14}"
    assert extract_pred(text) == 14.0


def test_pred_boxed_with_dollar_sign():
    assert extract_pred(r"The answer is \boxed{\$18}") == 18.0
    assert extract_pred(r"The answer is \boxed{$18}") == 18.0


def test_pred_latex_thousands_separators():
    # Models writing LaTeX often format 1,250 as 1{,}250 or 1\,250 inside \boxed{}.
    assert extract_pred(r"The answer is \boxed{1{,}250}") == 1250.0
    assert extract_pred(r"The answer is \boxed{1\,250}") == 1250.0


def test_pred_comma_and_decimal():
    assert extract_pred("Total revenue: $1,250.50") == 1250.5


def test_pred_negative():
    assert extract_pred("The temperature dropped to -3 degrees.") == -3.0


def test_pred_no_number():
    assert extract_pred("I cannot solve this problem.") is None


# ---------- is_correct ----------

def test_correct_match():
    assert is_correct(18.0, 18.0) is True


def test_correct_mismatch():
    assert is_correct(17.0, 18.0) is False


def test_correct_none_prediction():
    assert is_correct(None, 18.0) is False


# ---------- accuracy ----------

def test_accuracy():
    assert accuracy([True, False, True, True]) == 0.75


# ---------- bootstrap_ci: 95% confidence interval for accuracy ----------

def test_ci_contains_accuracy():
    results = [True] * 70 + [False] * 30
    low, high = bootstrap_ci(results, n_resamples=2000, seed=0)
    assert 0.0 <= low < 0.70 < high <= 1.0


def test_ci_width_is_sensible():
    # With 100 problems at 70% accuracy, a 95% CI is roughly +/- 9 points.
    results = [True] * 70 + [False] * 30
    low, high = bootstrap_ci(results, n_resamples=2000, seed=0)
    assert 0.12 < (high - low) < 0.24


def test_ci_is_reproducible():
    results = [True] * 70 + [False] * 30
    assert bootstrap_ci(results, seed=42) == bootstrap_ci(results, seed=42)


def test_ci_default_is_reproducible():
    # Calling with no seed must still give the same answer every run.
    # (Checks 10 calls, because two random runs can match by luck.)
    results = [True] * 70 + [False] * 30
    runs = {bootstrap_ci(results) for _ in range(10)}
    assert len(runs) == 1


def test_ci_all_correct():
    assert bootstrap_ci([True] * 50, seed=0) == (1.0, 1.0)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
