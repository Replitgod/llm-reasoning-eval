# Direct vs. Chain-of-Thought Evaluation on GSM8K

This repo evaluates **Qwen2.5-3B-Instruct** on the first 300 test questions of GSM8K, comparing direct answers against step-by-step reasoning.

## Getting started

To set up the environment, run:

```bash
git clone https://github.com/Replitgod/llm-reasoning-eval.git
cd llm-reasoning-eval
pip install -r requirements.txt
```

## Verify scoring

To run the unit tests for answer extraction and scoring:

```bash
python tests/test_metrics.py
```

## Run evaluations

To run the main comparison (direct vs. CoT on 300 questions, batch size 8):

```bash
python src/evaluate.py --mode both --n 300 --batch-size 8
```

Outputs are written to `results/summary.json`, `results/direct_outputs.json` and `results/cot_outputs.json`.

To test batch-size throughput and reproducibility (e.g. batch size 32 on 64 questions):

```bash
python src/evaluate.py --mode cot --n 64 --batch-size 32 --out results/bs32
```

To change the prompt wording or token caps, edit `src/prompts.py`.

## Results summary

Evaluated on a single T4 GPU (fp16, greedy decoding, batch size 8):

| Mode | Accuracy | Avg tokens | Runtime |
|---|---|---|---|
| Direct prompting | 17.0% | 7.4 | 30 s |
| Chain-of-thought | 86.0% | 315.6 | 928 s |

All 42 CoT error labels and notes are saved in [`results/error_analysis.md`](results/error_analysis.md).
