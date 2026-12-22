# llm-reasoning-eval

How helpful is chain-of-thought (CoT) prompting for a small model on school maths problems? This project assesses **Qwen2.5-3B-Instruct** on the first 300 problems of the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test set. Responses are made both with and without CoT, and all CoT errors are manually analysed to understand where the model goes wrong.

## Results

| Mode | Accuracy | 95% CI | Average tokens generated | Reached token limit | Runtime | Peak GPU memory |
|---|---|---|---|---|---|---|
| Direct | **17.0%** | 12.7–21.7% | 7.4 | 0 / 300 | 30 s | 6.47 GB |
| CoT | **86.0%** | 82.0–90.0% | 315.6 | 14 / 300 | 928 s | 6.52 GB |

*Using one Tesla T4 (Google Colab), fp16 precision and greedy decoding. Batch size was 8. Confidence intervals were obtained using 1,000 bootstrap samples (with fixed seed).*

**Key findings**

- **CoT improves performance by 69 percentage points**, and the confidence intervals are well separated, so this is not due to random variation.
- **Around 43 times more tokens are generated using CoT** (315.6) than with direct prompting (7.4) per problem. Runtime is also around 31 times longer for CoT.
- **As desired, all directly prompted responses provided answers** and did not reach the 32-token maximum. Thus the comparison reflects the model with and without reasoning, not a formatting failure.

## Error analysis: how CoT fails

All 42 CoT errors were labelled according to the first error in each response. The first 10 were labelled manually. For the remaining responses, AI helped to produce initial labels, which were then verified manually against each response. Labelling criteria and all labels (together with comments) can be found in [`results/error_analysis.md`](results/error_analysis.md).

| Category | Count | Share | What it means |
|---|---|---|---|
| Wrong setup | 18 | 43% | Correctly identifies information but combines it incorrectly |
| Misread | 15 | 36% | States a fact about the problem that the problem doesn't say or contradicts |
| On track (truncated) | 4 | 10% | All steps are correct, but the response was truncated at 512 tokens before giving an answer |
| Arithmetic error | 2 | 5% | Correctly identifies information but performs incorrect arithmetic |
| Interpretation | 2 | 5% | Provides an answer based on a different interpretation of an ambiguous question |
| Bad gold label | 1 | 2% | The "correct" answer in GSM8K is incorrect |
| Scorer error | 0 | 0% | My method of extracting answers misinterpreted a correct answer |

**What stands out**

- **The model struggles to comprehend problems.** 33 out of 42 (79%) errors result from either misreading or incorrectly setting up problems. Just 2 errors were due to arithmetic.
- **Around a quarter (10/42) of errors involve self-contradictory responses.** The model correctly identifies some information but then provides maths that conflicts with it. For example, in problem 249 it mentions that "she ate 13 cookies on Tuesday" and then divides 13 by 5 to get 2.6 cookies.
- **Some errors resulted from reaching the 512-token limit.** 14 responses hit the limit; 11 of them were errors. 4 of those 11 were "on track" and so would likely be resolved by increasing the token limit.

**Three examples**

| # | Category | What happened |
|---|---|---|
| 102 | Misread | Claims that John drinks water with dinner at the weekend. However, the problem states that he has soda with dinner. |
| 249 | Wrong setup (self-contradictory) | Mentions that "she ate 13 cookies on Tuesday" and then divides 13 by 5 to obtain 2.6 cookies. |
| 119 | Bad gold label | The model correctly interprets "30% higher than Lylah's" (Lylah = 40,000 / 1.3). However, GSM8K interprets Lylah as being 70% of Adrien, and considers this to be correct. |

## Batch size: speed and reproducibility

CoT responses for the first 64 problems were produced for three different batch sizes:

| Batch size | Runtime | Speed-up | Tokens/s | Peak GPU memory | Accuracy |
|---|---|---|---|---|---|
| 8 | 233.6 s | 1.0× | 88 tok/s | 6.51 GB | 82.8% |
| 16 | 129.6 s | 1.8× | 158 tok/s | 6.75 GB | 82.8% |
| 32 | 68.8 s | 3.4× | 298 tok/s | 7.20 GB | 82.8% |

- **Larger batches incur little extra cost.** Batch 32 is 3.4 times faster and uses just 0.7 GB more memory.
- **Changing batch size altered 9–12 of 64 responses, even with greedy decoding,** due to differing fp16 rounding when padding was applied. However, overall accuracy was unaffected, as one response changed from incorrect to correct (#21) and another from correct to incorrect (#30).
- **With a given batch size, identical responses were reproduced.** Re-running with batch size 8 produced exactly the same 64 responses as the original run. All results state which batch size was used.

## Method

- **Model:** `Qwen/Qwen2.5-3B-Instruct` (fp16) with greedy decoding (`do_sample=False`). No system message was provided, so the model's default system message was used.
- **Data:** the first 300 problems from the `main` GSM8K test set were used in all runs.
- **Prompts** ([`src/prompts.py`](src/prompts.py)): both prompt types end with the same format instruction. They differ only in the instruction about whether to show reasoning steps:
  - Direct: `Answer immediately. Do not show any working or explanation. Put your final answer in \boxed{}.` (max 32 new tokens)
  - CoT: `Think step by step, showing your reasoning before giving the answer. Put your final answer in \boxed{}.` (max 512 new tokens)
- **Scoring** ([`src/metrics.py`](src/metrics.py)): the model's answer is taken as the number in the final `\boxed{}`, or the last number if there are no boxes. Numbers formatted with LaTeX thousand-separators (e.g. `1{,}250`) are recognised. An answer is deemed correct if it matches the reference answer in GSM8K. There are 20 tests to verify the scoring process.

## Reproduce

On a machine with a GPU (such as Google Colab with a T4):

```bash
git clone https://github.com/Replitgod/llm-reasoning-eval.git
cd llm-reasoning-eval
pip install -r requirements.txt
python tests/test_metrics.py                                # 20/20 should pass
python src/evaluate.py --mode both --n 300 --batch-size 8   # main results
python src/evaluate.py --mode cot --n 64 --batch-size 32 --out results/bs32
```

All responses and scores are saved to `results/<mode>_outputs.json`, with a summary in `results/summary.json`.

## Repo layout

```
src/
  evaluate.py      batched evaluation loop
  prompts.py       direct and CoT prompt templates
  metrics.py       answer extraction, accuracy, bootstrap CI
  smoke_test.py    one-problem GPU check
tests/
  test_metrics.py  20 unit tests for scoring
results/
  summary.json, cot_outputs.json, direct_outputs.json   main run
  error_analysis.md                                      labels for all 42 CoT failures
  bs8/, bs16/, bs32/                                     batch-size experiment
```

## Limitations

- **300 of 1,319 test problems.** The confidence intervals reflect this sample size.
- **One model and one prompt wording per mode.** Other phrasings, such as "Let's think step by step", could give different numbers.
- **Greedy decoding only.** No sampling or self-consistency.
- **Possible contamination.** Qwen2.5 may have seen GSM8K or similar data during training, so the absolute accuracy may be inflated. The direct vs. CoT comparison is less affected.
- **Scoring edge cases.** If the model writes a fraction as its answer (e.g. ½ in LaTeX), the scorer reads only the last number, so ½ is scored as 2. Similarly, `.50` is read as 50. GSM8K answers are whole numbers, and none of the 42 errors were scorer errors.
- **The error labels are a judgement call.** They were checked by one person, and some cases sit on the line between categories. The labelling criteria are written out in `results/error_analysis.md` so others can check them.
