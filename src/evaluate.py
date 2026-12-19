"""Batched GSM8K evaluation: direct answer vs. chain-of-thought prompting.

Run from the repo root on a GPU (e.g. Colab T4):
    python src/evaluate.py --mode both --n 300 --batch-size 8

Writes to results/:
    <mode>_outputs.json   every question, model response, and score
    summary.json          accuracy, 95% CI, runtime, and GPU memory per mode
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import accuracy, bootstrap_ci, extract_gold, extract_pred, is_correct
from prompts import MAX_NEW_TOKENS, build_messages

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Batched generation needs LEFT padding: every prompt in the batch must end
    # at the same position, so the model's new tokens all start in the same column.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # (On an old transformers version, change dtype= to torch_dtype=)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to("cuda")
    model.eval()
    return tokenizer, model


def generate_batch(tokenizer, model, questions, mode):
    """Run one batch. Returns (response texts, number of tokens generated for each)."""
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(q, mode), tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS[mode],
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Keep only the new tokens. Left padding means every prompt ends at the same column.
    new_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    texts = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
    # Sequences that finish early get padded; don't count padding as generated tokens.
    lengths = (new_ids != tokenizer.pad_token_id).sum(dim=1).tolist()
    return texts, lengths


def run_mode(tokenizer, model, ds, mode, batch_size):
    records = []
    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    for i in range(0, len(ds), batch_size):
        batch = ds[i : i + batch_size]  # a dict of lists: batch["question"], batch["answer"]
        texts, lengths = generate_batch(tokenizer, model, batch["question"], mode)

        for j, (question, gold_text, response, n_tokens) in enumerate(
            zip(batch["question"], batch["answer"], texts, lengths)
        ):
            gold = extract_gold(gold_text)
            pred = extract_pred(response)
            correct = is_correct(pred, gold)

            records.append({
                "idx": i + j,
                "question": question,
                "gold": gold,
                "response": response,
                "pred": pred,
                "correct": correct,
                "n_tokens": n_tokens,
                # Hit the token limit = the model was cut off mid-answer
                "hit_limit": n_tokens >= MAX_NEW_TOKENS[mode],
            })

        print(f"[{mode}] {min(i + batch_size, len(ds))}/{len(ds)} done", flush=True)

    elapsed = time.time() - start
    results = [r["correct"] for r in records]
    ci_low, ci_high = bootstrap_ci(results)

    summary = {
        "mode": mode,
        "n": len(records),
        "accuracy": accuracy(results),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "no_answer": sum(r["pred"] is None for r in records),
        "hit_limit": sum(r["hit_limit"] for r in records),
        "avg_tokens": round(sum(r["n_tokens"] for r in records) / len(records), 1),
        "runtime_s": round(elapsed, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    return records, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["direct", "cot", "both"], default="both")
    parser.add_argument("--n", type=int, default=300, help="number of test problems")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "No GPU. In Colab: Runtime > Change runtime type > T4 GPU"
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    tokenizer, model = load_model()
    # The first n problems, so every run uses exactly the same subset
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.n))

    modes = ["direct", "cot"] if args.mode == "both" else [args.mode]
    summaries = []
    for mode in modes:
        records, summary = run_mode(tokenizer, model, ds, mode, args.batch_size)
        summary.update(model=MODEL_ID, batch_size=args.batch_size)
        (out_dir / f"{mode}_outputs.json").write_text(json.dumps(records, indent=2))
        summaries.append(summary)
        print(json.dumps(summary, indent=2))

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"\nSaved results to {out_dir}/")


if __name__ == "__main__":
    main()
