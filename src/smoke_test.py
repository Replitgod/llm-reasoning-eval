"""Smoke test: load Qwen2.5-3B-Instruct on a Colab T4 and answer ONE GSM8K problem.

Goal: confirm the GPU, model, dataset, chat template, and answer parsing all work
before writing the full batched evaluation.

Run from the repo root:
    python src/smoke_test.py
"""

import re
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MAX_NEW_TOKENS = 512


def extract_gold(answer_text: str) -> float:
    """GSM8K reference answers end with '#### <number>'."""
    return float(answer_text.split("####")[-1].strip().replace(",", ""))


def extract_pred(text: str) -> float | None:
    """Take the LAST number in the model's output as its final answer."""
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    return float(nums[-1].replace(",", ""))


def main() -> None:
    # 1. GPU check
    assert torch.cuda.is_available(), (
        "No GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then rerun."
    )
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 2. Load tokenizer + model in fp16
    # (On an old transformers version, change dtype= to torch_dtype=)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to("cuda")
    model.eval()
    print(f"Model weights on GPU: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # 3. Load one test problem
    ds = load_dataset("openai/gsm8k", "main", split="test")
    print(f"GSM8K test set size: {len(ds)}")
    example = ds[0]

    # 4. Build a chain-of-thought prompt using the model's chat template
    user_msg = (
        example["question"]
        + "\n\nLet's think step by step. End with the final answer as a single number."
    )
    messages = [{"role": "user", "content": user_msg}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    # 5. Generate (greedy decoding = reproducible results)
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    elapsed = time.time() - start

    # 6. Decode only the NEW tokens (not the prompt)
    prompt_len = inputs["input_ids"].shape[1]
    new_ids = output_ids[0, prompt_len:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True)

    # 7. Score it
    gold = extract_gold(example["answer"])
    pred = extract_pred(response)
    correct = pred is not None and abs(pred - gold) < 1e-6

    print("\n=== QUESTION ===\n" + example["question"])
    print("\n=== MODEL OUTPUT ===\n" + response)
    print("\n=== RESULT ===")
    print(f"Gold: {gold} | Predicted: {pred} | Correct: {correct}")
    print(f"Generated {len(new_ids)} tokens in {elapsed:.1f}s "
          f"({len(new_ids) / elapsed:.1f} tok/s)")
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
