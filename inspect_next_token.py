"""Inspect the next-token probabilities of a causal language model.

This is intentionally written as a learning script.

Run:
    python inspect_next_token.py --prompt "The cat sat on the"

What happens:
    text -> tokenizer -> token IDs -> model logits -> softmax probabilities
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def choose_device():
    """Pick the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model_and_tokenizer(model_name, device):
    """Load tokenizer and model from Hugging Face."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Keep the model's saved dtype when possible.
    #
    # This matters a lot for local models. A 7B model saved in bf16/fp16 may be
    # ~15GB, but forcing it to float32 can roughly double memory usage.
    dtype = torch.float16 if device in {"cuda", "mps"} else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )

    model.to(device)
    model.eval()
    return tokenizer, model


def print_input_tokens(tokenizer, input_ids):
    """Show how the tokenizer converted text into token IDs."""
    print("\nINPUT TOKENS")
    print("-" * 80)

    ids = input_ids[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)

    for position, (token_id, token_text) in enumerate(zip(ids, tokens)):
        decoded = tokenizer.decode([token_id])
        print(
            f"position={position:>3}  "
            f"id={token_id:>8}  "
            f"token={ascii(token_text):<18}  "
            f"decoded={ascii(decoded)}"
        )


def top_token_probabilities(tokenizer, logits, top_k):
    """Convert the last-position logits into top-k next-token probabilities."""
    next_token_logits = logits[0, -1, :]
    probs = torch.softmax(next_token_logits, dim=-1)
    top_probs, top_ids = torch.topk(probs, k=top_k)

    rows = []
    for rank, (prob, token_id) in enumerate(zip(top_probs, top_ids), start=1):
        token_id_int = token_id.item()
        rows.append(
            {
                "rank": rank,
                "token_id": token_id_int,
                "token": tokenizer.convert_ids_to_tokens([token_id_int])[0],
                "decoded": tokenizer.decode([token_id_int]),
                "probability": prob.item(),
                "logit": next_token_logits[token_id_int].item(),
            }
        )

    return rows


def print_top_rows(rows, title):
    """Pretty-print top token probabilities."""
    print(f"\n{title}")
    print("-" * 80)
    print(f"{'rank':>4}  {'token_id':>8}  {'prob':>10}  {'logit':>10}  token")
    print("-" * 80)

    for row in rows:
        print(
            f"{row['rank']:>4}  "
            f"{row['token_id']:>8}  "
            f"{row['probability']:>10.6f}  "
            f"{row['logit']:>10.4f}  "
            f"{ascii(row['decoded'])}"
        )


def inspect_one_step(tokenizer, model, prompt, device, top_k):
    """Run one forward pass and inspect the next token distribution."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    print_input_tokens(tokenizer, input_ids)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits

    print("\nMODEL OUTPUT")
    print("-" * 80)
    print(f"logits shape: {tuple(logits.shape)}")
    print(
        "Meaning: "
        "(batch_size, sequence_length, vocabulary_size). "
        "For the next token, we inspect logits[0, -1, :]."
    )

    rows = top_token_probabilities(tokenizer, logits, top_k)
    print_top_rows(rows, "TOP NEXT-TOKEN PROBABILITIES")

    return rows


def generate_step_by_step(tokenizer, model, prompt, device, top_k, steps):
    """Generate tokens greedily and print probabilities at every step."""
    current_text = prompt

    print("\nSTEP-BY-STEP GREEDY GENERATION")
    print("=" * 80)

    for step in range(1, steps + 1):
        inputs = tokenizer(current_text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        rows = top_token_probabilities(tokenizer, outputs.logits, top_k)
        best = rows[0]

        print(f"\nStep {step}")
        print(f"Current text: {ascii(current_text)}")
        print_top_rows(rows, "Top choices")

        current_text += best["decoded"]
        print(f"Chosen greedily: {ascii(best['decoded'])}")

    print("\nFINAL TEXT")
    print("-" * 80)
    print(ascii(current_text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="The cat sat on the")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()

    device = choose_device()
    print(f"Using device: {device}")
    print(f"Loading model: {args.model}")

    tokenizer, model = load_model_and_tokenizer(args.model, device)

    inspect_one_step(
        tokenizer=tokenizer,
        model=model,
        prompt=args.prompt,
        device=device,
        top_k=args.top_k,
    )

    if args.steps > 0:
        generate_step_by_step(
            tokenizer=tokenizer,
            model=model,
            prompt=args.prompt,
            device=device,
            top_k=args.top_k,
            steps=args.steps,
        )


if __name__ == "__main__":
    main()
