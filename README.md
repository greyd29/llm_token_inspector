# LLM Token Inspector

This project lets us "interfere" with a language model and inspect what it
does to text.

The main idea:

```text
text
-> tokenizer
-> token IDs
-> model
-> logits
-> softmax
-> top next-token probabilities
```

The model does **not** directly output words. It outputs one score for every
token in the vocabulary. Those raw scores are called `logits`.

We convert logits into probabilities with softmax.

## Install

From this folder:

```bash
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install a CUDA build of PyTorch from:

https://pytorch.org/get-started/locally/

## Run

```bash
python inspect_next_token.py --prompt "The cat sat on the"
```

The default model is intentionally small:

```text
HuggingFaceTB/SmolLM2-135M-Instruct
```

You can pass another causal language model:

```bash
python inspect_next_token.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --prompt "The cat sat on the"
```

For gated LLaMA models, you need Hugging Face access and login:

```bash
huggingface-cli login
```

## What to look for

The script prints:

1. The text tokens.
2. The integer token IDs.
3. The model's logits shape.
4. The top probable next tokens.
5. Optional multi-step generation, showing probabilities at each step.

