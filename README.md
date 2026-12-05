# mlx-batched-kv-cache

Exploration of the implementation of Batched KV Caching using Apple's MLX framework.

## Overview

This project implements a transformer model with batched key-value caching for efficient autoregressive text generation on Apple Silicon using MLX. The implementation includes quantized linear layers, RoPE positional embeddings, and incremental KV cache management.

## Features

- Batched KV cache for efficient generation
- Quantized linear layers via `mlx.nn.QuantizedLinear`
- RoPE positional embeddings
- Streaming text generation with `generate_stream`
- Support for Mistral-compatible models

## Requirements

- Apple Silicon Mac (Metal) for fast inference, **or** Linux via the MLX CPU backend (`pip install mlx mlx-cpu` — slow generation, correct maths; sufficient for running the test suite)
- Python 3.10+
- MLX (`mlx`, plus `mlx-cpu` on Linux)
- transformers
- safetensors
- numpy

## Installation

```bash
pip install -r requirements.txt
```

MLX installation:

```bash
pip install mlx
```

## Quick Start

```python
from generate import load_model, generate_stream

model, tokenizer, config = load_model("./models/Mistral-7B-Instruct-v0.2-mlx")

prompt = "The future of AI is"
for text_delta in generate_stream(model, tokenizer, prompt, max_new_tokens=100):
    print(text_delta, end="", flush=True)
```

Command line:

```bash
python generate.py --model-path ./models/Mistral-7B-Instruct-v0.2-mlx \
  --prompt "Explain batched KV caching" \
  --max-tokens 200
```

## Project Structure

- `model.py` - Transformer architecture with KV caching
- `generate.py` - Model loading and text generation
- `weights.py` - Checkpoint weight resolution (single-file + sharded) and shard merging
- `list_weights.py` - Utility to inspect safetensors weights
- `tests/` - Unit tests (pytest)
- `benchmark.py` - Quick batch-size throughput benchmark

## Testing

Run the test suite on macOS (Apple Silicon / Metal):

```bash
pip install -r requirements.txt pytest
pytest -q
```

Or on Linux using the MLX CPU backend:

```bash
# Linux (CPU backend — suite only; generation is slow but correct)
python -m venv .venv
.venv/bin/pip install mlx==0.32.4 mlx-cpu==0.32.4 -r requirements-ci.txt
.venv/bin/pytest -q
```

CI runs three jobs: `test` on macOS ARM / Metal, `test-linux` on Ubuntu CPU, and
`lint` (`ruff`) on Ubuntu.

The suite covers the causal mask (plain and chunked-prefill variants),
GQA broadcast vs. repeat reference, KV-cache equivalence with a full
forward pass, weight-key normalization, prefill→decode token
extraction, and a structural smoke test for `benchmark.py` — without
needing a downloaded model.

## Benchmark

`benchmark.py` measures batched prefill throughput on a tiny synthetic 2-layer,
4-bit quantized `Transformer` (no downloaded checkpoint required):

```bash
# Human-readable table (batch sizes 1, 2, 4, 8; seq_len=32)
python benchmark.py

# Machine-readable JSON (includes generated_at ISO timestamp, config, and results)
python benchmark.py --json
```

You can also invoke it programmatically:

```python
from benchmark import DEFAULT_CONFIG, run_benchmark

results = run_benchmark(DEFAULT_CONFIG, batch_sizes=[1, 2, 4, 8], seq_len=32)
# [{"batch_size": 1, "seconds": ..., "tokens_per_sec": ...}, ...]
```

Each row reports wall-clock prefill time (`seconds`) for a `(batch_size, seq_len)`
forward pass and the corresponding throughput (`tokens_per_sec = batch_size * seq_len / seconds`).

> **Note:** Throughput numbers depend heavily on hardware and MLX backend
> (Apple Silicon Metal vs. Linux CPU) and are **not** a performance gate. CI
> runs only a structural smoke test (`tests/test_benchmark.py`) to verify that
> the benchmark remains importable and produces well-formed output.

## API Reference

### `Transformer`

Main model class. See `model.py` for architecture details.

`__call__` supports three usage patterns:

- **Full prefill** — pass the whole prompt with no cache: a causal mask is
  applied automatically.
- **Single-token decode** — pass a `(B, 1)` token with `past_kv_caches` from
  a previous call: O(1) per step, no mask needed.
- **Chunked prefill** — pass a multi-token chunk `(B, T)` together with
  `past_kv_caches` from an earlier chunk (added for issue #13). A
  `(1, 1, T, T + past_len)` mask is built automatically, so the chunk is
  causal within itself while freely attending to the cached prefix. This is
  how to stream long prompts in fixed-size pieces through the public API:

  ```python
  # Fill the cache with the first chunk.
  _, caches = model(chunk_1)
  # Continue with the next chunk — causally correct, no manual mask needed.
  logits, caches = model(chunk_2, past_kv_caches=caches)
  ```

### `make_causal_mask(seq_len)` / `make_causal_mask_with_prefix(new_len, past_len)`

Build `(1, 1, T, T)` and `(1, 1, T, T + past_len)` attention masks
respectively (see `model.py`); the latter exists for chunked prefill.

### `load_model(model_path, verbose=False)`

Loads MLX model, tokenizer, and config. Silent by default; pass `verbose=True`
(or `--verbose` on the CLI) to print loading progress and timing details. Weight
keys with a leading `model.` prefix (HF-style checkpoints) are normalized
automatically; inner occurrences of `model.` in a key are preserved.

Accepts either layout:

- **Single file** — `weights.safetensors` (fast path).
- **Sharded** — `weights.safetensors.index.json` plus
  `weights-XXXXX-of-YYYYY.safetensors` parts (the HF/MLX layout for models
  beyond a couple of hundred MB). The parts named by the index are loaded
  and merged into one weight dict before the existing
  `normalize_weight_keys` + `model.update` path runs.

Both paths live in `weights.py` (`resolve_weights_paths`,
`merge_weight_dicts`, `load_weights`) and are unit-tested in
`tests/test_weights.py`.

### `generate_stream(model, tokenizer, prompt, max_new_tokens, temperature, verbose=False)`

Yields text deltas token by token. `temperature == 0` is greedy; a value
above 0 samples from `softmax(logits / temperature)`, so a fixed `--seed`
reproduces the whole sequence.

## Limitations

- The forward pass and KV cache are batched (`(B, T)` in, per-layer `(B, num_kv_heads, T, head_dim)` caches), but `generate_stream` is single-prompt only; there is no batched generation wrapper yet
- Requires MLX-compatible models

## License

MIT
