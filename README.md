# mlx-batched-kv-cache

Exploration of the implementation of Batched KV Caching using Apple's MLX framework.

## Overview

This project implements a transformer model with batched key-value caching for efficient autoregressive text generation on Apple Silicon using MLX. The implementation includes quantized linear layers, RoPE positional embeddings, and incremental KV cache management.

## Features

- Batched KV cache for efficient generation
- Quantized linear layers via `mlx.nn.QuantizedLinear`
- RoPE positional embeddings
- Streaming text generation with `generate_stream` and multi-prompt generation with `batched_generate` / `--batch`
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

`requirements.txt` intentionally keeps loose `>=` ranges so users receive
compatible newer releases. The validated floor matches the exact pins in
[`requirements-ci.txt`](requirements-ci.txt) (`mlx` 0.32.4, `transformers`
5.20.0, `safetensors` 0.8.0, `numpy` 2.5.4, and `pytest` 9.1.1), which CI
installs to gate the test suite.

## Quick Start

```python
from generate import load_model, generate_stream

model, tokenizer, config = load_model("./models/Mistral-7B-Instruct-v0.2-mlx")

prompt = "The future of AI is"
for text_delta in generate_stream(model, tokenizer, prompt, max_new_tokens=100):
    print(text_delta, end="", flush=True)
```

Command line (single prompt or batch file):

```bash
python generate.py --model-path ./models/Mistral-7B-Instruct-v0.2-mlx \
  --prompt "Explain batched KV caching" \
  --max-tokens 200

# Batch mode: UTF-8 file (BOM stripped), one prompt per line, blank lines ignored
python generate.py --model-path ./models/Mistral-7B-Instruct-v0.2-mlx \
  --batch prompts.txt \
  --max-tokens 200
```

### Writing Batch Output (`--batch` + `--output`)

Pass `--output <file>` with `--batch` to save the batch results to disk while keeping the usual per-prompt stdout output (`--- N: <prompt> ---` headers followed by each completion). Choose the format with `--output-format markdown|jsonl` (default: `markdown`). Missing parent directories are created automatically, and a confirmation line with the row count and byte count is printed when writing finishes. Using `--output` without `--batch` exits with status `1` and an error on stderr.

```bash
# Write a Markdown transcript (default)
python generate.py --model-path ./models/Mistral-7B-Instruct-v0.2-mlx \
  --batch prompts.txt \
  --output out/transcript.md

# Write one JSON object per line (JSONL)
python generate.py --model-path ./models/Mistral-7B-Instruct-v0.2-mlx \
  --batch prompts.txt \
  --output out/results.jsonl \
  --output-format jsonl
```

Example Markdown output (`--output-format markdown`):

```markdown
## Explain KV caching

  KV caching stores past key and value tensors so each decode step avoids recomputing the prefix.

## (bad prompt)

  (error) Prompt is empty after encoding.
```

Example JSONL output (`--output-format jsonl`):

```jsonl
{"prompt": "Explain KV caching", "text": "KV caching stores past key and value tensors so each decode step avoids recomputing the prefix.", "error": null}
{"prompt": "(bad prompt)", "text": "", "error": "Prompt is empty after encoding."}
```

## Project Structure

- `model.py` - Transformer architecture with KV caching
- `generate.py` - Model loading and text generation
- `weights.py` - Checkpoint weight resolution (single-file + sharded) and shard merging
- `list_weights.py` - Utility to inspect safetensors weights
- `tests/` - Unit tests (pytest)
- `benchmark.py` - Quick batch-size throughput benchmark

## Inspecting Weights (`list_weights.py`)

`list_weights.py` prints the sorted tensor names stored in a `.safetensors`
checkpoint file. When no path is passed, the default path
(`models/Mistral-7B-Instruct-v0.2-mlx/weights.safetensors`) is resolved
relative to the script's own directory rather than the current working
directory, so invoking `list_weights.py` from any CWD works consistently:

```bash
# Default path (<repo>/models/Mistral-7B-Instruct-v0.2-mlx/weights.safetensors)
python list_weights.py

# Works identically from any working directory
cd /tmp && python /path/to/mlx-batched-kv-cache/list_weights.py

# Explicit weights file path
python list_weights.py path/to/weights.safetensors
```

Expected stdout format (when using the default path, `Reading keys from:`
prints the resolved absolute path):

```text
Reading keys from: /path/to/mlx-batched-kv-cache/models/Mistral-7B-Instruct-v0.2-mlx/weights.safetensors

--- Keys found in weights.safetensors ---
model.embed_tokens.weight
model.layers.0.self_attn.q_proj.weight
--- End of keys ---
```

If the file contains no tensors, `(No keys found)` is printed between the header
and footer lines.

Exit codes:

- `0` — keys were read and listed successfully.
- `1` — failure; prints `Error: Weights file not found at <weights_path>` to
  stderr when the file is missing, or `Error reading safetensors file: <error>`
  to stderr on corrupt/unreadable files.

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

# Machine-readable JSON (includes generated_at ISO-8601 UTC timestamp, config, and results)
python benchmark.py --json
```

You can also invoke it programmatically by importing `run_benchmark`:

```python
from benchmark import DEFAULT_CONFIG, run_benchmark

results = run_benchmark(DEFAULT_CONFIG, batch_sizes=[1, 2, 4, 8], seq_len=32)
# [{"batch_size": 1, "seconds": ..., "tokens_per_sec": ...}, ...]
```

Each row reports wall-clock prefill time (`seconds`) for a `(batch_size, seq_len)`
forward pass and the corresponding throughput (`tokens_per_sec = batch_size * seq_len / seconds`).

Expected human-readable stdout (`python benchmark.py`):

```text
Batch size benchmark
========================================
Batch 1: 0.1000s, 320.00 tokens/s
Batch 2: 0.1500s, 426.67 tokens/s
Batch 4: 0.2400s, 533.33 tokens/s
Batch 8: 0.4100s, 624.39 tokens/s
```

Expected JSON stdout (`python benchmark.py --json`):

```json
{
  "generated_at": "2026-01-01T00:00:00+00:00",
  "config": {
    "hidden_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 512,
    "rms_norm_eps": 1e-05,
    "vocab_size": 1000,
    "num_hidden_layers": 2,
    "quantization": { "group_size": 64, "bits": 4 }
  },
  "results": [
    { "batch_size": 1, "seconds": 0.1, "tokens_per_sec": 320.0 },
    { "batch_size": 2, "seconds": 0.15, "tokens_per_sec": 426.67 }
  ]
}
```

JSON payload fields:

- `generated_at` — ISO-8601 UTC timestamp when the output was emitted.
- `config` — model configuration dictionary used for the run (`DEFAULT_CONFIG`).
- `results` — list of `{batch_size, seconds, tokens_per_sec}` objects, one per
  benchmarked batch size.

Exit codes:

- `0` — benchmark completed and printed results successfully.
- `1` — benchmark failed; prints `Error running benchmark: <error>` to stderr
  with no partial output on stdout.
- `2` — invalid CLI arguments (standard `argparse` usage error).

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

### `batched_generate(model, tokenizer, prompts, max_new_tokens, temperature=0.0, verbose=False)`

Generates a `List[str]` of completions for a non-empty list of prompt strings.
Blank or whitespace-only entries are dropped; an empty list (or all-blank list)
raises `ValueError`. Each prompt runs through `generate_stream` with its own
per-row KV cache so rows never share or contaminate cache state.

From the CLI, pass `--batch <file>` instead of `--prompt` (exactly one of
`--prompt` or `--batch` is required). The batch file is read as UTF-8 with any
leading BOM stripped, one prompt per line with blank lines ignored. Each result
is printed under a `--- N: <prompt> ---` header; per-row errors are logged to
stderr and printed as `(error)` without aborting the rest of the batch. Add
`--output <file>` (and optionally `--output-format markdown|jsonl`) to also save
the collected rows to disk.

### `dump_batch_output(rows, path, format="markdown")`

Pure helper (no model or MLX calls) that writes batch result dicts
(`{"prompt": ..., "text": ..., "error": ...}`, with `"error"` optional) to
`path` in `"markdown"` or `"jsonl"` format, creating parent directories if
missing and returning the UTF-8 byte count written.

## Limitations

- **Batched decode vs. shared-batched prefill:** `batched_generate` (and CLI `--batch`) currently loops the single-prompt `generate_stream` per row. This guarantees correctness and independent per-row KV caches, but gives no shared-batched-prefill performance win. Shared-batched prefill with per-row left-padding masks and per-row RoPE offsets is the research goal and is not yet implemented (even though `Transformer.__call__` and its KV cache already support `(B, T)` inputs).
- Requires MLX-compatible models

## License

MIT
