#!/usr/bin/env python3
"""
Benchmark script for batched KV caching performance.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import mlx.core as mx
from model import Transformer

DEFAULT_CONFIG: Dict[str, Any] = {
    "hidden_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 512,
    "rms_norm_eps": 1e-5,
    "vocab_size": 1000,
    "num_hidden_layers": 2,
    "quantization": {"group_size": 64, "bits": 4},
}
DEFAULT_BATCH_SIZES: List[int] = [1, 2, 4, 8]
DEFAULT_SEQ_LEN: int = 32


def run_benchmark(
    config: Optional[Dict[str, Any]] = None,
    batch_sizes: Optional[Sequence[int]] = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    model: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Run the batched prefill throughput benchmark.

    Args:
        config: Model configuration dict. Defaults to ``DEFAULT_CONFIG`` (the
            tiny 2-layer 4-bit quantized config).
        batch_sizes: Iterable of batch sizes to time. Defaults to ``[1, 2, 4, 8]``.
        seq_len: Prompt sequence length for each batch row. Defaults to ``32``.
        model: Optional pre-built model (or stub for tests). When ``None``, a
            fresh :class:`Transformer` is constructed from ``config``.

    Returns:
        List of dicts, one per batch size, each with keys ``batch_size`` (int),
        ``seconds`` (float), and ``tokens_per_sec`` (float).
    """
    cfg = dict(DEFAULT_CONFIG) if config is None else config
    sizes = list(DEFAULT_BATCH_SIZES) if batch_sizes is None else list(batch_sizes)

    if model is None:
        model = Transformer(cfg)
        mx.eval(model.parameters())

    vocab_size = int(cfg.get("vocab_size", DEFAULT_CONFIG["vocab_size"]))
    results: List[Dict[str, Any]] = []

    for bs in sizes:
        inputs = mx.random.randint(0, vocab_size, (bs, seq_len))
        start = time.perf_counter()
        logits, _caches = model(inputs)
        mx.eval(logits)
        elapsed = time.perf_counter() - start
        tokens_per_sec = (bs * seq_len) / elapsed if elapsed > 0 else 0.0
        results.append(
            {
                "batch_size": int(bs),
                "seconds": float(elapsed),
                "tokens_per_sec": float(tokens_per_sec),
            }
        )

    return results


def benchmark_batch_sizes(as_json: bool = False) -> List[Dict[str, Any]]:
    """Run the default benchmark and print either human-readable or JSON output."""
    cfg = dict(DEFAULT_CONFIG)
    results = run_benchmark(cfg, DEFAULT_BATCH_SIZES, DEFAULT_SEQ_LEN)

    if as_json:
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "config": cfg,
            "results": results,
        }
        print(json.dumps(payload, indent=2))
    else:
        print("Batch size benchmark")
        print("=" * 40)
        for row in results:
            print(
                f"Batch {row['batch_size']}: {row['seconds']:.4f}s, "
                f"{row['tokens_per_sec']:.2f} tokens/s"
            )

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark batched KV-cache prefill throughput."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print benchmark results as machine-readable JSON.",
    )
    args = parser.parse_args(argv)
    try:
        benchmark_batch_sizes(as_json=args.json)
    except Exception as exc:
        print(f"Error running benchmark: {exc}", file=sys.stderr)
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
