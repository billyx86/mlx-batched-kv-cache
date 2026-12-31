"""
Smoke tests for benchmark.py (#28).

Verifies that the benchmark is importable, produces well-formed structured
results (both with an injected stub model and with a tiny real Transformer),
and supports human-readable and --json CLI output. These tests gate script
health only — throughput numbers are machine-dependent and are not asserted.
"""
from datetime import datetime
import json
import subprocess
import sys

import mlx.core as mx
import pytest

import benchmark
from benchmark import DEFAULT_CONFIG, run_benchmark


class _StubBenchmarkModel:
    """Fast deterministic model stub for structural benchmark tests."""

    def __init__(self, vocab_size: int = 32):
        self.vocab_size = vocab_size
        self.seen_shapes = []

    def __call__(self, inputs: mx.array, past_kv_caches=None):
        batch, seq_len = inputs.shape
        self.seen_shapes.append((batch, seq_len))
        logits = mx.zeros((batch, seq_len, self.vocab_size))
        return logits, [mx.zeros((batch, 1, seq_len, 1))]


class TestRunBenchmark:
    def test_returns_expected_schema_with_injected_model(self):
        cfg = dict(DEFAULT_CONFIG, vocab_size=32)
        stub = _StubBenchmarkModel(vocab_size=32)

        results = run_benchmark(cfg, batch_sizes=[1, 2, 4], seq_len=8, model=stub)

        assert stub.seen_shapes == [(1, 8), (2, 8), (4, 8)]
        assert len(results) == 3
        for row, expected_bs in zip(results, [1, 2, 4]):
            assert set(row.keys()) == {"batch_size", "seconds", "tokens_per_sec"}
            assert row["batch_size"] == expected_bs
            assert isinstance(row["batch_size"], int)
            assert isinstance(row["seconds"], float)
            assert isinstance(row["tokens_per_sec"], float)
            assert row["seconds"] >= 0.0
            assert row["tokens_per_sec"] >= 0.0

    def test_runs_with_real_tiny_transformer(self):
        tiny_cfg = {
            "hidden_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 256,
            "rms_norm_eps": 1e-5,
            "vocab_size": 128,
            "num_hidden_layers": 1,
            "quantization": {"group_size": 64, "bits": 4},
        }
        results = run_benchmark(tiny_cfg, batch_sizes=[1, 2], seq_len=8)

        assert [r["batch_size"] for r in results] == [1, 2]
        assert all(r["seconds"] >= 0.0 for r in results)
        assert all(r["tokens_per_sec"] >= 0.0 for r in results)


class TestBenchmarkCLI:
    def test_human_readable_output(self, monkeypatch, capsys):
        fake_rows = [
            {"batch_size": 1, "seconds": 0.1, "tokens_per_sec": 320.0},
            {"batch_size": 2, "seconds": 0.15, "tokens_per_sec": 426.67},
        ]
        monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **kw: fake_rows)

        benchmark.main([])
        out = capsys.readouterr().out

        assert "Batch size benchmark" in out
        assert "Batch 1: 0.1000s, 320.00 tokens/s" in out
        assert "Batch 2: 0.1500s, 426.67 tokens/s" in out

    def test_json_output_schema(self, monkeypatch, capsys):
        fake_rows = [
            {"batch_size": 1, "seconds": 0.05, "tokens_per_sec": 640.0},
        ]
        monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **kw: fake_rows)

        benchmark.main(["--json"])
        payload = json.loads(capsys.readouterr().out)

        assert "generated_at" in payload
        # ISO-8601 timestamp must parse cleanly.
        datetime.fromisoformat(payload["generated_at"])
        assert payload["config"] == DEFAULT_CONFIG
        assert payload["results"] == fake_rows

    def test_cli_help_lists_json_flag(self):
        proc = subprocess.run(
            [sys.executable, "benchmark.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "--json" in proc.stdout

    def test_exit_code_zero_on_human_success(self, monkeypatch, capsys):
        fake_rows = [
            {"batch_size": 1, "seconds": 0.1, "tokens_per_sec": 320.0},
        ]
        monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **kw: fake_rows)

        rc = benchmark.main([])
        captured = capsys.readouterr()

        assert rc == 0
        assert captured.err == ""
        assert "Batch 1: 0.1000s, 320.00 tokens/s" in captured.out

    def test_exit_code_zero_on_json_success(self, monkeypatch, capsys):
        fake_rows = [
            {"batch_size": 1, "seconds": 0.05, "tokens_per_sec": 640.0},
        ]
        monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **kw: fake_rows)

        rc = benchmark.main(["--json"])
        captured = capsys.readouterr()

        assert rc == 0
        assert captured.err == ""
        payload = json.loads(captured.out)
        assert payload["results"] == fake_rows

    def test_exit_code_one_with_stderr_on_benchmark_failure_human(
        self, monkeypatch, capsys
    ):
        def _boom(*args, **kwargs):
            raise RuntimeError("synthetic benchmark failure")

        monkeypatch.setattr(benchmark, "run_benchmark", _boom)

        with pytest.raises(SystemExit) as exc:
            benchmark.main([])

        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "synthetic benchmark failure" in captured.err

    def test_exit_code_one_with_stderr_on_benchmark_failure_json(
        self, monkeypatch, capsys
    ):
        def _boom(*args, **kwargs):
            raise RuntimeError("json benchmark failure")

        monkeypatch.setattr(benchmark, "run_benchmark", _boom)

        with pytest.raises(SystemExit) as exc:
            benchmark.main(["--json"])

        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "json benchmark failure" in captured.err

    def test_bad_cli_arg_preserves_argparse_exit_code_two(self, capsys):
        with pytest.raises(SystemExit) as exc:
            benchmark.main(["--not-a-valid-flag"])

        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err != ""
