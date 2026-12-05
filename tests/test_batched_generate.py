"""
Unit tests for batched_generate() and CLI --batch support (#27).
"""
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import generate
from generate import batched_generate, generate_stream, load_prompts_file
from model import Transformer


class _PromptAwareModel:
    """Stub model whose predicted token depends on the prompt's first token ID.

    Also records every ``past_kv_caches`` reference passed to ``__call__`` so
    tests can prove per-row KV cache independence.
    """

    def __init__(self, vocab: int = 8):
        self.vocab = vocab
        self.call_log = []  # list of (inputs_list, past_cache_id_or_None, returned_cache_id)

    def __call__(self, inputs: mx.array, past_kv_caches=None):
        batch, seq_len = inputs.shape
        if past_kv_caches is None:
            # Prefill: create a fresh per-row cache carrying this prompt's seed token.
            seed_tok = int(inputs[0, 0].item())
            target = (seed_tok % (self.vocab - 1)) + 1  # stay away from eos=0
            cache = [mx.array([target], dtype=mx.int32)]
        else:
            # Decode: reuse the per-row cache's stored target token.
            target = int(past_kv_caches[0][0].item())
            cache = past_kv_caches

        one_hot = (
            mx.equal(mx.arange(self.vocab), target).astype(mx.float32) * 10.0
        )
        logits = mx.broadcast_to(
            one_hot.reshape(1, 1, self.vocab), (batch, seq_len, self.vocab)
        )
        self.call_log.append(
            (
                inputs.tolist(),
                None if past_kv_caches is None else id(past_kv_caches),
                id(cache),
            )
        )
        return logits, cache


class _PromptAwareTokenizer:
    """Deterministic prompt-to-token-IDs stub tokenizer."""

    eos_token_id = 0

    def __init__(self, mapping=None):
        self._mapping = mapping or {
            "alpha": [1, 2],
            "beta": [3, 4],
            "gamma": [5],
        }
        self._vocab = {
            1: "A",
            2: "B",
            3: "C",
            4: "D",
            5: "E",
            6: "F",
            7: "G",
        }

    def encode(self, prompt, add_special_tokens=False, return_tensors="np"):
        ids = self._mapping.get(prompt, [1])
        return np.array([ids], dtype=np.int32)

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(self._vocab.get(int(t), f"<{int(t)}>") for t in token_ids)


class TestBatchedGenerateValidation:
    def test_empty_list_raises_value_error(self):
        with pytest.raises(ValueError):
            batched_generate(_PromptAwareModel(), _PromptAwareTokenizer(), [], 3)

    def test_all_whitespace_prompts_raises_value_error(self):
        with pytest.raises(ValueError):
            batched_generate(
                _PromptAwareModel(), _PromptAwareTokenizer(), ["", "   ", "\t\n"], 3
            )

    def test_bare_string_raises_value_error(self):
        with pytest.raises(ValueError):
            batched_generate(_PromptAwareModel(), _PromptAwareTokenizer(), "alpha", 3)

    def test_non_string_element_raises_value_error(self):
        with pytest.raises(ValueError):
            batched_generate(
                _PromptAwareModel(), _PromptAwareTokenizer(), ["alpha", 123], 3
            )

    def test_negative_temperature_raises_value_error(self):
        with pytest.raises(ValueError):
            batched_generate(
                _PromptAwareModel(),
                _PromptAwareTokenizer(),
                ["alpha"],
                3,
                temperature=-0.5,
            )

    def test_blanks_are_dropped_from_prompts(self):
        model = _PromptAwareModel()
        tok = _PromptAwareTokenizer()

        outputs = batched_generate(
            model, tok, ["alpha", "", "   ", "beta", "\n"], max_new_tokens=2
        )

        assert len(outputs) == 2
        assert outputs[0] == "".join(generate_stream(model, tok, "alpha", 2))
        assert outputs[1] == "".join(generate_stream(model, tok, "beta", 2))


class TestBatchedGenerateBehavior:
    def test_per_row_kv_cache_independence(self):
        """Each prompt must start with past_kv_caches=None and never see another row's cache."""
        model = _PromptAwareModel()
        tok = _PromptAwareTokenizer()

        outputs = batched_generate(
            model, tok, ["alpha", "beta", "gamma"], max_new_tokens=3
        )

        assert len(outputs) == 3
        # Distinct prompts produce distinct outputs determined solely by their own row.
        assert outputs == ["BBB", "DDD", "FFF"]

        # 3 prompts x (1 prefill + 3 decode calls) = 12 model invocations.
        assert len(model.call_log) == 12
        prefill_cache_ids = set()
        for row_idx in range(3):
            row_calls = model.call_log[row_idx * 4 : (row_idx + 1) * 4]
            # First call of every row is a fresh prefill with past_kv_caches=None.
            assert row_calls[0][1] is None
            row_cache_id = row_calls[0][2]
            assert row_cache_id not in prefill_cache_ids
            prefill_cache_ids.add(row_cache_id)
            # Subsequent decode calls for this row only reuse this row's cache.
            for decode_call in row_calls[1:]:
                assert decode_call[1] == row_cache_id

    def test_matches_independent_generate_stream_on_real_transformer(self):
        """Numerical equivalence with a real tiny Transformer regardless of row order."""
        mx.random.seed(0)
        cfg = {
            "hidden_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 256,
            "rms_norm_eps": 1e-5,
            "vocab_size": 64,
            "num_hidden_layers": 1,
            "quantization": {"group_size": 64, "bits": 4},
        }
        model = Transformer(cfg)
        mx.eval(model.parameters())

        tok = _PromptAwareTokenizer(
            mapping={"short": [4, 5], "longer": [10, 11, 12, 13]}
        )

        expected_short = "".join(generate_stream(model, tok, "short", 3, temperature=0.0))
        expected_longer = "".join(
            generate_stream(model, tok, "longer", 3, temperature=0.0)
        )

        forward_out = batched_generate(
            model, tok, ["short", "longer"], max_new_tokens=3, temperature=0.0
        )
        reverse_out = batched_generate(
            model, tok, ["longer", "short"], max_new_tokens=3, temperature=0.0
        )

        assert forward_out == [expected_short, expected_longer]
        assert reverse_out == [expected_longer, expected_short]

    def test_silent_by_default_and_verbose_when_enabled(self, capsys):
        model = _PromptAwareModel()
        tok = _PromptAwareTokenizer()

        batched_generate(model, tok, ["alpha", "beta"], max_new_tokens=2)
        assert capsys.readouterr().out == ""

        batched_generate(
            model, tok, ["alpha", "beta"], max_new_tokens=2, verbose=True
        )
        out = capsys.readouterr().out
        assert "Encoding prompt..." in out
        assert "Generating tokens..." in out


class TestLoadPromptsFile:
    def test_reads_utf8_with_bom_and_ignores_blanks(self, tmp_path):
        p = tmp_path / "prompts.txt"
        p.write_bytes("\ufefffirst prompt\n\n   \nsecond prompt  \n".encode("utf-8"))

        assert load_prompts_file(str(p)) == ["first prompt", "second prompt"]

    def test_all_blank_file_raises_value_error(self, tmp_path):
        p = tmp_path / "empty.txt"
        p.write_text("\n   \n\t\n", encoding="utf-8")

        with pytest.raises(ValueError):
            load_prompts_file(str(p))

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_prompts_file(str(tmp_path / "does-not-exist.txt"))


class TestCLIBatchMode:
    def test_cli_help_shows_batch_flag(self):
        proc = subprocess.run(
            [sys.executable, "generate.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "--batch" in proc.stdout
        assert "--prompt" in proc.stdout

    def test_requires_exactly_one_of_prompt_or_batch(self):
        parser = generate.build_arg_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--model-path", "m"])
        with pytest.raises(SystemExit):
            parser.parse_args(
                ["--model-path", "m", "--prompt", "hi", "--batch", "f.txt"]
            )

    def test_batch_cli_prints_numbered_headers_and_outputs(
        self, tmp_path, monkeypatch, capsys
    ):
        batch_file = tmp_path / "prompts.txt"
        batch_file.write_bytes("\ufeffalpha\n\nbeta\n".encode("utf-8"))

        model = _PromptAwareModel()
        tok = _PromptAwareTokenizer()
        monkeypatch.setattr(
            generate, "load_model", lambda path, verbose=False: (model, tok, {})
        )

        generate.main(
            [
                "--model-path",
                str(tmp_path),
                "--batch",
                str(batch_file),
                "--max-tokens",
                "2",
            ]
        )

        captured = capsys.readouterr()
        assert captured.err == ""
        assert "--- 1: alpha ---\nBB\n" in captured.out
        assert "--- 2: beta ---\nDD\n" in captured.out

    def test_batch_cli_continues_after_per_row_failure(
        self, tmp_path, monkeypatch, capsys
    ):
        batch_file = tmp_path / "prompts.txt"
        batch_file.write_text("alpha\nbroken\ngamma\n", encoding="utf-8")

        model = _PromptAwareModel()

        class _FlakyTokenizer(_PromptAwareTokenizer):
            def encode(self, prompt, add_special_tokens=False, return_tensors="np"):
                if prompt == "broken":
                    return np.empty((1, 0), dtype=np.int32)
                return super().encode(
                    prompt,
                    add_special_tokens=add_special_tokens,
                    return_tensors=return_tensors,
                )

        tok = _FlakyTokenizer()
        monkeypatch.setattr(
            generate, "load_model", lambda path, verbose=False: (model, tok, {})
        )

        generate.main(
            [
                "--model-path",
                str(tmp_path),
                "--batch",
                str(batch_file),
                "--max-tokens",
                "2",
            ]
        )

        captured = capsys.readouterr()
        assert "--- 1: alpha ---\nBB\n" in captured.out
        assert "--- 2: broken ---\n(error)\n" in captured.out
        assert "--- 3: gamma ---\nFF\n" in captured.out
        assert "Error generating prompt 2" in captured.err

    def test_single_prompt_cli_still_works(self, tmp_path, monkeypatch, capsys):
        model = _PromptAwareModel()
        tok = _PromptAwareTokenizer()
        monkeypatch.setattr(
            generate, "load_model", lambda path, verbose=False: (model, tok, {})
        )

        generate.main(
            [
                "--model-path",
                str(tmp_path),
                "--prompt",
                "alpha",
                "--max-tokens",
                "2",
            ]
        )

        out = capsys.readouterr().out
        assert "Prompt: alpha" in out
        assert "BB" in out
        assert "Generation complete." in out
