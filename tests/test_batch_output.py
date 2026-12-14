"""
Unit tests for dump_batch_output() and CLI --batch --output support (#31).
"""
import json
import subprocess
import sys
import pytest

import generate
from generate import dump_batch_output


class TestDumpBatchOutputMarkdown:
    def test_writes_heading_and_indented_text_per_row(self, tmp_path):
        out_path = tmp_path / "batch.md"
        rows = [
            {"prompt": "First prompt", "text": "Hello world"},
            {"prompt": "Second prompt", "text": "Line one\nLine two", "error": None},
        ]

        nbytes = dump_batch_output(rows, out_path)

        content = out_path.read_text(encoding="utf-8")
        assert nbytes == out_path.stat().st_size
        assert content == (
            "## First prompt\n\n"
            "  Hello world\n\n"
            "## Second prompt\n\n"
            "  Line one\n"
            "  Line two\n"
        )

    def test_errored_row_writes_error_marker(self, tmp_path):
        out_path = tmp_path / "batch_err.md"
        rows = [
            {"prompt": "alpha", "text": "BB", "error": None},
            {"prompt": "broken", "text": "", "error": "Prompt is empty after encoding."},
            {"prompt": "gamma", "text": "FF"},
        ]

        dump_batch_output(rows, out_path, format="markdown")

        content = out_path.read_text(encoding="utf-8")
        assert "## alpha\n\n  BB\n" in content
        assert "## broken\n\n  (error) Prompt is empty after encoding.\n" in content
        assert "## gamma\n\n  FF\n" in content

    def test_round_trips_row_count(self, tmp_path):
        for count in (0, 1, 4):
            out_path = tmp_path / f"rows_{count}.md"
            rows = [
                {"prompt": f"prompt {i}", "text": f"output {i}"}
                for i in range(count)
            ]
            dump_batch_output(rows, out_path, format="markdown")
            content = out_path.read_text(encoding="utf-8")
            headings = [line for line in content.splitlines() if line.startswith("## ")]
            assert len(headings) == count


class TestDumpBatchOutputJsonl:
    def test_writes_one_json_object_per_line_with_expected_keys(self, tmp_path):
        out_path = tmp_path / "batch.jsonl"
        rows = [
            {"prompt": "alpha", "text": "BB"},
            {"prompt": "broken", "text": "", "error": "boom"},
            {"prompt": "café", "text": "naïve", "error": None},
        ]

        nbytes = dump_batch_output(rows, out_path, format="jsonl")

        raw = out_path.read_text(encoding="utf-8")
        assert nbytes == out_path.stat().st_size
        lines = raw.splitlines()
        assert len(lines) == 3

        parsed = [json.loads(line) for line in lines]
        for obj in parsed:
            assert set(obj.keys()) == {"prompt", "text", "error"}

        assert parsed == [
            {"prompt": "alpha", "text": "BB", "error": None},
            {"prompt": "broken", "text": "", "error": "boom"},
            {"prompt": "café", "text": "naïve", "error": None},
        ]

    def test_round_trips_row_count(self, tmp_path):
        for count in (0, 1, 5):
            out_path = tmp_path / f"rows_{count}.jsonl"
            rows = [
                {"prompt": f"p{i}", "text": f"t{i}", "error": None}
                for i in range(count)
            ]
            dump_batch_output(rows, out_path, format="jsonl")
            lines = out_path.read_text(encoding="utf-8").splitlines()
            parsed = [json.loads(line) for line in lines]
            assert len(parsed) == count


class TestDumpBatchOutputCommon:
    def test_creates_missing_parent_directories(self, tmp_path):
        out_path = tmp_path / "nested" / "sub" / "transcript.md"
        assert not out_path.parent.exists()

        dump_batch_output([{"prompt": "hi", "text": "there"}], out_path)

        assert out_path.is_file()
        assert "## hi\n\n  there\n" == out_path.read_text(encoding="utf-8")

    def test_invalid_format_raises_value_error(self, tmp_path):
        out_path = tmp_path / "bad.txt"
        with pytest.raises(ValueError, match="Unsupported output format"):
            dump_batch_output([{"prompt": "a", "text": "b"}], out_path, format="csv")
        assert not out_path.exists()

    def test_accepts_strings_from_batched_generate_style_rows(self, tmp_path):
        prompts = ["alpha", "beta"]
        outputs = ["BB", "DD"]
        rows = [{"prompt": p, "text": t} for p, t in zip(prompts, outputs)]

        md_path = tmp_path / "out.md"
        jsonl_path = tmp_path / "out.jsonl"
        dump_batch_output(rows, str(md_path), format="markdown")
        dump_batch_output(rows, str(jsonl_path), format="jsonl")

        assert len(md_path.read_text(encoding="utf-8").split("## ")) - 1 == 2
        assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 2


class TestCLIBatchOutput:
    def test_cli_help_lists_output_flags(self):
        proc = subprocess.run(
            [sys.executable, "generate.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "--output" in proc.stdout
        assert "--output-format" in proc.stdout

    def test_batch_output_markdown_writes_file_and_preserves_stdout(
        self, tmp_path, monkeypatch, capsys
    ):
        batch_file = tmp_path / "prompts.txt"
        batch_file.write_text("alpha\nbeta\n", encoding="utf-8")
        out_file = tmp_path / "nested" / "results.md"

        monkeypatch.setattr(
            generate, "load_model", lambda path, verbose=False: (object(), object(), {})
        )
        monkeypatch.setattr(
            generate,
            "batched_generate",
            lambda model, tokenizer, prompts, max_new_tokens, temperature=0.0, verbose=False: [
                f"reply:{prompts[0]}"
            ],
        )

        generate.main(
            [
                "--model-path",
                str(tmp_path),
                "--batch",
                str(batch_file),
                "--output",
                str(out_file),
                "--max-tokens",
                "4",
            ]
        )

        captured = capsys.readouterr()
        assert captured.err == ""
        assert "--- 1: alpha ---\nreply:alpha\n" in captured.out
        assert "--- 2: beta ---\nreply:beta\n" in captured.out

        nbytes = out_file.stat().st_size
        assert f"Wrote 2 rows ({nbytes} bytes) to {out_file}" in captured.out
        assert out_file.read_text(encoding="utf-8") == (
            "## alpha\n\n  reply:alpha\n\n## beta\n\n  reply:beta\n"
        )

    def test_batch_output_jsonl_records_per_row_errors(
        self, tmp_path, monkeypatch, capsys
    ):
        batch_file = tmp_path / "prompts.txt"
        batch_file.write_text("alpha\nbroken\ngamma\n", encoding="utf-8")
        out_file = tmp_path / "results.jsonl"

        monkeypatch.setattr(
            generate, "load_model", lambda path, verbose=False: (object(), object(), {})
        )

        def _fake_batched_generate(
            model, tokenizer, prompts, max_new_tokens, temperature=0.0, verbose=False
        ):
            if prompts[0] == "broken":
                raise ValueError("empty prompt encoding")
            return [f"ok:{prompts[0]}"]

        monkeypatch.setattr(generate, "batched_generate", _fake_batched_generate)

        generate.main(
            [
                "--model-path",
                str(tmp_path),
                "--batch",
                str(batch_file),
                "--output",
                str(out_file),
                "--output-format",
                "jsonl",
            ]
        )

        captured = capsys.readouterr()
        assert "--- 1: alpha ---\nok:alpha\n" in captured.out
        assert "--- 2: broken ---\n(error)\n" in captured.out
        assert "--- 3: gamma ---\nok:gamma\n" in captured.out
        assert "Error generating prompt 2: empty prompt encoding" in captured.err

        nbytes = out_file.stat().st_size
        assert f"Wrote 3 rows ({nbytes} bytes) to {out_file}" in captured.out

        records = [
            json.loads(line)
            for line in out_file.read_text(encoding="utf-8").splitlines()
        ]
        assert records == [
            {"prompt": "alpha", "text": "ok:alpha", "error": None},
            {"prompt": "broken", "text": "", "error": "empty prompt encoding"},
            {"prompt": "gamma", "text": "ok:gamma", "error": None},
        ]

    def test_batch_without_output_leaves_stdout_unchanged(
        self, tmp_path, monkeypatch, capsys
    ):
        batch_file = tmp_path / "prompts.txt"
        batch_file.write_text("alpha\n", encoding="utf-8")

        monkeypatch.setattr(
            generate, "load_model", lambda path, verbose=False: (object(), object(), {})
        )
        monkeypatch.setattr(
            generate,
            "batched_generate",
            lambda model, tokenizer, prompts, max_new_tokens, temperature=0.0, verbose=False: [
                "reply:alpha"
            ],
        )

        generate.main(["--model-path", str(tmp_path), "--batch", str(batch_file)])

        captured = capsys.readouterr()
        assert captured.err == ""
        assert captured.out == "--- 1: alpha ---\nreply:alpha\n"

    def test_output_without_batch_exits_cleanly(self, tmp_path, monkeypatch, capsys):
        out_file = tmp_path / "should_not_exist.md"
        called = False

        def _should_not_load(path, verbose=False):
            nonlocal called
            called = True
            return object(), object(), {}

        monkeypatch.setattr(generate, "load_model", _should_not_load)

        with pytest.raises(SystemExit) as exc:
            generate.main(
                [
                    "--model-path",
                    str(tmp_path),
                    "--prompt",
                    "hello",
                    "--output",
                    str(out_file),
                ]
            )

        assert exc.value.code == 1
        assert not called
        assert not out_file.exists()
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "--output" in captured.err
        assert "--batch" in captured.err

    def test_output_without_batch_subprocess_has_no_traceback(self, tmp_path):
        out_file = tmp_path / "nope.md"
        proc = subprocess.run(
            [
                sys.executable,
                "generate.py",
                "--model-path",
                str(tmp_path),
                "--prompt",
                "hello",
                "--output",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
        assert "--output" in proc.stderr
        assert "--batch" in proc.stderr
        assert not out_file.exists()
