"""
Unit tests for dump_batch_output() and CLI --batch --output support (#31).
"""
import json
import pytest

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
