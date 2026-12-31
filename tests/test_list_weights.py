"""
Unit tests for list_weights.py (#36).

Exercises the CLI as-is via subprocess against tiny synthetic safetensors
files in a temporary directory: sorted key listing (header/footer), empty-file
handling, default-path argument handling, missing-file FileNotFoundError exit
path, and corrupt/unreadable-file generic error exit path.
"""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from safetensors.numpy import save_file

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "list_weights.py"
DEFAULT_REL_PATH = Path("models/Mistral-7B-Instruct-v0.2-mlx/weights.safetensors")


def _run_list_weights(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )


class TestListWeightsCLI:
    def test_lists_keys_sorted_with_header_and_footer(self, tmp_path):
        """Tensor names are printed sorted alphabetically between header and footer."""
        weights_file = tmp_path / "weights.safetensors"
        save_file(
            {
                "z.proj.weight": np.zeros((2, 2), dtype=np.float32),
                "a.embed.weight": np.ones((2,), dtype=np.float32),
                "m.norm.weight": np.zeros((1,), dtype=np.float32),
            },
            str(weights_file),
        )

        proc = _run_list_weights(str(weights_file))

        assert proc.returncode == 0
        assert proc.stderr == ""
        assert proc.stdout == (
            f"Reading keys from: {weights_file}\n"
            "\n"
            "--- Keys found in weights.safetensors ---\n"
            "a.embed.weight\n"
            "m.norm.weight\n"
            "z.proj.weight\n"
            "--- End of keys ---\n"
        )

    def test_empty_safetensors_prints_no_keys_found(self, tmp_path):
        """A valid safetensors file with zero tensors prints '(No keys found)'."""
        weights_file = tmp_path / "empty.safetensors"
        save_file({}, str(weights_file))

        proc = _run_list_weights(str(weights_file))

        assert proc.returncode == 0
        assert proc.stderr == ""
        assert proc.stdout == (
            f"Reading keys from: {weights_file}\n"
            "\n"
            "--- Keys found in weights.safetensors ---\n"
            "(No keys found)\n"
            "--- End of keys ---\n"
        )

    def test_default_path_argument_when_omitted(self, tmp_path):
        """Running without weights_path resolves relative to script location, not CWD."""
        decoy_file = tmp_path / DEFAULT_REL_PATH
        decoy_file.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {"decoy.weight": np.zeros((1,), dtype=np.float32)},
            str(decoy_file),
        )

        expected_default = SCRIPT_PATH.resolve().parent / DEFAULT_REL_PATH
        proc = _run_list_weights(cwd=tmp_path)

        assert proc.stdout.startswith(f"Reading keys from: {expected_default}\n")
        if expected_default.exists():
            assert proc.returncode == 0
            assert proc.stderr == ""
        else:
            assert proc.returncode == 1
            assert f"Error: Weights file not found at {expected_default}" in proc.stderr

    def test_default_path_reads_file_relative_to_script_from_other_cwd(self, tmp_path):
        """A script copy reads its sibling default weights path from an unrelated CWD."""
        script_dir = tmp_path / "app"
        other_cwd = tmp_path / "elsewhere"
        script_dir.mkdir()
        other_cwd.mkdir()

        copied_script = script_dir / "list_weights.py"
        shutil.copy2(SCRIPT_PATH, copied_script)

        expected_default = (script_dir / DEFAULT_REL_PATH).resolve()
        expected_default.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "layer.1.weight": np.zeros((1,), dtype=np.float32),
                "layer.0.weight": np.zeros((1,), dtype=np.float32),
            },
            str(expected_default),
        )

        proc = subprocess.run(
            [sys.executable, str(copied_script)],
            cwd=str(other_cwd),
            capture_output=True,
            text=True,
            check=False,
        )

        assert proc.returncode == 0
        assert proc.stderr == ""
        assert proc.stdout == (
            f"Reading keys from: {expected_default}\n"
            "\n"
            "--- Keys found in weights.safetensors ---\n"
            "layer.0.weight\n"
            "layer.1.weight\n"
            "--- End of keys ---\n"
        )

    def test_missing_file_exits_one_with_stderr(self, tmp_path):
        """A non-existent file triggers the FileNotFoundError path (exit 1 + stderr)."""
        missing_file = tmp_path / "does_not_exist.safetensors"

        proc = _run_list_weights(str(missing_file))

        assert proc.returncode == 1
        assert f"Reading keys from: {missing_file}" in proc.stdout
        assert "--- End of keys ---" not in proc.stdout
        assert f"Error: Weights file not found at {missing_file}" in proc.stderr

    def test_corrupt_file_exits_one_with_generic_error_stderr(self, tmp_path):
        """An unreadable/corrupt file triggers the generic Exception path (exit 1 + stderr)."""
        corrupt_file = tmp_path / "corrupt.safetensors"
        corrupt_file.write_bytes(b"not a valid safetensors header")

        proc = _run_list_weights(str(corrupt_file))

        assert proc.returncode == 1
        assert f"Reading keys from: {corrupt_file}" in proc.stdout
        assert "--- End of keys ---" not in proc.stdout
        assert "Error reading safetensors file:" in proc.stderr

    def test_help_flag_exits_zero(self):
        """--help documents the optional weights_path argument and exits cleanly."""
        proc = _run_list_weights("--help")

        assert proc.returncode == 0
        assert "weights_path" in proc.stdout
