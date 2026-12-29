# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This repository does not currently publish tagged Semantic Versioning releases;
entries below record merged pull request history without fabricated version
numbers or release dates.

## [Unreleased]

### Added

- Add unit tests for `list_weights.py` in `tests/test_list_weights.py` covering
  sorted key listing, empty safetensors files, default path handling, and
  exit-code-1 error paths (#36).
- Document `list_weights.py` invocation, stdout format, and exit codes in
  `README.md` (#38).
- Add `CHANGELOG.md` in Keep a Changelog format (#34).

### Changed

- Pin `actions/checkout` (`v4`) and `actions/setup-python` (`v5`) to full-length
  commit SHAs in `.github/workflows/ci.yml` (#37).
- Align `requirements.txt` minimum version floors (`mlx>=0.32`,
  `transformers>=5.20`, `safetensors>=0.8.0`, `numpy>=2.5.0`) with the
  validated pins in `requirements-ci.txt` and document the floor in `README.md`
  (#33).

## 2026 Release (untagged — date UNKNOWN)

> **Note:** No version tag or formal release date exists in repository history;
> items below summarize merged pull requests from 2026.

### Added

- `batched_generate()` helper, CLI `--batch` flag, and `benchmark.py --json`
  output (#29).
- CLI `--batch --output` / `--output-format` flags (`markdown`, `jsonl`) and
  pure `dump_batch_output()` helper (#32).
- Sharded checkpoint loading via `weights.safetensors.index.json` in
  `weights.py` (#17).
- Linux CPU CI test job (`test-linux` via `mlx-cpu`) and pinned `ruff` lint
  gate (#20-#24, PR #25).
- Temperature sampling in `generate_stream()` so `--seed` reproduces non-greedy
  runs (#16).

### Changed

- Pin exact dependency versions in `requirements-ci.txt` for the CI gate while
  keeping loose ranges in `requirements.txt` (#18).

### Fixed

- Gate `load_model()` loading progress and timing prints behind `verbose=False`
  (#26, PR #29).
- Silence `generate_stream()` status prints unless `verbose=True` and remove
  unreachable return after empty-prompt validation (#20, #23, #24, PR #25).
- Apply causal mask for chunked prefill over an existing KV cache, extract
  next-token logits from the last prefill position, and strip only the leading
  `model.` prefix from weight keys (#12, #13, #14, PR #15).
