import mlx.core as mx
import time
import argparse
import os
import sys
import json
from typing import Tuple, Dict, Generator, List, Mapping, Optional, Sequence, Union
from transformers import AutoTokenizer
from model import Transformer
from weights import load_weights, resolve_weights_paths

def normalize_weight_keys(weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
    """
    Strips a single leading ``model.`` prefix from each weight key.

    HF checkpoints ship their weights under ``model.<...>`` (e.g.
    ``model.layers.0.self_attn.q_proj.weight``) while this repo's module
    tree is rooted at the top level (``layers.0...``). Only the leading
    prefix may be removed: a key such as ``model.model.embed_tokens.weight``
    must keep its second ``model.`` segment, which a blanket
    ``str.replace`` would destroy.

    Pure function of the key set (no MLX calls) so it can be unit-tested
    without a GPU / Apple Silicon.

    Args:
        weights (Dict[str, mx.array]): Raw weight dict from ``mx.load``.

    Returns:
        Dict[str, mx.array]: Keys with a single leading ``model.`` removed.
    """
    return {k.removeprefix("model."): v for k, v in weights.items()}

def load_model(
    model_path: str,
    verbose: bool = False,
) -> Tuple[Transformer, AutoTokenizer, Dict]:
    """
    Loads the MLX model, tokenizer, and configuration from a specified path.

    Args:
        model_path (str): Path to the directory containing model weights, config, and tokenizer.
        verbose (bool): If True, print loading progress and timing output
            to stdout. Defaults to False (silent; issue #26).

    Returns:
        Tuple[Transformer, AutoTokenizer, Dict]: Loaded model, tokenizer, and config.
    """
    if verbose:
        print(f"Loading model from {model_path}...")
    start_load = time.time()

    config_path = os.path.join(model_path, "config.json")
    tokenizer_path = model_path

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    if not os.path.isdir(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer path not found at {tokenizer_path}")

    # Resolve the weight file(s): the single-file fast path, or the sharded
    # weights.safetensors.index.json + parts layout (issue #17). Resolving
    # here means a bad/missing checkpoint fails with a clear error before we
    # have already spent time loading the config and tokenizer.
    weights_paths = resolve_weights_paths(model_path)

    # Load configuration
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        if verbose:
            print("Configuration loaded.")
    except json.JSONDecodeError:
        raise ValueError(f"Error decoding JSON from {config_path}")
    except Exception as e:
        raise RuntimeError(f"Error loading config: {e}")

    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        if verbose:
            print("Tokenizer loaded.")
    except Exception as e:
        raise RuntimeError(f"Error loading tokenizer: {e}")

    # Instantiate the model using the loaded config
    try:
        model = Transformer(config=config)
        if verbose:
            print("Model structure initialized.")
    except Exception as e:
        raise RuntimeError(f"Error initializing model structure: {e}")

    # Load weights (single file or merged shards), handling potential 'model.' prefix
    try:
        if verbose:
            if len(weights_paths) > 1:
                print(
                    f"Loading {len(weights_paths)} weight shards from {model_path}..."
                )
            else:
                print(f"Loading weights from {weights_paths[0]}...")
        weights = load_weights(weights_paths)

        # Remove a leading 'model.' prefix if present (see
        # normalize_weight_keys for why only the leading one).
        weights = normalize_weight_keys(weights)

        model.update(weights)  # Use update with the processed dictionary
        # model.load_weights(weights_path) # Original call replaced
        if verbose:
            print("Weights loaded and applied.")

    except Exception as e:
        if verbose:
            print(f"Error loading weights from {weights_paths}: {e}")
            print(
                "Ensure the model structure in model.py matches the weight names/shapes in the file (after potential prefix removal)."
            )
        raise RuntimeError(f"Weight loading failed: {e}") from e

    # Ensure weights are loaded before proceeding
    mx.eval(model.parameters())

    # Ensure tokenizer has pad token if needed later (though not used in batch_size=1)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        if verbose:
            print("Set tokenizer pad_token to eos_token.")

    if verbose:
        load_time = time.time() - start_load
        print(f"Model, tokenizer, and weights loaded in {load_time:.2f}s")

    return model, tokenizer, config

def greedy_sample(logits: mx.array) -> mx.array:
    """
    Selects the token with the highest probability from the logits.
    args:
        logits (mx.array): logits tensor (batch_size, 1, vocab_size)
    returns:
        mx.array: the chosen token IDs (batch_size, 1)
    """
    # Convert logits to probabilities
    return mx.argmax(logits, axis=-1)

def temperature_sample(logits: mx.array, temperature: float) -> mx.array:
    """
    Samples a token from the logits scaled by 1/temperature.

    Equivalent to softmax(logits / temperature) followed by a draw from the
    resulting distribution — ``mx.random.categorical`` takes unnormalized
    logits, so "scale then sample" is the whole trick. Low temperature
    sharpens the distribution (tending toward greedy); high temperature
    flattens it (tending toward uniform).

    Purely a function of the logits and the global ``mx.random`` state, so a
    fixed seed (the CLI's ``mx.random.seed(args.seed)``) makes the whole
    generated sequence reproducible (issue #16).

    Args:
        logits (mx.array): logits tensor (batch_size, 1, vocab_size)
        temperature (float): sampling temperature, must be > 0

    Returns:
        mx.array: the sampled token IDs (batch_size, 1)
    """
    if temperature <= 0.0:
        raise ValueError(
            f"temperature must be > 0 (got {temperature}); "
            "use greedy_sample for greedy decoding"
        )
    return mx.random.categorical(logits / temperature)

def generate_stream(
        model: Transformer,
        tokenizer: AutoTokenizer,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
        verbose: bool = False,
) -> Generator[str, None, None]:
    """
    Generates text token by token for a single prompt using KV caching.
    Yields the generated text delta at each step.

    Args:
        model (Transformer): The loaded Transformer model instance.
        tokenizer (AutoTokenizer): The loaded tokenizer.
        prompt (str): The input prompt string.
        max_new_tokens (int): Maximum number of new tokens to generate.
        temperature (float): Sampling temperature. 0.0 means greedy;
            values above 0.0 sample from softmax(logits / temperature)
            (issue #16). With a fixed ``mx.random`` seed the output is
            reproducible.
        verbose (bool): If True, print progress and per-step timing output
            to stdout. Defaults to False (silent; issue #23).

    Yields:
        Generator[str, None, None]: Yields text delta at each generation step.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    if verbose:
        print("Encoding prompt...")
    # Encode the prompt, add_special_tokens=True might be needed for some models
    prompt_ids_np = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="np")
    prompt_ids = mx.array(prompt_ids_np)

    if prompt_ids.shape[1] == 0:
        raise ValueError("Prompt is empty after encoding.")

    if verbose:
        print(f"Processing prompt ({prompt_ids.shape[1]} tokens)...")
    start_time = time.time()

    # Process the prompt to initialize KV caches
    logits, kv_caches = model(prompt_ids, past_kv_caches=None)

    if verbose:
        prompt_time = time.time() - start_time
        print(f"Prompt processing time: {prompt_time:.4f} seconds")

    # Generation Loop Phase
    generated_token_ids = []
    if verbose:
        print("Generating tokens...")
    loop_start_time = time.time()

    for i in range(max_new_tokens):
        step_start_time = time.time() if verbose else 0.0

        # Only the final position predicts the next token. After the prompt
        # prefill `logits` is (batch, seq_len, vocab) — one row per prompt
        # position — and each decode step returns (batch, 1, vocab)
        # (issue #12: taking argmax over the whole prefill and then
        # .item() raised for any prompt longer than one token).
        if temperature == 0.0:
            next_token = greedy_sample(logits[:, -1, :])
        else:
            # Real temperature sampling (issue #16): softmax over
            # logits/temperature, drawn from the global mx.random state so a
            # fixed --seed makes the output reproducible.
            next_token = temperature_sample(logits[:, -1, :], temperature)

        token_id = next_token.item()
        generated_token_ids.append(token_id)

        if token_id == tokenizer.eos_token_id:
            if verbose:
                print(f"\nEnd of sequence token encountered at step {i}.")
            break
            
        # Decode only the new token (O(1) per step instead of re-decoding the
        # whole sequence). Consecutive per-token decodes concatenate to the
        # same text as a single full decode.
        text_delta = tokenizer.decode([token_id], skip_special_tokens=True)
        if text_delta:
            yield text_delta

        # Prepare for next iteration
        current_token = next_token.reshape((1, 1))  # Reshape for the model input
        logits, kv_caches = model(current_token, past_kv_caches=kv_caches)
        mx.eval(logits, kv_caches) # Evaluate for the next step

        if verbose:
            step_time = time.time() - step_start_time
            print(f"\nStep {i + 1}/{max_new_tokens} completed in {step_time:.4f} seconds.\n\n")
    
    if verbose:
        loop_time = time.time() - loop_start_time
        total_gen_tokens = len(generated_token_ids)
        print(f"\nGeneration loop finished in {loop_time:.4f} seconds")
        print(f"Total tokens generated: {total_gen_tokens}")
        if loop_time > 0 and total_gen_tokens > 0:
            print(f"Average tokens per second: {total_gen_tokens / loop_time:.2f} tokens/sec")


def batched_generate(
    model: Transformer,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    max_new_tokens: int,
    temperature: float = 0.0,
    verbose: bool = False,
) -> List[str]:
    """
    Generates text for a batch of prompts using independent per-row KV caches.

    Each prompt is decoded through :func:`generate_stream`, so KV caches are
    allocated per row and never shared across rows (issue #27). Blank or
    whitespace-only entries in ``prompts`` are dropped; if no non-empty
    prompts remain, ``ValueError`` is raised.

    Args:
        model (Transformer): The loaded Transformer model instance.
        tokenizer (AutoTokenizer): The loaded tokenizer.
        prompts (List[str]): Non-empty list of prompt strings.
        max_new_tokens (int): Maximum number of new tokens to generate per row.
        temperature (float): Sampling temperature (0.0 for greedy).
        verbose (bool): If True, print per-row progress via ``generate_stream``.
            Defaults to False.

    Returns:
        List[str]: Generated text for each non-empty prompt, in input order.
    """
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, (list, tuple)):
        raise ValueError("prompts must be a non-empty list of strings.")

    for idx, prompt in enumerate(prompts):
        if not isinstance(prompt, str):
            raise ValueError(
                f"prompts[{idx}] must be a string, got {type(prompt).__name__}."
            )

    cleaned_prompts = [p for p in prompts if p.strip()]
    if not cleaned_prompts:
        raise ValueError("prompts must contain at least one non-empty string.")

    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    outputs: List[str] = []
    for prompt in cleaned_prompts:
        text = "".join(
            generate_stream(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                verbose=verbose,
            )
        )
        outputs.append(text)

    return outputs


def load_prompts_file(path: str) -> List[str]:
    """Read prompts from a UTF-8 file (stripping BOM), one per line, ignoring blanks."""
    with open(path, "r", encoding="utf-8-sig") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if not prompts:
        raise ValueError(f"No non-empty prompts found in {path}")
    return prompts


def dump_batch_output(
    rows: Sequence[Mapping[str, Optional[str]]],
    path: Union[str, os.PathLike],
    format: str = "markdown",
) -> int:
    """
    Write batch generation results to a file in Markdown or JSONL format.

    Pure helper (no model or MLX calls). Creates missing parent directories
    before writing.

    Args:
        rows: Sequence of row dicts. Each dict must contain ``"prompt"`` (str)
            and ``"text"`` (str), and may contain an optional ``"error"``
            (str or None).
        path: Destination file path (``str`` or ``os.PathLike``).
        format: Output format — ``"markdown"`` (default) for a human-readable
            transcript with ``## <prompt>`` sections and indented text (plus an
            ``(error)`` line when ``error`` is set), or ``"jsonl"`` for one
            JSON object per line with ``prompt``, ``text``, and ``error`` keys.

    Returns:
        int: Number of UTF-8 bytes written to ``path``.

    Raises:
        ValueError: If ``format`` is not ``"markdown"`` or ``"jsonl"``.
    """
    if format not in ("markdown", "jsonl"):
        raise ValueError(
            f"Unsupported output format: {format!r} (expected 'markdown' or 'jsonl')"
        )

    if format == "markdown":
        sections: List[str] = []
        for row in rows:
            prompt = row["prompt"]
            text = row["text"] or ""
            error = row.get("error")
            lines = [f"## {prompt}"]
            body_lines: List[str] = []
            if text:
                body_lines.extend(
                    f"  {line}" if line else "" for line in text.splitlines()
                )
            if error is not None:
                body_lines.append(f"  (error) {error}" if error else "  (error)")
            if body_lines:
                lines.append("")
                lines.extend(body_lines)
            sections.append("\n".join(lines))
        content = ("\n\n".join(sections) + "\n") if sections else ""
    else:
        json_lines = [
            json.dumps(
                {
                    "prompt": row["prompt"],
                    "text": row["text"],
                    "error": row.get("error"),
                },
                ensure_ascii=False,
            )
            for row in rows
        ]
        content = ("\n".join(json_lines) + "\n") if json_lines else ""

    dest = os.fspath(path)
    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)

    encoded = content.encode("utf-8")
    with open(dest, "wb") as f:
        f.write(encoded)

    return len(encoded)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate text using a pre-trained MLX model with KV caching."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the directory containing MLX model weights, config, and tokenizer.",
    )
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument(
        "--prompt",
        type=str,
        help="Input prompt for text generation.",
    )
    prompt_group.add_argument(
        "--batch",
        type=str,
        metavar="FILE",
        help="Path to a UTF-8 file of prompts (one per line, blank lines ignored).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 for greedy).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        metavar="FILE",
        help="Write --batch results to FILE (only valid with --batch).",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["markdown", "jsonl"],
        default="markdown",
        help="Format for --output file: markdown (default) or jsonl.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print model-loading and per-step timing info.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.output is not None and args.batch is None:
        print("Error: --output can only be used with --batch.", file=sys.stderr)
        sys.exit(1)

    mx.random.seed(args.seed)

    if args.batch is not None:
        try:
            prompts = load_prompts_file(args.batch)
        except Exception as e:
            print(f"Error reading batch file: {e}", file=sys.stderr)
            sys.exit(1)

    try:
        model, tokenizer, _config = load_model(args.model_path, verbose=args.verbose)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    if args.batch is not None:
        rows: List[Dict[str, Optional[str]]] = []
        for idx, prompt in enumerate(prompts, start=1):
            print(f"--- {idx}: {prompt} ---")
            try:
                text = batched_generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=[prompt],
                    max_new_tokens=args.max_tokens,
                    temperature=args.temp,
                    verbose=args.verbose,
                )[0]
                rows.append({"prompt": prompt, "text": text, "error": None})
                print(text)
            except Exception as e:
                print(f"Error generating prompt {idx}: {e}", file=sys.stderr)
                rows.append({"prompt": prompt, "text": "", "error": str(e)})
                print("(error)")
        if args.output is not None:
            try:
                nbytes = dump_batch_output(rows, args.output, format=args.output_format)
            except Exception as e:
                print(f"Error writing batch output: {e}", file=sys.stderr)
                sys.exit(1)
            row_label = "row" if len(rows) == 1 else "rows"
            print(f"Wrote {len(rows)} {row_label} ({nbytes} bytes) to {args.output}")
        return

    print(f"\nPrompt: {args.prompt}")

    print("\nGeneration")
    for text_delta in generate_stream(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        verbose=args.verbose,
    ):
        print(text_delta, end="", flush=True)

    print("\n\nGeneration complete.")


if __name__ == "__main__":
    main()
