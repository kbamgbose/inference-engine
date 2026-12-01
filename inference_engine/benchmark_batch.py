"""Measure fixed-batch generation without including model loading or text I/O."""

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from inference_engine.batch_inputs import pack_equal_length_prompts
from inference_engine.generate_batch import generate_fixed_batch
from inference_engine.generate_naive import synchronize
from inference_engine.summarize_benchmark import distribution


CSV_FIELDS = (
    "batch_size", "prompt_tokens", "max_new_tokens", "measured_trials",
    "batch_latency_p50_ms", "batch_latency_p99_ms",
    "generation_tokens_per_second", "total_generated_tokens",
    "peak_cuda_allocated_mib", "peak_cuda_reserved_mib",
    "gpu_name", "model_revision",
)


def measure_trial(model, prompt_batch: torch.Tensor, *, max_new_tokens: int) -> dict:
    """Time one prepared batch; every row must generate the full token budget."""
    device = prompt_batch.device
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start = perf_counter()
    progress, cache = generate_fixed_batch(
        model, prompt_batch, max_new_tokens=max_new_tokens, eos_token_id=None
    )
    synchronize(device)
    seconds = perf_counter() - start

    allocated = reserved = None
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)

    expected = prompt_batch.shape[0] * max_new_tokens
    generated = sum(len(row) for row in progress.generated_ids)
    if generated != expected or any(
        reason != "generation limit" for reason in progress.stop_reasons
    ):
        raise ValueError("Trial did not generate the full fixed token budget")
    del cache
    return {
        "generation_seconds": seconds,
        "generated_tokens": generated,
        "peak_cuda_allocated_bytes": allocated,
        "peak_cuda_reserved_bytes": reserved,
    }


def summarize_batch_size(batch_size: int, trials: list[dict], *, metadata: dict) -> dict:
    """Derive one CSV row from complete, same-size measured trials."""
    if not trials:
        raise ValueError("At least one measured trial is required")
    expected_tokens = batch_size * metadata["max_new_tokens"]
    if any(trial["generated_tokens"] != expected_tokens for trial in trials):
        raise ValueError("Trial token count disagrees with fixed workload")
    durations = [trial["generation_seconds"] for trial in trials]
    latency = distribution(durations)
    if any(seconds <= 0 for seconds in durations):
        raise ValueError("Generation duration must be positive")
    total_tokens = sum(trial["generated_tokens"] for trial in trials)
    total_seconds = sum(durations)

    def peak_mib(key: str):
        values = [trial[key] for trial in trials]
        return None if any(value is None for value in values) else max(values) / 1048576

    return {
        "batch_size": batch_size,
        "prompt_tokens": metadata["prompt_tokens"],
        "max_new_tokens": metadata["max_new_tokens"],
        "measured_trials": len(trials),
        "batch_latency_p50_ms": latency["p50"] * 1000,
        "batch_latency_p99_ms": latency["p99"] * 1000,
        "generation_tokens_per_second": total_tokens / total_seconds,
        "total_generated_tokens": total_tokens,
        "peak_cuda_allocated_mib": peak_mib("peak_cuda_allocated_bytes"),
        "peak_cuda_reserved_mib": peak_mib("peak_cuda_reserved_bytes"),
        "gpu_name": metadata["gpu_name"],
        "model_revision": metadata["model_revision"],
    }


def save_checkpoint(report: dict, rows: list[dict], raw_path: Path, csv_path: Path) -> None:
    """Replace each owned output after a completed size; raw JSON is authoritative."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=raw_path.parent, delete=False
    ) as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
        raw_temp = Path(output.name)
    os.replace(raw_temp, raw_path)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=csv_path.parent, delete=False
    ) as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        csv_temp = Path(output.name)
    os.replace(csv_temp, csv_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--revision", required=True, help="Pinned model/tokenizer commit")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--raw-json", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    args = parser.parse_args()

    if args.max_new_tokens < 1 or args.warmup_runs < 0 or args.trials < 1:
        parser.error("Require positive max-new-tokens and trials, nonnegative warmup-runs")
    if not args.batch_sizes or any(size < 1 for size in args.batch_sizes):
        parser.error("Batch sizes must be positive")
    if args.batch_sizes != sorted(set(args.batch_sizes)):
        parser.error("Batch sizes must be unique and increasing")
    if args.raw_json == args.summary_csv:
        parser.error("Raw JSON and summary CSV must have different paths")
    for path in (args.raw_json, args.summary_csv):
        if path.exists() or not path.parent.is_dir():
            parser.error(f"Output must be a new file in an existing directory: {path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS was requested but is not available")

    model_id = "openai-community/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=args.revision)
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt_ids:
        parser.error("Prompt must encode to at least one token")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=args.revision, dtype=torch.float32, use_safetensors=True,
    ).to(args.device)
    model.eval()
    if len(prompt_ids) + args.max_new_tokens > model.config.max_position_embeddings:
        parser.error("Prompt plus token budget exceeds the model context limit")

    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_properties(device).name if device.type == "cuda" else None
    metadata = {
        "model_id": model_id,
        "model_revision": args.revision,
        "dtype": str(model.dtype),
        "device": str(device),
        "gpu_name": gpu_name,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "torch_cuda_build": torch.version.cuda,
        "prompt_utf8_sha256": hashlib.sha256(args.prompt.encode("utf-8")).hexdigest(),
        "prompt_tokens": len(prompt_ids),
        "max_new_tokens": args.max_new_tokens,
        "warmup_runs": args.warmup_runs,
        "measured_trials": args.trials,
        "batch_sizes": args.batch_sizes,
        "decoding": "greedy, EOS stopping disabled for fixed work",
        "timing": "prepared input through synchronized generation; excludes loading, tokenization, text decoding, and between-trial idle time",
        "percentile_method": "linear interpolation at index (n - 1) * q",
    }
    results = []
    summary_rows = []
    report = {"schema_version": 1, "metadata": metadata, "results": results,
              "complete": False}
    # Reserve new paths first; later replacements update only these run's files.
    args.raw_json.open("x").close()
    args.summary_csv.open("x").close()
    save_checkpoint(report, summary_rows, args.raw_json, args.summary_csv)
    for batch_size in args.batch_sizes:
        prompt_batch = pack_equal_length_prompts(
            [prompt_ids] * batch_size, device=device
        )
        for _ in range(args.warmup_runs):
            measure_trial(model, prompt_batch, max_new_tokens=args.max_new_tokens)
        trials = []
        for trial_index in range(args.trials):
            trial = measure_trial(model, prompt_batch, max_new_tokens=args.max_new_tokens)
            trials.append(trial)
            print(f"Batch {batch_size}, trial {trial_index + 1}/{args.trials}: "
                  f"{trial['generation_seconds'] * 1000:.3f} ms")
        results.append({"batch_size": batch_size, "trials": trials})
        summary_rows.append(summarize_batch_size(batch_size, trials, metadata=metadata))
        save_checkpoint(report, summary_rows, args.raw_json, args.summary_csv)
        del prompt_batch

    report["complete"] = True
    save_checkpoint(report, summary_rows, args.raw_json, args.summary_csv)
    print(f"Saved raw trials: {args.raw_json}")
    print(f"Saved summary: {args.summary_csv}")


if __name__ == "__main__":
    main()
