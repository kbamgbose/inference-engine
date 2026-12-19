"""Validate packed Qwen3/FlashInfer against saved cached HF prefixes, not latency."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from inference_engine.forward_plan import RequestAppend, build_forward_plan
from inference_engine.packed_qwen3 import PackedQwen3Model
from inference_engine.page_allocator import PageAllocator
from inference_engine.paged_attention import BACKEND, PagedAttention
from inference_engine.paged_kv import FLASHINFER_VERSION, PagedKVPool
from inference_engine.qwen3_cache_parity import (
    ABS_TOLERANCE, REL_TOLERANCE, DEFAULT_REFERENCE_DIR,
)
from inference_engine.qwen3_reference import (
    EOS_TOKEN_ID, FIXTURES, MAX_NEW_TOKENS, MODEL_ID, REVISION, load_fixtures,
)


VOCAB_SIZE = 151936
PAGE_SIZE = 16


def load_reference(directory: Path, fixtures: list[dict], *, vocab_size=VOCAB_SIZE):
    """Validate saved inputs, token decisions, and tensors before allocating GPU memory."""
    reference = json.loads((directory / "results.json").read_text())
    if (reference["model_id"], reference["revision"], reference["max_new_tokens"],
            reference["eos_token_id"], reference["execution"]) != (
        MODEL_ID, REVISION, MAX_NEW_TOKENS, EOS_TOKEN_ID,
        "Hugging Face eager attention, BF16, greedy, cached, unpadded",
    ):
        raise ValueError("Saved reference model/execution contract differs")
    names = [case["name"] for case in fixtures]
    if names != [case["name"] for case in reference["cases"]]:
        raise ValueError("Saved reference cases differ from fixtures")
    tensors = load_file(str(directory / "logits.safetensors"), device="cpu")
    if set(tensors) != set(names):
        raise ValueError("Saved logit tensor names differ from fixtures")
    for fixture, saved in zip(fixtures, reference["cases"]):
        name, count = fixture["name"], len(fixture["input_ids"])
        if (saved["prompt_tokens"] != count or saved["logits_tensor"] != name
                or any(saved[key] != fixture[key] for key in (
                    "prompt_utf8_sha256", "token_ids_compact_json_sha256"))):
            raise ValueError(f"Saved input or tensor mapping differs for {name}")
        ids, logits = saved["generated_ids"], tensors[name]
        if (not 1 <= len(ids) <= MAX_NEW_TOKENS
                or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
                or logits.shape != (len(ids), vocab_size) or logits.dtype != torch.float32
                or not bool(torch.isfinite(logits).all())
                or logits.argmax(dim=-1).tolist() != ids):
            raise ValueError(f"Invalid saved IDs/logits for {name}")
        if (EOS_TOKEN_ID in ids[:-1]
                or (ids[-1] != EOS_TOKEN_ID and len(ids) != MAX_NEW_TOKENS)
                or saved["stop_reason"] != ("eos" if ids[-1] == EOS_TOKEN_ID else "generation limit")
                or saved["cached_positions_after_forward"] != list(range(count, count + len(ids)))):
            raise ValueError(f"Saved stopping/cache lengths differ for {name}")
    return reference, tensors


def driver_metadata() -> dict:
    """Query installed driver separately from torch.version.cuda (the build version)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        versions = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
        if len(versions) != 1 or versions[0] == "N/A":
            raise ValueError("Expected one installed driver version from nvidia-smi")
        return {"version": versions[0], "source": "nvidia-smi", "error": None}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"version": None, "source": "nvidia-smi", "error": str(exc)}


@torch.inference_mode()
def compare_case(executor, allocator: PageAllocator, prompt_ids: list[int],
                 generated_ids: list[int], reference_logits: torch.Tensor,
                 *, request_id: str) -> dict:
    """Replay one isolated request; a greedy mismatch never changes later inputs.

    The executor establishes completion. Numerical mismatches still commit the
    completed append in this diagnostic so later fixed prefixes can be checked.
    Execution failures abort only when completion is known; a failed worker
    retains its reservation and must not reuse pages.
    """
    if (not prompt_ids or not generated_ids or reference_logits.ndim != 2
            or reference_logits.shape[0] != len(generated_ids)
            or not bool(torch.isfinite(reference_logits).all())
            or reference_logits.argmax(dim=-1).tolist() != generated_ids):
        raise ValueError("Invalid reference logits or token sequence")
    steps = []
    reservation = None
    try:
        for step, expected_id in enumerate(generated_ids):
            tokens = prompt_ids if step == 0 else [generated_ids[step - 1]]
            target = len(prompt_ids) + step
            reservation = allocator.reserve({request_id: target})
            append = reservation.appends[0]
            plan = build_forward_plan([RequestAppend(
                request_id, "prefill" if step == 0 else "decode",
                append.committed_len, len(tokens), append.page_ids,
            )], num_pages=allocator.num_pages, page_size=allocator.page_size,
                max_context=allocator.max_context)
            output = executor(torch.tensor(tokens, dtype=torch.int64), plan)
            if (output.request_ids != (request_id,)
                    or output.logit_row_indices.device.type != "cpu"
                    or output.logit_row_indices.dtype != torch.int64
                    or not torch.equal(output.logit_row_indices, plan.logit_row_indices)
                    or output.logits.shape != (1, reference_logits.shape[1])
                    or output.logits.dtype != torch.bfloat16):
                raise RuntimeError("Candidate output shape, dtype, or ownership differs")
            candidate = output.logits[0].float().cpu()
            if not bool(torch.isfinite(candidate).all()):
                raise RuntimeError("Candidate logits contain NaN or infinity")
            reference = reference_logits[step].float().cpu()
            difference = (candidate - reference).abs()
            allowed = ABS_TOLERANCE + REL_TOLERANCE * reference.abs()
            greedy = int(candidate.argmax())
            violations = int((difference > allowed).sum())
            top_two = reference.topk(2).values
            allocator.commit(reservation)
            reservation = None
            steps.append({
                "step": step + 1, "phase": "prefill" if step == 0 else "decode",
                "forwarded_tokens": len(tokens),
                "cached_positions_after_forward": allocator.allocation(request_id).committed_len,
                "allocated_pages": len(append.page_ids),
                "reference_greedy_id": expected_id, "candidate_greedy_id": greedy,
                "reference_top_two_margin": float(top_two[0] - top_two[1]),
                "max_abs_logit_error": float(difference.max()),
                "max_error_over_allowed": float((difference / allowed).max()),
                "logit_violations": violations,
                "passed": greedy == expected_id and violations == 0,
            })
    finally:
        if not executor.requires_worker_restart:
            if reservation is not None:
                allocator.abort(reservation)
            if allocator.allocation(request_id) is not None:
                allocator.release(request_id)
    return {"passed": all(row["passed"] for row in steps), "steps": steps}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    if args.output_json.exists() or not args.output_json.parent.is_dir():
        parser.error("--output-json must be a new file in an existing directory")
    fixtures = load_fixtures(args.fixtures)
    reference, tensors = load_reference(args.reference_dir, fixtures)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Candidate validation requires a BF16-capable CUDA GPU")
    software = {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "torch_cuda_build": torch.version.cuda}
    gpu = torch.cuda.get_device_properties(0)
    hardware = {"gpu": gpu.name, "vram_bytes": gpu.total_memory,
                "compute_capability": [gpu.major, gpu.minor]}
    if software != reference["software"] or hardware != reference["hardware"]:
        parser.error("Software or GPU differs from the saved reference run")
    installed = version("flashinfer-python")
    if installed != FLASHINFER_VERSION:
        parser.error(f"Expected flashinfer-python {FLASHINFER_VERSION}, found {installed}")
    driver = driver_metadata()
    if driver["version"] is None:
        parser.error(f"Cannot record installed NVIDIA driver: {driver['error']}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True,
    ).to("cuda:0").eval()
    if model.config.eos_token_id != EOS_TOKEN_ID or model.config.vocab_size != VOCAB_SIZE:
        raise RuntimeError("Pinned model configuration changed")
    largest_target = max(len(f["input_ids"]) + len(s["generated_ids"]) - 1
                         for f, s in zip(fixtures, reference["cases"]))
    if largest_target > model.config.max_position_embeddings:
        raise ValueError("Reference exceeds model context limit")
    num_pages = (largest_target + PAGE_SIZE - 1) // PAGE_SIZE
    pool = PagedKVPool(num_pages=num_pages, device="cuda:0")
    attention = PagedAttention(pool)
    executor = PackedQwen3Model(model, pool, attention)
    report = {
        "model_id": MODEL_ID, "revision": REVISION,
        "execution": "PackedQwen3Model, BF16, paged FlashInfer, one request at a time",
        "comparison": "teacher-forced saved cached HF prefixes; not free-running generation",
        "reference_dir": str(args.reference_dir),
        "software": software, "hardware": hardware, "nvidia_driver": driver,
        "reference_driver_comparison": "unavailable: original reference did not record driver",
        "flashinfer_version": installed, "attention_backend": BACKEND,
        "parameter_storage_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "kv_pool": {"num_pages": num_pages, "page_size": PAGE_SIZE, "payload_bytes": pool.payload_bytes},
        "memory_scope": "Per-case PyTorch peaks include resident weights, fixed KV pool, and workspaces; not whole-device usage",
        "criteria": {"greedy_ids": "exact match at every step",
                     "logits": "abs(candidate - reference) <= 0.125 + 0.02 * abs(reference) for every vocabulary entry"},
        "cases": [],
    }
    for fixture, saved in zip(fixtures, reference["cases"]):
        name = fixture["name"]
        allocator = PageAllocator(num_pages=num_pages, page_size=PAGE_SIZE,
                                  max_context=model.config.max_position_embeddings)
        try:
            torch.cuda.synchronize(pool.device)
            torch.cuda.reset_peak_memory_stats(pool.device)
            result = compare_case(executor, allocator, fixture["input_ids"],
                                  saved["generated_ids"], tensors[name], request_id=name)
            result.update({"name": name,
                           "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(pool.device),
                           "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(pool.device)})
        except Exception as exc:
            report["cases"].append({"name": name, "passed": False,
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "requires_worker_restart": executor.requires_worker_restart})
            break  # No further GPU work after an execution/contract failure.
        report["cases"].append(result)
        print(f"{name}: {'PASS' if result['passed'] else 'FAIL'} ({len(result['steps'])} steps)")
    report["passed"] = (len(report["cases"]) == len(fixtures)
                        and all(case["passed"] for case in report["cases"]))
    with args.output_json.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Saved candidate validation: {args.output_json}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
