"""Measure packed/HF numerical agreement on saved cached HF prefixes, not latency."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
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
JS_LIMIT = 1e-4
TOP20_LOGPROB_LIMIT = 0.15
CENTERED_P99_LIMIT = 0.25
GREEDY_MARGIN = 0.25


def comparison_criteria() -> dict:
    """Explicit, provisional policy; calibration never silently changes thresholds."""
    return {
        "version": "distribution-v1",
        "status": "provisional user-proposed gates; HF calibration pending",
        "dtype": "FP32 logits and metric arithmetic, CPU",
        "probability_convention": "full-vocabulary softmax at temperature 1; natural logs (nats)",
        "js_divergence": {"operator": "<", "threshold": JS_LIMIT},
        "top20_log_softmax_max_abs_diff": {"operator": "<=", "threshold": TOP20_LOGPROB_LIMIT,
                                           "selection": "top min(20, vocab_size) reference logits"},
        "centered_logit_p99_abs_diff": {"operator": "<=", "threshold": CENTERED_P99_LIMIT,
                                        "quantile": "linear interpolation; each vector centered by its own mean"},
        "greedy_ids": {"hard_failure_when_mismatch_and_reference_margin_gt": GREEDY_MARGIN,
                       "near_tie_mismatch": "warning only for greedy gate; all numerical gates still apply"},
        "diagnostic_only": ["kl_reference_to_candidate", "max_abs_logit_error",
                            "max_error_over_allowed", "logit_violations", "centered_logit_max_abs_diff"],
        "legacy_raw_logit_bound": "abs(candidate-reference) <= 0.125 + 0.02*abs(reference)",
    }


@torch.inference_mode()
def compare_logits(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    """Reduce two vectors to JSON scalars before discarding them.

    JS uses logaddexp for the mixture, avoiding log(0) in underflowed tails.
    Top-20 log probabilities use the full-vocabulary normalizer, not a softmax
    over just 20 tokens. Tiny negative KL/JS reduction roundoff is clamped to 0.
    """
    candidate, reference = candidate.float().cpu(), reference.float().cpu()
    if (reference.ndim != 1 or candidate.shape != reference.shape or reference.numel() < 2
            or not bool(torch.isfinite(reference).all())
            or not bool(torch.isfinite(candidate).all())):
        raise ValueError("Expected matching finite logit vectors with at least two entries")
    ref_logp, cand_logp = reference.log_softmax(0), candidate.log_softmax(0)
    ref_p, cand_p = ref_logp.exp(), cand_logp.exp()
    mixture_logp = torch.logaddexp(ref_logp, cand_logp) - math.log(2)
    kl = (ref_p * (ref_logp - cand_logp)).sum().clamp_min(0)
    js = (0.5 * ((ref_p * (ref_logp - mixture_logp)).sum()
                 + (cand_p * (cand_logp - mixture_logp)).sum())).clamp_min(0)
    top = reference.topk(min(20, reference.numel()))
    top_diff = (cand_logp[top.indices] - ref_logp[top.indices]).abs().max()
    centered_diff = ((candidate - candidate.mean()) - (reference - reference.mean())).abs()
    p99 = torch.quantile(centered_diff, 0.99, interpolation="linear")
    difference = (candidate - reference).abs()
    allowed = ABS_TOLERANCE + REL_TOLERANCE * reference.abs()
    margin = float(top.values[0] - top.values[1])
    ref_id, cand_id = int(reference.argmax()), int(candidate.argmax())
    match = ref_id == cand_id
    near_tie = margin <= GREEDY_MARGIN
    gates = {
        "js_divergence": float(js) < JS_LIMIT,
        "top20_log_softmax": float(top_diff) <= TOP20_LOGPROB_LIMIT,
        "centered_logit_p99": float(p99) <= CENTERED_P99_LIMIT,
        "greedy_margin": match or near_tie,
    }
    metrics = {
        "reference_greedy_id": ref_id, "candidate_greedy_id": cand_id,
        "reference_top_two_margin": margin, "greedy_match": match,
        "reference_near_tie": near_tie,
        "warnings": ["near_tie_greedy_mismatch"] if not match and near_tie else [],
        "kl_reference_to_candidate": float(kl), "js_divergence": float(js),
        "top20_count": top.indices.numel(),
        "top20_log_softmax_max_abs_diff": float(top_diff),
        "centered_logit_p99_abs_diff": float(p99),
        "centered_logit_max_abs_diff": float(centered_diff.max()),
        "max_abs_logit_error": float(difference.max()),
        "max_error_over_allowed": float((difference / allowed).max()),
        "logit_violations": int((difference > allowed).sum()),
        "gate_passed": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "passed": all(gates.values()),
    }
    if any(isinstance(value, float) and not math.isfinite(value) for value in metrics.values()):
        raise ValueError("Nonfinite comparison metric")
    return metrics


def summarize_cases(cases: list[dict]) -> dict:
    """Expose observed calibration maxima without promoting them to thresholds."""
    rows = [row for case in cases for row in case.get("steps", [])]
    return {
        "measured_steps": len(rows),
        "greedy_matches": sum(row["greedy_match"] for row in rows),
        "non_near_tie_steps": sum(not row["reference_near_tie"] for row in rows),
        "non_near_tie_greedy_matches": sum(row["greedy_match"] and not row["reference_near_tie"]
                                           for row in rows),
        "near_tie_greedy_warnings": sum(bool(row["warnings"]) for row in rows),
        "failed_steps": sum(not row["passed"] for row in rows),
        "gate_failure_counts": {gate: sum(not row["gate_passed"][gate] for row in rows)
                                for gate in ("js_divergence", "top20_log_softmax",
                                             "centered_logit_p99", "greedy_margin")},
        "observed_maxima": {key: max((row[key] for row in rows), default=None) for key in (
            "kl_reference_to_candidate", "js_divergence", "top20_log_softmax_max_abs_diff",
            "centered_logit_p99_abs_diff", "centered_logit_max_abs_diff", "max_abs_logit_error")},
    }


def validate_replay(prompt_ids, generated_ids, reference_logits):
    if (not prompt_ids or not generated_ids or reference_logits.ndim != 2
            or reference_logits.shape[0] != len(generated_ids)
            or not bool(torch.isfinite(reference_logits).all())
            or reference_logits.argmax(dim=-1).tolist() != generated_ids):
        raise ValueError("Invalid reference logits or token sequence")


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
                 *, request_id: str, hf_fused_logits: torch.Tensor | None = None) -> dict:
    """Replay one isolated request; a greedy mismatch never changes later inputs.

    The executor establishes completion. Numerical mismatches still commit the
    completed append in this diagnostic so later fixed prefixes can be checked.
    Execution failures abort only when completion is known; a failed worker
    retains its reservation and must not reuse pages.
    """
    validate_replay(prompt_ids, generated_ids, reference_logits)
    if hf_fused_logits is not None and (
            hf_fused_logits.shape != reference_logits.shape
            or not bool(torch.isfinite(hf_fused_logits).all())):
        raise ValueError("HF fused logits must be finite and match the saved reference shape")
    steps, fused_steps = [], []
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
            metrics = compare_logits(candidate, reference_logits[step])
            # Inputs still come from saved eager tokens; fused argmax may differ.
            fused_metrics = (compare_logits(candidate, hf_fused_logits[step])
                             if hf_fused_logits is not None else None)
            allocator.commit(reservation)
            reservation = None
            steps.append({
                "step": step + 1, "phase": "prefill" if step == 0 else "decode",
                "forwarded_tokens": len(tokens),
                "cached_positions_after_forward": allocator.allocation(request_id).committed_len,
                "allocated_pages": len(append.page_ids),
                **metrics,
            })
            if fused_metrics is not None:
                fused_steps.append({"step": step + 1, "phase": steps[-1]["phase"],
                                    "forwarded_tokens": len(tokens), **fused_metrics})
            del output, candidate
    finally:
        if not executor.requires_worker_restart:
            if reservation is not None:
                allocator.abort(reservation)
            if allocator.allocation(request_id) is not None:
                allocator.release(request_id)
    result = {"passed": all(row["passed"] for row in steps), "steps": steps}
    if hf_fused_logits is not None:
        result["candidate_vs_hf_fused"] = {
            "passed": all(row["passed"] for row in fused_steps), "steps": fused_steps,
        }
    return result


@torch.inference_mode()
def compare_hf_case(model, prompt_ids, generated_ids, reference_logits, *, cached: bool,
                    capture_logits: list[torch.Tensor] | None = None) -> dict:
    """Measure HF repeatability or full-prefix sensitivity with the identical metrics.

    Both modes teacher-force saved tokens, even after a near-tie disagreement.
    A cached rerun measures repeatability; full-prefix versus cached measures
    shape-dependent sensitivity, not a universal error budget for other kernels.
    """
    validate_replay(prompt_ids, generated_ids, reference_logits)
    steps, cache = [], None
    for step in range(len(generated_ids)):
        tokens = (prompt_ids if step == 0 else [generated_ids[step - 1]]) if cached else (
            prompt_ids + generated_ids[:step])
        kwargs = {"past_key_values": cache} if cached else {}
        outputs = model(input_ids=torch.tensor([tokens], dtype=torch.int64, device=model.device),
                        use_cache=cached, logits_to_keep=1, return_dict=True, **kwargs)
        if (outputs.logits.shape != (1, 1, reference_logits.shape[1])
                or outputs.logits.dtype != torch.bfloat16):
            raise RuntimeError("HF output shape or dtype differs")
        if cached:
            cache = outputs.past_key_values
            if cache is None or cache.get_seq_length() != len(prompt_ids) + step:
                raise RuntimeError("HF cache did not advance by the forwarded tokens")
        row = outputs.logits[0, -1].float().cpu()
        metrics = compare_logits(row, reference_logits[step])
        if capture_logits is not None:
            capture_logits.append(row.clone())
        steps.append({"step": step + 1,
                      "phase": ("prefill" if step == 0 else "decode") if cached else "full_prefix",
                      "forwarded_tokens": len(tokens),
                      "cached_positions_after_forward": cache.get_seq_length() if cached else None,
                      **metrics})
        del outputs, row
    return {"passed": all(row["passed"] for row in steps), "steps": steps}


def compare_hf_fused_case(model, prompt_ids, generated_ids, reference_logits):
    """Require HF SDPA plus FlashAttention only; restore backend flags on exit.

    CPU logits survive only until the paired candidate run finishes. The HF
    cache is local to compare_hf_case and is released before candidate execution.
    An unsupported kernel is an execution failure, never an eager/math fallback.
    """
    if (model.config._attn_implementation != "sdpa"
            or any(layer.self_attn.config._attn_implementation != "sdpa"
                   for layer in model.model.layers)):
        raise ValueError("Fused HF control requires SDPA in every layer")
    rows = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = compare_hf_case(model, prompt_ids, generated_ids, reference_logits,
                                 cached=True, capture_logits=rows)
    return result, torch.stack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--mode", choices=("candidate", "hf-cached", "hf-full-prefix", "medium-fused"),
                        default="candidate",
                        help="Standard comparisons, or all medium steps with HF forced FlashAttention and candidate")
    args = parser.parse_args()
    if args.output_json.exists() or not args.output_json.parent.is_dir():
        parser.error("--output-json must be a new file in an existing directory")
    fixtures = load_fixtures(args.fixtures)
    reference, tensors = load_reference(args.reference_dir, fixtures)
    fused = args.mode == "medium-fused"
    pairs = list(zip(fixtures, reference["cases"]))
    if fused:
        pairs = [(fixture, saved) for fixture, saved in pairs if fixture["name"] == "medium"]
        if len(pairs) != 1:
            parser.error("--mode medium-fused requires exactly one medium fixture")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Candidate validation requires a BF16-capable CUDA GPU")
    software = {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "torch_cuda_build": torch.version.cuda}
    gpu = torch.cuda.get_device_properties(0)
    hardware = {"gpu": gpu.name, "vram_bytes": gpu.total_memory,
                "compute_capability": [gpu.major, gpu.minor]}
    if software != reference["software"] or hardware != reference["hardware"]:
        parser.error("Software or GPU differs from the saved reference run")
    uses_candidate = args.mode == "candidate" or fused
    installed = version("flashinfer-python") if uses_candidate else None
    if uses_candidate and installed != FLASHINFER_VERSION:
        parser.error(f"Expected flashinfer-python {FLASHINFER_VERSION}, found {installed}")
    driver = driver_metadata()
    if driver["version"] is None:
        parser.error(f"Cannot record installed NVIDIA driver: {driver['error']}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16,
        attn_implementation="sdpa" if fused else "eager", use_safetensors=True,
    ).to("cuda:0").eval()
    if model.config.eos_token_id != EOS_TOKEN_ID or model.config.vocab_size != VOCAB_SIZE:
        raise RuntimeError("Pinned model configuration changed")
    largest_target = max(len(f["input_ids"]) + len(s["generated_ids"]) - 1
                         for f, s in pairs)
    if largest_target > model.config.max_position_embeddings:
        raise ValueError("Reference exceeds model context limit")
    num_pages = (largest_target + PAGE_SIZE - 1) // PAGE_SIZE
    pool = executor = None
    if uses_candidate:
        pool = PagedKVPool(num_pages=num_pages, device="cuda:0")
        attention = PagedAttention(pool)
        executor = PackedQwen3Model(model, pool, attention)
    device = torch.device("cuda:0")
    report = {
        "schema_version": 3 if fused else 2, "mode": args.mode,
        "model_id": MODEL_ID, "revision": REVISION,
        "execution": ("HF cached SDPA/FLASH_ATTENTION, then PackedQwen3Model/FlashInfer fa2, BF16" if fused else
                      "PackedQwen3Model, BF16, paged FlashInfer, one request at a time" if executor else
                      f"Hugging Face eager attention, BF16, {args.mode}, unpadded"),
        "comparison": "teacher-forced saved cached HF prefixes; not free-running generation",
        "purpose": {"candidate": "candidate validation under provisional distribution gates",
                    "hf-cached": "HF cached repeatability control",
                    "hf-full-prefix": "HF full-prefix versus cached numerical sensitivity; not candidate validation",
                    "medium-fused": "full medium replay with direct fused-versus-fused comparison; no identical-kernel claim"}[args.mode],
        "reference_dir": str(args.reference_dir),
        "software": software, "hardware": hardware, "nvidia_driver": driver,
        "reference_driver_comparison": "unavailable: original reference did not record driver",
        "flashinfer_version": installed, "attention_backend": BACKEND if executor else "eager",
        "parameter_storage_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "kv_pool": {"num_pages": num_pages, "page_size": PAGE_SIZE, "payload_bytes": pool.payload_bytes} if pool else None,
        "memory_scope": ("Per-case PyTorch peaks include resident weights, fixed KV pool, and workspaces; not whole-device usage"
                         if pool else "Per-case PyTorch peaks include resident HF weights and intermediates/cache; not whole-device usage"),
        "criteria": comparison_criteria(),
        "cases": [],
    }
    if fused:
        report["hf_control_backend"] = {"transformers": "sdpa", "pytorch": "FLASH_ATTENTION",
                                         "fallback_allowed": False}
        report["primary_comparison"] = "candidate_vs_saved_eager"
        report["pairwise_reference_rule"] = "Each pair uses its own reference for top-20 selection, KL direction, and greedy margin"
        report["memory_scope"] = "Combined HF control plus candidate per-case PyTorch peaks, including shared weights, fixed pool/workspaces; not a performance comparison"
    for fixture, saved in pairs:
        name = fixture["name"]
        hf_result = hf_logits = None
        try:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            if fused:
                hf_result, hf_logits = compare_hf_fused_case(
                    model, fixture["input_ids"], saved["generated_ids"], tensors[name])
            if executor:
                allocator = PageAllocator(num_pages=num_pages, page_size=PAGE_SIZE,
                                          max_context=model.config.max_position_embeddings)
                extra = {"hf_fused_logits": hf_logits} if fused else {}
                result = compare_case(executor, allocator, fixture["input_ids"],
                                      saved["generated_ids"], tensors[name], request_id=name, **extra)
                if fused:
                    result["hf_fused_vs_saved_eager"] = hf_result
                    hf_logits = None
            else:
                result = compare_hf_case(model, fixture["input_ids"], saved["generated_ids"],
                                         tensors[name], cached=args.mode == "hf-cached")
            torch.cuda.synchronize(device)
            result.update({"name": name,
                           "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
                           "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)})
        except Exception as exc:
            report["cases"].append({"name": name, "passed": False,
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "requires_worker_restart": executor.requires_worker_restart if executor else None})
            if hf_result is not None:
                report["cases"][-1]["hf_fused_vs_saved_eager"] = hf_result
            break  # No further GPU work after an execution/contract failure.
        report["cases"].append(result)
        warnings = sum(bool(row["warnings"]) for row in result["steps"])
        status = ("PASS WITH WARNINGS" if warnings else "PASS") if result["passed"] else "FAIL"
        label = f"{name} candidate_vs_saved_eager" if fused else name
        print(f"{label}: {status} ({len(result['steps'])} steps; {warnings} near-tie warnings)")
    report["summary"] = summarize_cases(report["cases"])
    report["passed"] = (len(report["cases"]) == len(pairs)
                        and all(case["passed"] for case in report["cases"]))
    if fused:
        report["comparison_summaries"] = {"candidate_vs_saved_eager": report["summary"]}
        report["comparison_passed"] = {"candidate_vs_saved_eager": report["passed"]}
        for key in ("hf_fused_vs_saved_eager", "candidate_vs_hf_fused"):
            cases = [case[key] for case in report["cases"] if key in case]
            report["comparison_summaries"][key] = summarize_cases(cases)
            report["comparison_passed"][key] = len(cases) == len(pairs) and all(c["passed"] for c in cases)
            print(f"{key}: {'PASS' if report['comparison_passed'][key] else 'FAIL or incomplete'}")
        report["passed"] = all(report["comparison_passed"].values())
        report["overall_pass_rule"] = "All three comparisons pass provisional gates; inspect each comparison separately"
    with args.output_json.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Saved {args.mode} comparison: {args.output_json}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
