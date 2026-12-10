"""Diagnose BF16 cached-versus-full-prefix differences in pinned Hugging Face Qwen3."""

import argparse
import json
import platform
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from inference_engine.qwen3_reference import (
    EOS_TOKEN_ID,
    FIXTURES,
    MAX_NEW_TOKENS,
    MODEL_ID,
    REVISION,
    load_fixtures,
)


ABS_TOLERANCE = 0.125
REL_TOLERANCE = 0.02
DEFAULT_REFERENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks/qwen3_reference_h100_run1"


@torch.inference_mode()
def compare_case(model, prompt_ids: list[int], generated_ids: list[int], cached_logits: torch.Tensor) -> dict:
    """Teacher-force each saved prefix so a greedy mismatch cannot shift later inputs."""
    expected_shape = (len(generated_ids), model.config.vocab_size)
    if not generated_ids or tuple(cached_logits.shape) != expected_shape:
        raise ValueError(f"Saved logits shape must be {expected_shape}")
    if not bool(torch.isfinite(cached_logits).all()):
        raise ValueError("Saved cached logits contain NaN or infinity")

    steps = []
    for step, expected_id in enumerate(generated_ids):
        prefix = prompt_ids + generated_ids[:step]
        input_ids = torch.tensor([prefix], dtype=torch.long, device=model.device)
        outputs = model(input_ids=input_ids, use_cache=False, logits_to_keep=1, return_dict=True)
        if tuple(outputs.logits.shape) != (1, 1, model.config.vocab_size):
            raise RuntimeError("Full-prefix forward returned the wrong logit shape")
        full_logits = outputs.logits[0, -1].float().cpu()
        if not bool(torch.isfinite(full_logits).all()):
            raise RuntimeError("Full-prefix logits contain NaN or infinity")

        reference = cached_logits[step].float().cpu()
        reference_greedy = int(reference.argmax())
        if reference_greedy != expected_id:
            raise ValueError(f"Saved cached logits disagree with generated ID at step {step + 1}")
        difference = (full_logits - reference).abs()
        allowed = ABS_TOLERANCE + REL_TOLERANCE * reference.abs()
        full_greedy = int(full_logits.argmax())
        top_two = reference.topk(2).values
        violations = int((difference > allowed).sum())
        steps.append({
            "step": step + 1,
            "forwarded_tokens": len(prefix),
            "cached_greedy_id": expected_id,
            "full_prefix_greedy_id": full_greedy,
            "reference_top_two_margin": float(top_two[0] - top_two[1]),
            "max_abs_logit_error": float(difference.max()),
            "max_error_over_allowed": float((difference / allowed).max()),
            "logit_violations": violations,
            "passed": full_greedy == expected_id and violations == 0,
        })
    return {"passed": all(step["passed"] for step in steps), "steps": steps}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    if args.output_json.exists() or not args.output_json.parent.is_dir():
        parser.error("--output-json must be a new file in an existing directory")

    cases = load_fixtures(args.fixtures)
    reference = json.loads((args.reference_dir / "results.json").read_text())
    if (reference["model_id"], reference["revision"], reference["max_new_tokens"], reference["eos_token_id"]) != (
        MODEL_ID, REVISION, MAX_NEW_TOKENS, EOS_TOKEN_ID
    ):
        raise ValueError("Saved reference contract differs from this comparison")
    if reference["execution"] != "Hugging Face eager attention, BF16, greedy, cached, unpadded":
        raise ValueError("Saved reference backend or precision differs")
    if [case["name"] for case in cases] != [case["name"] for case in reference["cases"]]:
        raise ValueError("Saved reference cases differ from the fixture suite")
    for fixture, saved in zip(cases, reference["cases"]):
        if (saved["prompt_tokens"] != len(fixture["input_ids"])
                or saved["prompt_utf8_sha256"] != fixture["prompt_utf8_sha256"]
                or saved["token_ids_compact_json_sha256"] != fixture["token_ids_compact_json_sha256"]):
            raise ValueError(f"Saved reference input differs for {fixture['name']}")
        if saved["cached_positions_after_forward"] != list(range(
            len(fixture["input_ids"]), len(fixture["input_ids"]) + len(saved["generated_ids"])
        )):
            raise ValueError(f"Saved cache lengths differ for {fixture['name']}")

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This BF16 comparison requires a BF16-capable CUDA GPU")
    software = {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "torch_cuda_build": torch.version.cuda,
    }
    gpu = torch.cuda.get_device_properties(0)
    hardware = {
        "gpu": gpu.name, "vram_bytes": gpu.total_memory,
        "compute_capability": [gpu.major, gpu.minor],
    }
    if software != reference["software"] or hardware != reference["hardware"]:
        raise ValueError("Software or GPU differs from the saved reference run")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True,
    ).to("cuda:0").eval()
    if model.config.eos_token_id != EOS_TOKEN_ID or model.config.vocab_size != 151936:
        raise RuntimeError("Pinned model configuration changed")

    report = {
        "model_id": MODEL_ID, "revision": REVISION,
        "execution": "Hugging Face eager attention, BF16, full-prefix, unpadded",
        "comparison": "saved cached Hugging Face reference versus fresh full-prefix Hugging Face forwards",
        "purpose": "numerical sensitivity diagnostic; not candidate-engine validation",
        "reference_dir": str(args.reference_dir),
        "software": software, "hardware": hardware,
        "criteria": {
            "greedy_ids": "exact match at every step",
            "logits": "abs(full_prefix - cached) <= 0.125 + 0.02 * abs(cached) for every vocabulary entry",
        },
        "cases": [],
    }
    with safe_open(args.reference_dir / "logits.safetensors", framework="pt", device="cpu") as tensors:
        if set(tensors.keys()) != {case["name"] for case in cases}:
            raise ValueError("Saved logits tensor names differ from the fixture suite")
        for fixture, saved in zip(cases, reference["cases"]):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            result = compare_case(
                model, fixture["input_ids"], saved["generated_ids"],
                tensors.get_tensor(saved["logits_tensor"]),
            )
            torch.cuda.synchronize()
            result.update({"name": fixture["name"], "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()})
            report["cases"].append(result)
            print(f"{fixture['name']}: {'PASS' if result['passed'] else 'FAIL'} ({len(result['steps'])} steps)")

    report["passed"] = all(case["passed"] for case in report["cases"])
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved full-prefix diagnostic: {args.output_json}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
