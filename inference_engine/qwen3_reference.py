"""Pinned Hugging Face Qwen3 oracle; this is not a serving benchmark."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/qwen3_reference_inputs.json"
MAX_NEW_TOKENS = 16
EOS_TOKEN_ID = 151645


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_fixtures(path: Path) -> list[dict]:
    """Reject input drift before touching model weights or the GPU."""
    fixture = json.loads(path.read_text())
    if fixture["model_id"] != MODEL_ID or fixture["revision"] != REVISION:
        raise ValueError("Fixture model or revision does not match the reference contract")
    if fixture["chat_template"] != {"enable_thinking": False, "add_generation_prompt": True}:
        raise ValueError("Fixture chat-template settings changed")
    cases = fixture["cases"]
    if not cases or len({case["name"] for case in cases}) != len(cases):
        raise ValueError("Fixture cases must be nonempty and uniquely named")
    for case in cases:
        ids = case["input_ids"]
        if not ids or any(not isinstance(token_id, int) or token_id < 0 for token_id in ids):
            raise ValueError(f"Invalid token IDs in {case['name']}")
        prompt_hash = _digest(case["rendered_prompt"].encode("utf-8"))
        ids_hash = _digest(json.dumps(ids, separators=(",", ":")).encode("utf-8"))
        if prompt_hash != case["prompt_utf8_sha256"] or ids_hash != case["token_ids_compact_json_sha256"]:
            raise ValueError(f"Fixture hash mismatch in {case['name']}")
    return cases


@torch.inference_mode()
def run_reference(model, prompt_ids: list[int], *, eos_token_id: int = EOS_TOKEN_ID):
    """Prefill once, then forward only the pending token with Hugging Face KV.

    Each logits row predicts one selected token. The final selected token is
    deliberately not in the cache unless a subsequent forward processes it.
    """
    model_input = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    cache = None
    logits_rows = []
    generated_ids = []
    cache_lengths = []
    for _ in range(MAX_NEW_TOKENS):
        outputs = model(
            input_ids=model_input,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        cache = outputs.past_key_values
        expected_length = len(prompt_ids) + len(generated_ids)
        if cache is None or cache.get_seq_length() != expected_length:
            raise RuntimeError("Reference cache did not advance by the forwarded tokens")
        if len(cache.layers) != model.config.num_hidden_layers:
            raise RuntimeError("Reference cache has the wrong layer count")
        if tuple(outputs.logits.shape) != (1, 1, model.config.vocab_size):
            raise RuntimeError("Reference returned the wrong final-logit shape")
        row = outputs.logits[0, -1].float()
        if not bool(torch.isfinite(row).all().item()):
            raise RuntimeError("Reference logits contain NaN or infinity")
        next_id = int(row.argmax().item())
        logits_rows.append(row.cpu())
        cache_lengths.append(cache.get_seq_length())
        generated_ids.append(next_id)
        if next_id == eos_token_id:
            break
        model_input = torch.tensor([[next_id]], dtype=torch.long, device=model.device)
    return generated_ids, torch.stack(logits_rows), cache_lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be a new path so results cannot be overwritten")
    cases = load_fixtures(args.fixtures)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This BF16 reference requires a BF16-capable CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    if tokenizer.eos_token_id != EOS_TOKEN_ID:
        raise RuntimeError("Pinned tokenizer EOS changed")
    for case in cases:
        encoded = tokenizer.apply_chat_template(
            case["messages"], tokenize=True, add_generation_prompt=True,
            enable_thinking=False,
        )
        if encoded["input_ids"] != case["input_ids"] or encoded["attention_mask"] != [1] * len(case["input_ids"]):
            raise RuntimeError(f"Pinned tokenizer disagrees with fixture {case['name']}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True,
    ).to("cuda:0").eval()
    if model.config.eos_token_id != EOS_TOKEN_ID or model.config.vocab_size != 151936:
        raise RuntimeError("Pinned model configuration changed")

    gpu = torch.cuda.get_device_properties(0)
    report = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "execution": "Hugging Face eager attention, BF16, greedy, cached, unpadded",
        "max_new_tokens": MAX_NEW_TOKENS,
        "eos_token_id": EOS_TOKEN_ID,
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "torch_cuda_build": torch.version.cuda},
        "hardware": {"gpu": gpu.name, "vram_bytes": gpu.total_memory,
                     "compute_capability": [gpu.major, gpu.minor]},
        "parameter_storage_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "cases": [],
    }
    logits_tensors = {}
    for case in cases:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        generated, logits, cache_lengths = run_reference(model, case["input_ids"])
        torch.cuda.synchronize()
        logits_tensors[case["name"]] = logits.contiguous()
        report["cases"].append({
            "name": case["name"], "prompt_tokens": len(case["input_ids"]),
            "prompt_utf8_sha256": case["prompt_utf8_sha256"],
            "token_ids_compact_json_sha256": case["token_ids_compact_json_sha256"],
            "generated_ids": generated, "cached_positions_after_forward": cache_lengths,
            "stop_reason": "eos" if generated[-1] == EOS_TOKEN_ID else "generation limit",
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "logits_tensor": case["name"],
        })
        print(f"{case['name']}: {len(case['input_ids'])} prompt tokens, {len(generated)} generated tokens")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    save_file(logits_tensors, str(args.output_dir / "logits.safetensors"))
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved reference results: {args.output_dir}")


if __name__ == "__main__":
    main()
