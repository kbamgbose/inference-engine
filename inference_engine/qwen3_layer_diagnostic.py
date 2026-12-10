"""Locate cached/full-prefix divergence at Qwen3's second-token forward."""

import argparse
from contextlib import contextmanager
import json
import platform
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from inference_engine.qwen3_cache_parity import DEFAULT_REFERENCE_DIR
from inference_engine.qwen3_reference import MODEL_ID, REVISION, load_fixtures, FIXTURES


def _mask_summary(mask: torch.Tensor | None) -> dict:
    if mask is None:
        return {"shape": None, "visible_key_indices": None}
    shape = list(mask.shape)
    if mask.ndim != 4 or mask.shape[0] != 1 or mask.shape[1] != 1:
        raise ValueError(f"Expected one additive attention mask [1, 1, Q, K], got {shape}")
    # In the eager additive mask, zero leaves an attention score unchanged.
    last_query = mask[0, 0, -1]
    return {
        "shape": shape,
        "visible_key_indices": torch.nonzero(last_query == 0).flatten().tolist(),
    }


@contextmanager
def capture_layer0_components(model):
    """Observe pre-RoPE projections and the attention result without changing the forward."""
    layer = model.model.layers[0]
    components = {}
    handles = []

    def output_hook(name):
        def capture(_module, _args, output):
            components[name] = output.detach().float().cpu().clone()
        return capture

    def input_hook(name):
        def capture(_module, args):
            components[name] = args[0].detach().float().cpu().clone()
        return capture

    try:
        handles.append(layer.input_layernorm.register_forward_hook(output_hook("attention_input")))
        handles.append(layer.self_attn.q_norm.register_forward_hook(output_hook("query_pre_rope")))
        handles.append(layer.self_attn.k_norm.register_forward_hook(output_hook("key_pre_rope")))
        handles.append(layer.self_attn.v_proj.register_forward_hook(output_hook("value")))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(input_hook("attention_output")))
        handles.append(layer.self_attn.o_proj.register_forward_hook(output_hook("attention_projection")))
        handles.append(layer.post_attention_layernorm.register_forward_pre_hook(input_hook("post_attention_residual")))
        handles.append(layer.post_attention_layernorm.register_forward_hook(output_hook("mlp_input")))
        handles.append(layer.mlp.register_forward_hook(output_hook("mlp_output")))
        yield components
    finally:
        for handle in handles:
            handle.remove()
    if set(components) != {
        "attention_input", "query_pre_rope", "key_pre_rope", "value", "attention_output",
        "attention_projection", "post_attention_residual", "mlp_input", "mlp_output",
    }:
        raise RuntimeError("Layer-0 hooks did not capture every component")


def compare_layer0_components(prefill: dict, cached: dict, full: dict, prompt_length: int) -> dict:
    """Compare identical logical token positions, irrespective of forward shape."""
    expected_lengths = (prompt_length, 1, prompt_length + 1)
    for name in prefill:
        lengths = tuple(run[name].shape[1] for run in (prefill, cached, full))
        if lengths != expected_lengths:
            raise ValueError(f"Unexpected token dimensions for {name}: {lengths}")

    def difference(left: torch.Tensor, right: torch.Tensor) -> dict:
        if left.shape != right.shape:
            raise ValueError(f"Cannot compare component shapes {tuple(left.shape)} and {tuple(right.shape)}")
        delta = (left - right).abs()
        return {"max_abs_error": float(delta.max()), "differing_elements": int(torch.count_nonzero(delta))}

    return {
        "pending_attention_input": difference(cached["attention_input"][0, 0], full["attention_input"][0, -1]),
        "pending_query_pre_rope": difference(cached["query_pre_rope"][0, 0], full["query_pre_rope"][0, -1]),
        "pending_key_pre_rope": difference(cached["key_pre_rope"][0, 0], full["key_pre_rope"][0, -1]),
        "pending_value": difference(cached["value"][0, 0], full["value"][0, -1]),
        "historical_keys_pre_rope": difference(prefill["key_pre_rope"][0], full["key_pre_rope"][0, :prompt_length]),
        "historical_values": difference(prefill["value"][0], full["value"][0, :prompt_length]),
        "pending_attention_output_pre_projection": difference(
            cached["attention_output"][0, 0], full["attention_output"][0, -1]
        ),
        "pending_attention_projection": difference(
            cached["attention_projection"][0, 0], full["attention_projection"][0, -1]
        ),
        "pending_post_attention_residual": difference(
            cached["post_attention_residual"][0, 0], full["post_attention_residual"][0, -1]
        ),
        "pending_mlp_input": difference(cached["mlp_input"][0, 0], full["mlp_input"][0, -1]),
        "pending_mlp_output": difference(cached["mlp_output"][0, 0], full["mlp_output"][0, -1]),
    }


@torch.inference_mode()
def capture_last_token_layers(model, input_ids: torch.Tensor, *, cache=None, use_cache=False):
    """Capture layer boundaries for one forward, without retaining full-prefix states."""
    layers = model.model.layers
    captured: dict[int, dict] = {index: {} for index in range(len(layers))}
    handles = []

    def pre_hook(index):
        def capture(_module, args, kwargs):
            hidden = args[0]
            if hidden.ndim != 3 or hidden.shape[0] != 1:
                raise ValueError("Expected one sequence of [batch, tokens, hidden] states")
            positions = kwargs["position_ids"]
            captured[index]["input"] = hidden[0, -1].detach().float().cpu().clone()
            captured[index]["position"] = int(positions[0, -1])
            captured[index]["mask"] = _mask_summary(kwargs["attention_mask"])
        return capture

    def post_hook(index):
        def capture(_module, _args, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError("Expected each Qwen3 decoder layer to return a tensor")
            captured[index]["output"] = output[0, -1].detach().float().cpu().clone()
        return capture

    try:
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(pre_hook(index), with_kwargs=True))
            handles.append(layer.register_forward_hook(post_hook(index)))
        result = model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=use_cache,
            logits_to_keep=1,
            return_dict=True,
        )
    finally:
        for handle in handles:
            handle.remove()
    if any(set(row) != {"input", "position", "mask", "output"} for row in captured.values()):
        raise RuntimeError("A decoder-layer hook did not capture all expected values")
    return result, captured


def compare_layers(cached: dict[int, dict], full: dict[int, dict]) -> dict:
    if cached.keys() != full.keys():
        raise ValueError("Cached and full-prefix runs captured different layers")
    rows = []
    for index in cached:
        row = {"layer": index}
        for boundary in ("input", "output"):
            difference = (cached[index][boundary] - full[index][boundary]).abs()
            row[f"{boundary}_max_abs_error"] = float(difference.max())
            row[f"{boundary}_differing_elements"] = int(torch.count_nonzero(difference))
        row["cached_position"] = cached[index]["position"]
        row["full_prefix_position"] = full[index]["position"]
        row["cached_mask"] = cached[index]["mask"]
        row["full_prefix_mask"] = full[index]["mask"]
        rows.append(row)
    first = next((row["layer"] for row in rows if row["output_differing_elements"]), None)
    return {"first_layer_with_nonidentical_output": first, "layers": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    if args.output_json.exists() or not args.output_json.parent.is_dir():
        parser.error("--output-json must be a new file in an existing directory")
    fixture = next(case for case in load_fixtures(FIXTURES) if case["name"] == "short")
    reference = json.loads((args.reference_dir / "results.json").read_text())
    saved = next(case for case in reference["cases"] if case["name"] == "short")
    if (reference["model_id"], reference["revision"], saved["prompt_tokens"],
            saved["token_ids_compact_json_sha256"]) != (
                MODEL_ID, REVISION, len(fixture["input_ids"]), fixture["token_ids_compact_json_sha256"]):
        raise ValueError("Saved reference does not match the pinned short fixture")
    if reference["execution"] != "Hugging Face eager attention, BF16, greedy, cached, unpadded":
        raise ValueError("Saved reference execution mode changed")
    if len(saved["generated_ids"]) < 2:
        raise ValueError("Saved short case lacks a second token")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This diagnostic requires a BF16-capable CUDA GPU")

    gpu = torch.cuda.get_device_properties(0)
    software = {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "torch_cuda_build": torch.version.cuda}
    hardware = {"gpu": gpu.name, "vram_bytes": gpu.total_memory,
                "compute_capability": [gpu.major, gpu.minor]}
    if software != reference["software"] or hardware != reference["hardware"]:
        raise ValueError("Software or GPU differs from the saved reference run")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True,
    ).to("cuda:0").eval()
    prompt_ids = fixture["input_ids"]
    first_id = saved["generated_ids"][0]
    with torch.inference_mode():
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        with capture_layer0_components(model) as prefill_components:
            prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1, return_dict=True)
        cache = prefill.past_key_values
        if int(prefill.logits[0, -1].argmax()) != first_id or cache.get_seq_length() != len(prompt_ids):
            raise RuntimeError("Prefill does not reproduce the saved first token and cache length")
        pending = torch.tensor([[first_id]], dtype=torch.long, device=model.device)
        with capture_layer0_components(model) as cached_components:
            cached_result, cached_layers = capture_last_token_layers(model, pending, cache=cache, use_cache=True)
        full_prefix = torch.tensor([prompt_ids + [first_id]], dtype=torch.long, device=model.device)
        with capture_layer0_components(model) as full_components:
            full_result, full_layers = capture_last_token_layers(model, full_prefix)
        if cached_result.past_key_values.get_seq_length() != len(prompt_ids) + 1:
            raise RuntimeError("Cached decode did not append the pending token")
        cached_logits = cached_result.logits[0, -1].float().cpu()
        full_logits = full_result.logits[0, -1].float().cpu()
    with safe_open(args.reference_dir / "logits.safetensors", framework="pt", device="cpu") as tensors:
        saved_logits = tensors.get_tensor(saved["logits_tensor"])[1].float()

    layer_report = compare_layers(cached_layers, full_layers)
    report = {
        "model_id": MODEL_ID, "revision": REVISION,
        "case": "short", "step": 2, "prompt_tokens": len(prompt_ids),
        "pending_token_id": first_id, "software": software, "hardware": hardware,
        "cached_greedy_id": int(cached_logits.argmax()),
        "full_prefix_greedy_id": int(full_logits.argmax()),
        "cached_vs_saved_max_abs_logit_error": float((cached_logits - saved_logits).abs().max()),
        "cached_vs_full_max_abs_logit_error": float((cached_logits - full_logits).abs().max()),
        "layer0_components": compare_layer0_components(
            prefill_components, cached_components, full_components, len(prompt_ids)
        ),
        **layer_report,
    }
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"First layer with nonidentical output: {report['first_layer_with_nonidentical_output']}")
    print(f"Saved diagnostic: {args.output_json}")


if __name__ == "__main__":
    main()
