"""Small, equal-length fixed-batch generation experiments."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

from inference_engine.batch_inputs import pack_equal_length_prompts
from inference_engine.batch_state import BatchProgress
from inference_engine.generate_naive import decode_step, prefill


def prefill_batch_once(model, prompt_batch: torch.Tensor) -> tuple[torch.Tensor, object]:
    """Run one unpadded prefill and select one greedy token per request.

    `prompt_batch` is [B, P] with B, P >= 1 and no padding. The returned IDs
    are [B, 1] on the same device; the cache retains all B prompt prefixes.
    The caller provides an evaluation-mode model and owns the returned cache.
    """
    if prompt_batch.ndim != 2 or min(prompt_batch.shape) == 0:
        raise ValueError("Expected nonempty token IDs with shape [batch, prompt]")
    if prompt_batch.dtype != torch.long:
        raise TypeError("Token IDs must have torch.long dtype")
    if prompt_batch.shape[1] >= model.config.max_position_embeddings:
        raise ValueError("Prompt leaves no context position for a generated token")

    with torch.inference_mode():
        outputs = prefill(model, prompt_batch)
        logits = outputs.logits
        expected_shape = (
            prompt_batch.shape[0], prompt_batch.shape[1], model.config.vocab_size
        )
        assert tuple(logits.shape) == expected_shape
        next_token_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)

    cache = outputs.past_key_values
    assert cache is not None
    assert cache.get_seq_length() == prompt_batch.shape[1]
    return next_token_ids, cache


def split_dynamic_cache_rows(cache: DynamicCache) -> tuple[DynamicCache, ...]:
    """Give each row of a plain GPT-2 DynamicCache independent KV storage.

    Copies keys and values on their current device. Sliding, static, offloaded,
    and hybrid caches need different handling and are deliberately unsupported.
    """
    if not isinstance(cache, DynamicCache) or not cache.layers:
        raise TypeError("Expected a populated DynamicCache")
    if cache.offloading or any(type(layer) is not DynamicLayer for layer in cache.layers):
        raise TypeError("Only non-offloaded, plain DynamicCache layers are supported")
    batch_size = cache.layers[0].keys.shape[0]
    if any(
        layer.keys.shape[0] != batch_size or layer.values.shape[0] != batch_size
        for layer in cache.layers
    ):
        raise ValueError("Cache layers disagree on batch size")
    return tuple(
        DynamicCache(
            (layer.keys[row:row + 1].clone(), layer.values[row:row + 1].clone())
            for layer in cache.layers
        )
        for row in range(batch_size)
    )


def decode_batch_once(
    model, token_ids: torch.Tensor, cache: object
) -> tuple[torch.Tensor, object]:
    """Forward one selected token per fixed row and select the following IDs.

    `token_ids` is [B, 1] and has not yet been forwarded into `cache`. The cache
    grows by one position; the returned [B, 1] IDs are not yet in the cache.
    All original rows stay in the same order. A finished row may be forwarded
    while others continue, but its selected IDs must be ignored by the caller.
    """
    if token_ids.ndim != 2 or token_ids.shape[0] == 0 or token_ids.shape[1] != 1:
        raise ValueError("Expected one token per fixed row with shape [batch, 1]")
    if token_ids.dtype != torch.long:
        raise TypeError("Token IDs must have torch.long dtype")
    if cache is None or cache.layers[0].keys.shape[0] != token_ids.shape[0]:
        raise ValueError("Cache rows must match token rows")

    cached_length = cache.get_seq_length()
    if cached_length + 1 >= model.config.max_position_embeddings:
        raise ValueError("No context position remains for another generated token")

    with torch.inference_mode():
        outputs = decode_step(model, token_ids, cache)
        assert tuple(outputs.logits.shape) == (
            token_ids.shape[0], 1, model.config.vocab_size
        )
        next_token_ids = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    updated_cache = outputs.past_key_values
    assert updated_cache is not None
    assert updated_cache.get_seq_length() == cached_length + 1
    return next_token_ids, updated_cache


def generate_fixed_batch(
    model, prompt_batch: torch.Tensor, *, max_new_tokens: int, eos_token_id: int | None
) -> tuple[BatchProgress, object | None]:
    """Greedily generate for one fixed, equal-length batch without replacing rows.

    The model must be in evaluation mode. Inputs are nonempty, unpadded [B, P]
    token IDs on the model device. Finished rows keep their cache slots until
    every request ends; their later selected IDs are discarded.
    """
    if prompt_batch.ndim != 2 or min(prompt_batch.shape) == 0:
        raise ValueError("Expected nonempty token IDs with shape [batch, prompt]")
    if prompt_batch.dtype != torch.long:
        raise TypeError("Token IDs must have torch.long dtype")

    batch_size, prompt_length = prompt_batch.shape
    progress = BatchProgress.start(
        batch_size, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id
    )
    cache = None
    selected_ids = None

    for step in range(max_new_tokens):
        if prompt_length + step >= model.config.max_position_embeddings:
            progress.finish_active("context limit")
            break
        if step == 0:
            selected_ids, cache = prefill_batch_once(model, prompt_batch)
        else:
            selected_ids, cache = decode_batch_once(model, selected_ids, cache)

        # One device-to-host transfer per iteration makes stop decisions visible
        # to Python; on CUDA this synchronizes with the preceding GPU work.
        progress.record(selected_ids[:, 0].tolist())
        if not any(progress.active_mask):
            break

    return progress, cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Equal-length fixed-batch greedy generation")
    parser.add_argument(
        "--prompt", action="append", required=True,
        help="One request; repeat --prompt to add rows to the fixed batch",
    )
    parser.add_argument(
        "--revision", default="main",
        help="Shared model/tokenizer revision; pin a commit for reproducibility",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=10,
        help="Maximum generated tokens per request, including EOS (default: 10)",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda", "mps"), default="cpu",
        help="Execution backend (default: cpu)",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS was requested but is not available")

    model_id = "openai-community/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=args.revision)
    prompt_rows = [
        tokenizer.encode(prompt, add_special_tokens=False) for prompt in args.prompt
    ]
    try:
        prompt_batch = pack_equal_length_prompts(prompt_rows, device="cpu")
    except ValueError as error:
        parser.error(str(error))

    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=args.revision, dtype=torch.float32, use_safetensors=True,
    ).to(args.device)
    model.eval()
    prompt_batch = prompt_batch.to(model.device)
    progress, _cache = generate_fixed_batch(
        model, prompt_batch,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
    )

    print(f"Model: {model_id}")
    print(f"Device: {model.device}")
    print(f"Batch size: {len(prompt_rows)}")
    print(f"Prompt length per request: {prompt_batch.shape[1]} tokens")
    for row_index, (prompt_ids, generated_ids, stop_reason) in enumerate(
        zip(prompt_rows, progress.generated_ids, progress.stop_reasons), start=1
    ):
        output_text = tokenizer.decode(
            prompt_ids + generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        print(f"Request {row_index}:")
        print(f"  Prompt: {args.prompt[row_index - 1]}")
        print(f"  Generated token IDs: {generated_ids}")
        print(f"  Generated length: {len(generated_ids)} tokens")
        print(f"  Stop reason: {stop_reason}")
        print(f"  Output: {output_text}")


if __name__ == "__main__":
    main()
