"""Packed Qwen3 layers and a synchronous single-forward model executor.

The model executor owns RoPE/metadata preparation, attention planning, and GPU
completion. Its caller owns reservation, token packing, and commit/abort. No HF
DecoderLayer.forward or HF cache is used here. CPU execution requires test
doubles for the paged adapters.
"""

from dataclasses import dataclass

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from inference_engine.paged_attention import PagedAttention
from inference_engine.forward_plan import ForwardPlan
from inference_engine.paged_kv import AppendMetadata, PagedKVPool


class PackedQwen3DecoderLayer:
    """Borrow an eval-mode BF16 HF layer; never copy or register new weights.

    Construct once after loading/moving weights. Keep the borrowed modules in
    eval mode on the same device. The append metadata, attention plan, packed
    hidden rows, and position embeddings must describe the same live forward.
    """

    def __init__(self, layer, pool: PagedKVPool, attention: PagedAttention):
        attn = layer.self_attn
        config = attn.config
        if layer.training or any(module.training for module in layer.modules()):
            raise ValueError("Borrowed Qwen3 layer must be in eval mode")
        if attention.pool is not pool:
            raise ValueError("Append and attention must share the same pool")
        if (config.num_key_value_heads, attn.head_dim) != (pool.num_kv_heads, pool.head_dim):
            raise ValueError("Layer and pool head geometry differ")
        if config.num_attention_heads != attention.num_q_heads:
            raise ValueError("Layer and attention query heads differ")
        if attn.sliding_window is not None:
            raise ValueError("This adapter supports full attention only")
        if any(p.dtype != torch.bfloat16 or p.device != pool.device for p in layer.parameters()):
            raise ValueError("Layer weights must be BF16 on the pool device")
        pool.layer(attn.layer_idx)  # Validate the layer index without allocating.
        self.layer, self.pool, self.attention = layer, pool, attention
        self.layer_index = attn.layer_idx
        self.hidden_size = config.hidden_size
        self.num_q_heads = config.num_attention_heads

    @torch.inference_mode()
    def __call__(self, hidden: torch.Tensor,
                 position_embeddings: tuple[torch.Tensor, torch.Tensor],
                 append_metadata: AppendMetadata) -> torch.Tensor:
        """Enqueue one layer; return packed [T, hidden_size] in unchanged row order.

        cos/sin are [T, head_dim], already computed at request-local absolute
        positions. Qwen3 uses split-half RoPE; HF's helper broadcasts these over
        heads. No planning, device synchronization, or allocator mutation occurs.
        """
        count = append_metadata.token_count
        if self.layer.training:
            raise ValueError("Borrowed layer must remain in eval mode")
        if hidden.shape != (count, self.hidden_size) or count < 1:
            raise ValueError("Hidden rows must match append token count and hidden size")
        cos, sin = position_embeddings
        for tensor in (hidden, cos, sin):
            if tensor.dtype != torch.bfloat16 or tensor.device != self.pool.device or tensor.requires_grad:
                raise ValueError("Inputs must be BF16 inference tensors on the pool device")
        if cos.shape != (count, self.pool.head_dim) or sin.shape != cos.shape:
            raise ValueError("RoPE cos/sin must have shape [tokens, head_dim]")

        layer, attn = self.layer, self.layer.self_attn
        normalized = layer.input_layernorm(hidden)
        q = attn.q_norm(attn.q_proj(normalized).reshape(count, self.num_q_heads, self.pool.head_dim))
        k = attn.k_norm(attn.k_proj(normalized).reshape(count, self.pool.num_kv_heads, self.pool.head_dim))
        v = attn.v_proj(normalized).reshape(count, self.pool.num_kv_heads, self.pool.head_dim)
        # [T,D] -> [T,1,D] broadcasts over both 32 Q heads and 8 KV heads.
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        self.pool.append_layer(self.layer_index, k.contiguous(), v.contiguous(), append_metadata)
        attended = self.attention.run_layer(self.layer_index, q.contiguous())
        hidden = hidden + attn.o_proj(attended.reshape(count, -1))
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


@dataclass(frozen=True)
class PackedForwardOutput:
    """Completed BF16 logits [outputs, vocab]; row i belongs to request_ids[i].

    logit_row_indices is a CPU snapshot of the corresponding packed hidden rows.
    Completion does not commit KV, select tokens, or establish numerical parity.
    """

    logits: torch.Tensor
    request_ids: tuple[str, ...]
    logit_row_indices: torch.Tensor


class PackedQwen3Model:
    """Borrow a loaded HF model and exclusively own its attention execution scope.

    Caller supplies a builder-produced, unmodified plan backed by a live page
    reservation and packs CPU token IDs in plan order. No loader, scheduler,
    tokenizer, allocator, sampling, or generation loop lives here. Use one host
    thread and one CUDA stream; do not use the attention adapter independently.
    """

    def __init__(self, model, pool: PagedKVPool, attention: PagedAttention):
        if model.config.model_type != "qwen3" or model.training:
            raise ValueError("Expected an eval-mode Qwen3 causal LM")
        if model.model.rotary_emb.rope_type != "default":
            raise ValueError("Only the pinned model's default RoPE is supported")
        layers = model.model.layers
        if len(layers) != pool.num_layers or len(layers) != model.config.num_hidden_layers:
            raise ValueError("Model and pool layer counts differ")
        if [layer.self_attn.layer_idx for layer in layers] != list(range(len(layers))):
            raise ValueError("Model layers must map to consecutive pool layers")
        for module in (model.model.embed_tokens, model.model.norm, model.lm_head):
            if module.training or any(p.dtype != torch.bfloat16 or p.device != pool.device
                                      for p in module.parameters()):
                raise ValueError("Embedding, final norm, and head must be eval/BF16 on the pool device")
        self.layers = tuple(PackedQwen3DecoderLayer(layer, pool, attention) for layer in layers)
        self.model, self.pool, self.attention = model, pool, attention
        self._running = self._failed = False

    @property
    def requires_worker_restart(self) -> bool:
        """A completion/cleanup failure forbids page reuse and further execution."""
        return self._failed

    def _synchronize(self):
        if self.pool.device.type == "cuda":
            torch.cuda.synchronize(self.pool.device)

    @torch.inference_mode()
    def __call__(self, token_ids: torch.Tensor, plan: ForwardPlan) -> PackedForwardOutput:
        """Execute one packed forward and wait before retiring attention metadata.

        A computation failure can leave uncommitted KV writes. If completion
        succeeds, the caller may abort its reservation; retries must overwrite
        all uncommitted positions. If synchronization/cleanup fails, this object
        is disabled (requires_worker_restart): do not recycle its pages or
        attempt worker recovery here.
        """
        if self._failed or self._running:
            raise RuntimeError("Executor is unusable or a forward is already running")
        if self.model.training:
            raise ValueError("Borrowed model must remain in eval mode")
        if (plan.num_pages, plan.page_size) != (self.pool.num_pages, self.pool.page_size):
            raise ValueError("Plan and pool geometry differ")
        if (token_ids.device.type != "cpu" or token_ids.dtype != torch.int64
                or token_ids.shape != (plan.position_ids.numel(),) or token_ids.numel() == 0):
            raise ValueError("Token IDs must be a nonempty CPU int64 vector in packed plan order")
        if bool(((token_ids < 0) | (token_ids >= self.model.config.vocab_size)).any()):
            raise ValueError("Token ID outside model vocabulary")
        if int(plan.target_lengths.max()) > self.model.config.max_position_embeddings:
            raise ValueError("Plan exceeds the model context limit")

        self._running = True
        begun = False
        try:
            device_ids = token_ids.to(self.pool.device, copy=True)
            positions = plan.position_ids.to(self.pool.device, copy=True)
            output_rows = plan.logit_row_indices.clone()
            device_rows = output_rows.to(self.pool.device, copy=True)
            metadata = self.pool.prepare_append(plan)
            self.attention.begin_forward(plan)
            begun = True
            hidden = self.model.model.embed_tokens(device_ids)
            cos, sin = self.model.model.rotary_emb(hidden, positions[None])
            position_embeddings = (cos[0], sin[0])
            for layer in self.layers:
                hidden = layer(hidden, position_embeddings, metadata)
            hidden = self.model.model.norm(hidden)
            selected = hidden.index_select(0, device_rows)
            # A partial-prefill-only batch still executes every layer and writes KV.
            logits = (self.model.lm_head(selected) if output_rows.numel() else
                      hidden.new_empty((0, self.model.config.vocab_size)))
            return PackedForwardOutput(logits, plan.output_request_ids, output_rows)
        finally:
            # This also drains work after Python exceptions. Never mark the
            # attention scope reusable if GPU completion cannot be established.
            try:
                self._synchronize()
                if begun:
                    self.attention.end_forward()
            except BaseException:
                self._failed = True
                raise
            finally:
                self._running = False
