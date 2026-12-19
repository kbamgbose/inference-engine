"""Separate paged decode/prefill attention over one packed Q tensor.

Q/K arrive normalized and rotated. Appending KV, model projections, request
commit, and stream completion belong to the executor, not this adapter.
"""

from importlib.metadata import version

import torch

from inference_engine.forward_plan import AttentionPlan, ForwardPlan, PageTable
from inference_engine.paged_kv import FLASHINFER_VERSION, PagedKVPool


BACKEND = "fa2"
WORKSPACE_BYTES = 128 * 1024 * 1024  # Per phase; persistent, zeroed at first use.


def _plan_phase(wrapper, phase: AttentionPlan | None, pool: PagedKVPool,
                num_q_heads: int, *, prefill: bool) -> AttentionPlan | None:
    """Keep planning offsets/lengths on CPU; stage page IDs once per forward."""
    if phase is None:
        return None
    # FlashInfer 0.7.7 reads offsets/lengths on the host and stages its own
    # execution buffers. Pre-copying these to CUDA forces a blocking readback.
    # Borrow the builder's read-only CPU tables; retain them until completion.
    pages = PageTable(
        phase.pages.indptr, phase.pages.indices.to(pool.device, copy=True),
        phase.pages.last_page_len,
    )
    staged = AttentionPlan(
        phase.request_ids, phase.token_start, phase.token_end,
        phase.qo_indptr, pages,
    )
    options = dict(
        num_qo_heads=num_q_heads, num_kv_heads=pool.num_kv_heads,
        page_size=pool.page_size, q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16, pos_encoding_mode="NONE",
        sm_scale=pool.head_dim ** -0.5, window_left=-1,
        logits_soft_cap=0.0, non_blocking=False,
    )
    if prefill:
        wrapper.plan(
            staged.qo_indptr, pages.indptr, pages.indices, pages.last_page_len,
            head_dim_qk=pool.head_dim, causal=True, use_fp16_qk_reduction=False,
            **options,
        )
    else:
        wrapper.plan(pages.indptr, pages.indices, pages.last_page_len,
                     head_dim=pool.head_dim, **options)
    return staged


def _run_phases(queries, cache, decode, prefill, decode_wrapper, prefill_wrapper):
    """Write both phases directly into their original packed output rows."""
    output = torch.empty_like(queries)
    for phase, wrapper in ((decode, decode_wrapper), (prefill, prefill_wrapper)):
        if phase is not None:
            rows = slice(phase.token_start, phase.token_end)
            wrapper.run(queries[rows], cache, out=output[rows])
    return output


class PagedAttention:
    """One CUDA stream, one active forward, two persistent wrapper/workspace pairs.

    begin_forward -> append each layer's KV then run_layer -> end_forward.
    The caller must complete GPU work before ending or replacing a forward.
    Builder-produced plans must still describe live allocator reservations.
    """

    def __init__(self, pool: PagedKVPool, *, num_q_heads: int = 32):
        if type(num_q_heads) is not int or num_q_heads < 1 or num_q_heads % pool.num_kv_heads:
            raise ValueError("Query heads must be a positive multiple of KV heads")
        if pool.device.type != "cuda":
            raise ValueError("Paged attention requires CUDA")
        installed = version("flashinfer-python")
        if installed != FLASHINFER_VERSION:
            raise RuntimeError(f"Expected flashinfer-python {FLASHINFER_VERSION}, found {installed}")
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper

        self.pool, self.num_q_heads = pool, num_q_heads
        self._decode_workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=pool.device)
        self._prefill_workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=pool.device)
        self._decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
            self._decode_workspace, kv_layout="NHD", backend=BACKEND, use_tensor_cores=True,
        )
        self._prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self._prefill_workspace, kv_layout="NHD", backend=BACKEND,
        )
        self._plan: ForwardPlan | None = None
        self._decode = self._prefill = None

    def begin_forward(self, plan: ForwardPlan) -> None:
        """Plan nonempty phases once; caller must not mutate the CPU plan."""
        if self._plan is not None:
            raise RuntimeError("End the active forward before replanning")
        if (plan.num_pages, plan.page_size) != (self.pool.num_pages, self.pool.page_size):
            raise ValueError("Plan and pool geometry differ")
        # Keep phase metadata local until both plans succeed. This publishes a
        # complete adapter state; it does not roll back wrapper-internal state.
        decode = _plan_phase(self._decode_wrapper, plan.decode, self.pool,
                             self.num_q_heads, prefill=False)
        prefill = _plan_phase(self._prefill_wrapper, plan.prefill, self.pool,
                              self.num_q_heads, prefill=True)
        self._decode, self._prefill, self._plan = decode, prefill, plan

    def run_layer(self, layer_index: int, queries: torch.Tensor) -> torch.Tensor:
        """Enqueue attention after this layer's append on the same CUDA stream."""
        if self._plan is None:
            raise RuntimeError("Begin a forward before running attention")
        shape = (self._plan.batch_indices.numel(), self.num_q_heads, self.pool.head_dim)
        if queries.shape != shape or queries.dtype != torch.bfloat16:
            raise ValueError(f"Queries must have shape {shape} and BF16 dtype")
        if queries.device != self.pool.device or not queries.is_contiguous() or queries.requires_grad:
            raise ValueError("Queries must be contiguous inference tensors on the pool device")
        return _run_phases(queries, self.pool.layer(layer_index), self._decode, self._prefill,
                           self._decode_wrapper, self._prefill_wrapper)

    def end_forward(self) -> None:
        """Drop plan references after GPU completion; does not commit requests."""
        if self._plan is None:
            raise RuntimeError("No forward is active")
        self._plan = None
        self._decode = self._prefill = None
