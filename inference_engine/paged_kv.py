"""BF16 NHD storage and FlashInfer append; no attention or request commits.

CPU storage is supported for layout tests. Real appends require CUDA. The caller
owns a live allocator reservation and a matching, unmodified ForwardPlan; this
module cannot establish page ownership from tensor addresses. Use one stream
and retain the pool, metadata, and source tensors until GPU work has completed.
"""

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version

import torch

from inference_engine.forward_plan import ForwardPlan


FLASHINFER_VERSION = "0.7.7"


@lru_cache(maxsize=1)
def _load_append_kernel():
    # Import only when CUDA append is requested; local CPU tools need no FlashInfer.
    installed = version("flashinfer-python")
    if installed != FLASHINFER_VERSION:
        raise RuntimeError(f"Expected flashinfer-python {FLASHINFER_VERSION}, found {installed}")
    from flashinfer.page import append_paged_kv_cache
    return append_paged_kv_cache


@dataclass(frozen=True)
class AppendMetadata:
    """One iteration's device tensors, shared by every layer. Treat as read-only."""

    num_pages: int
    page_size: int
    token_count: int
    batch_indices: torch.Tensor
    positions: torch.Tensor
    page_indices: torch.Tensor
    page_indptr: torch.Tensor
    last_page_len: torch.Tensor


def _dispatch_append(kernel, keys, values, cache, metadata: AppendMetadata):
    """Keep the external API argument mapping in one independently testable place."""
    kernel(
        append_key=keys, append_value=values,
        batch_indices=metadata.batch_indices, positions=metadata.positions,
        paged_kv_cache=cache, kv_indices=metadata.page_indices,
        kv_indptr=metadata.page_indptr, kv_last_page_len=metadata.last_page_len,
        kv_layout="NHD",
    )


class PagedKVPool:
    """Preallocate storage once; layer views share one contiguous allocation.

    Default geometry is Qwen3-8B: 36 layers, 8 KV heads, width 128, 16-token pages.
    Alternative geometry supports small tests. Cache contents start uninitialized;
    only written, causally visible positions may be read by future attention.
    """

    def __init__(self, *, num_pages: int, device: torch.device | str,
                 num_layers: int = 36, page_size: int = 16,
                 num_kv_heads: int = 8, head_dim: int = 128):
        for name, value in (("num_pages", num_pages), ("num_layers", num_layers),
                            ("page_size", page_size), ("num_kv_heads", num_kv_heads),
                            ("head_dim", head_dim)):
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"{name} must be a positive int32 integer")
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Use CUDA for execution or CPU for storage-layout tests")
        self.num_pages, self.page_size = num_pages, page_size
        self.num_layers, self.num_kv_heads, self.head_dim = num_layers, num_kv_heads, head_dim
        self._storage = torch.empty(
            (num_layers, num_pages, 2, page_size, num_kv_heads, head_dim),
            dtype=torch.bfloat16, device=device,
        )

    @property
    def device(self) -> torch.device:
        return self._storage.device

    @property
    def payload_bytes(self) -> int:
        """Tensor payload, excluding CUDA context/workspace/allocator overhead."""
        return self._storage.numel() * self._storage.element_size()

    def layer(self, index: int) -> torch.Tensor:
        """Borrow a view [pages, 2, page_size, KV heads, head_dim]; no copy."""
        if type(index) is not int or not 0 <= index < self.num_layers:
            raise ValueError("Layer index outside pool")
        return self._storage[index]

    def prepare_append(self, plan: ForwardPlan) -> AppendMetadata:
        """Stage append metadata once per forward, outside the per-layer loop.

        Accept only builder-produced, unmodified plans backed by a live reservation.
        CPU metadata is copied so later accidental source mutation cannot alter
        this snapshot. Blocking copies are intentional for this first adapter;
        pinned-memory overlap and CUDA Graph capture are later optimizations.
        """
        if (plan.num_pages, plan.page_size) != (self.num_pages, self.page_size):
            raise ValueError("Plan and pool geometry differ")
        tensors = (plan.batch_indices, plan.append_positions, plan.pages.indices,
                   plan.pages.indptr, plan.pages.last_page_len)
        for tensor in tensors:
            if tensor.device.type != "cpu" or tensor.dtype != torch.int32 or tensor.ndim != 1:
                raise ValueError("Append metadata must be one-dimensional CPU int32")
        return AppendMetadata(
            self.num_pages, self.page_size, plan.batch_indices.numel(),
            *(tensor.to(device=self.device, copy=True) for tensor in tensors),
        )

    def append_layer(self, layer_index: int, keys: torch.Tensor, values: torch.Tensor,
                     metadata: AppendMetadata) -> None:
        """Enqueue one combined prefill/decode append for one layer.

        Keys must already have Qwen3 K normalization and RoPE applied. Values are
        unrotated. This function only copies BF16 values, with no arithmetic or
        request-state mutation. Return means enqueued, not GPU completion.
        """
        cache = self.layer(layer_index)
        if (metadata.num_pages, metadata.page_size) != (self.num_pages, self.page_size):
            raise ValueError("Metadata and pool geometry differ")
        shape = (metadata.token_count, self.num_kv_heads, self.head_dim)
        for tensor in (keys, values):
            if tensor.shape != shape or tensor.dtype != torch.bfloat16:
                raise ValueError(f"Append K/V must have shape {shape} and BF16 dtype")
            if tensor.device != self.device or not tensor.is_contiguous() or tensor.requires_grad:
                raise ValueError("Append K/V must be contiguous inference tensors on the pool device")
        for tensor in (metadata.batch_indices, metadata.positions, metadata.page_indices,
                       metadata.page_indptr, metadata.last_page_len):
            if tensor.device != self.device or tensor.dtype != torch.int32 or not tensor.is_contiguous():
                raise ValueError("Append metadata must be contiguous int32 on the pool device")
        if self.device.type != "cuda":
            raise ValueError("FlashInfer append requires CUDA")
        _dispatch_append(_load_append_kernel(), keys, values, cache, metadata)
