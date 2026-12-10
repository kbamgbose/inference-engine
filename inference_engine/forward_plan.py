"""CPU metadata for packed Qwen3 forwards with an exclusively owned paged KV pool.

Pages are reserved by the caller before planning. A plan describes target lengths,
not completed writes: constructing it never commits a request or allocates KV.
"""

from dataclasses import dataclass
from typing import Literal, Sequence

import torch


INT32_MAX = torch.iinfo(torch.int32).max


@dataclass(frozen=True)
class RequestAppend:
    request_id: str
    phase: Literal["decode", "prefill"]
    committed_len: int
    append_count: int
    page_ids: tuple[int, ...]
    # The caller marks only a final prefill append as eligible for logits.
    emit_logits: bool = True


@dataclass(frozen=True)
class PageTable:
    indptr: torch.Tensor
    indices: torch.Tensor
    last_page_len: torch.Tensor


@dataclass(frozen=True)
class AttentionPlan:
    request_ids: tuple[str, ...]
    # Slice into the combined packed query tensor; phase-local offsets start at 0.
    token_start: int
    token_end: int
    qo_indptr: torch.Tensor
    pages: PageTable


@dataclass(frozen=True)
class ForwardPlan:
    """All tensors are on CPU; callers must treat their contents as read-only.

    Transfer kernel metadata once before execution and retain it until completion.
    Append uses global batch_indices/pages; each attention phase uses its own
    rebased table. The same metadata applies to every model layer.
    """

    page_size: int
    num_pages: int
    request_ids: tuple[str, ...]
    committed_lengths: torch.Tensor
    target_lengths: torch.Tensor
    append_indptr: torch.Tensor
    batch_indices: torch.Tensor
    append_positions: torch.Tensor
    position_ids: torch.Tensor
    pages: PageTable
    decode: AttentionPlan | None
    prefill: AttentionPlan | None
    logit_row_indices: torch.Tensor
    output_request_ids: tuple[str, ...]


def _checked_int(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or not minimum <= value <= INT32_MAX:
        raise ValueError(f"{name} must be an integer in [{minimum}, {INT32_MAX}]")


def build_forward_plan(
    requests: Sequence[RequestAppend], *, num_pages: int, max_context: int,
    page_size: int = 16,
) -> ForwardPlan:
    """Pack decode first, preserving input order within each phase.

    Pages must describe exactly ceil(target_len / page_size) slots per request.
    Sharing is rejected within this batch. The future allocator must additionally
    enforce ownership against requests not present in this plan. Physical page
    numbers never determine RoPE positions or request order.
    """
    _checked_int("num_pages", num_pages, 1)
    _checked_int("max_context", max_context, 1)
    _checked_int("page_size", page_size, 1)
    requests = tuple(requests)
    if not requests:
        raise ValueError("A forward plan requires at least one request")

    seen_ids = set()
    seen_pages = set()
    total_tokens = 0
    for request in requests:
        if not isinstance(request.request_id, str) or not request.request_id:
            raise ValueError("Request IDs must be nonempty strings")
        if request.request_id in seen_ids:
            raise ValueError("Duplicate request ID")
        seen_ids.add(request.request_id)
        if request.phase not in ("decode", "prefill"):
            raise ValueError("Unknown request phase")
        _checked_int("committed_len", request.committed_len, 0)
        _checked_int("append_count", request.append_count, 1)
        if type(request.emit_logits) is not bool:
            raise ValueError("emit_logits must be a boolean")
        if request.phase == "decode" and (
            request.committed_len == 0 or request.append_count != 1 or not request.emit_logits
        ):
            raise ValueError("Decode requires existing KV, one pending token, and one logit row")
        target = request.committed_len + request.append_count
        if target > max_context:
            raise ValueError("Target length exceeds context limit")
        total_tokens += request.append_count
        if total_tokens > INT32_MAX:
            raise ValueError("Packed query offsets exceed int32 capacity")
        if len(request.page_ids) != (target + page_size - 1) // page_size:
            raise ValueError("Reserved page count must match target length")
        for page_id in request.page_ids:
            _checked_int("page_id", page_id, 0)
            if page_id >= num_pages:
                raise ValueError("Physical page ID exceeds pool capacity")
            if page_id in seen_pages:
                raise ValueError("Physical pages must have exclusive ownership within the batch")
            seen_pages.add(page_id)

    packed = tuple(r for phase in ("decode", "prefill") for r in requests if r.phase == phase)
    decode_count = sum(r.phase == "decode" for r in packed)
    query_offsets, page_offsets = [0], [0]
    page_ids, last_page_lengths = [], []
    batch_indices, positions, logit_rows, output_ids = [], [], [], []
    for batch_index, request in enumerate(packed):
        target = request.committed_len + request.append_count
        query_offsets.append(query_offsets[-1] + request.append_count)
        page_offsets.append(page_offsets[-1] + len(request.page_ids))
        page_ids.extend(request.page_ids)
        last_page_lengths.append((target - 1) % page_size + 1)
        batch_indices.extend([batch_index] * request.append_count)
        positions.extend(range(request.committed_len, target))
        if request.emit_logits:
            logit_rows.append(query_offsets[-1] - 1)
            output_ids.append(request.request_id)

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="cpu")

    pages = PageTable(i32(page_offsets), i32(page_ids), i32(last_page_lengths))

    def attention_plan(start: int, end: int) -> AttentionPlan | None:
        if start == end:
            return None
        page_start, page_end = page_offsets[start], page_offsets[end]
        return AttentionPlan(
            request_ids=tuple(r.request_id for r in packed[start:end]),
            token_start=query_offsets[start], token_end=query_offsets[end],
            qo_indptr=i32([offset - query_offsets[start] for offset in query_offsets[start:end + 1]]),
            pages=PageTable(
                indptr=pages.indptr[start:end + 1].clone() - page_start,
                indices=pages.indices[page_start:page_end].clone(),
                last_page_len=pages.last_page_len[start:end].clone(),
            ),
        )

    return ForwardPlan(
        page_size=page_size, num_pages=num_pages,
        request_ids=tuple(r.request_id for r in packed),
        committed_lengths=i32([r.committed_len for r in packed]),
        target_lengths=i32([r.committed_len + r.append_count for r in packed]),
        append_indptr=i32(query_offsets), batch_indices=i32(batch_indices),
        append_positions=i32(positions),
        position_ids=torch.tensor(positions, dtype=torch.int64, device="cpu"),
        pages=pages,
        decode=attention_plan(0, decode_count),
        prefill=attention_plan(decode_count, len(packed)),
        logit_row_indices=torch.tensor(logit_rows, dtype=torch.int64, device="cpu"),
        output_request_ids=tuple(output_ids),
    )
