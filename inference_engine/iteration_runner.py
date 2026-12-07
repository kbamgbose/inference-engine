"""Execute one scheduler plan at a time with independent request caches."""

from dataclasses import dataclass

import torch

from inference_engine.generate_batch import prefill_batch_once, split_dynamic_cache_rows
from inference_engine.iteration_scheduler import (
    IterationPlan, IterationScheduler, ScheduledRequest,
)
from inference_engine.request_execution import RequestExecution


@dataclass(frozen=True)
class CompletedRequest:
    request_id: str
    generated_ids: tuple[int, ...]
    stop_reason: str


@dataclass(frozen=True)
class IterationResult:
    plan: IterationPlan
    emitted: tuple[tuple[str, int], ...]
    completed: tuple[CompletedRequest, ...]


class IterationRunner:
    """Batch equal-length prefills; decode requests still run serially.

    The caller serializes access. A failed model forward propagates and leaves
    the scheduler's iteration in flight; recovery is a later milestone.
    """

    def __init__(self, model, *, max_active: int, max_pending: int) -> None:
        self.model = model
        self.scheduler = IterationScheduler(
            max_active=max_active, max_pending=max_pending
        )
        self._requests: dict[str, RequestExecution] = {}

    def submit(
        self, request_id: str, prompt_ids: torch.Tensor, *,
        max_new_tokens: int, eos_token_id: int | None,
    ) -> None:
        state = RequestExecution.start(
            request_id, prompt_ids, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )
        self.scheduler.submit(ScheduledRequest(
            request_id, prompt_tokens=prompt_ids.shape[1],
            max_new_tokens=max_new_tokens,
        ))
        self._requests[request_id] = state

    def run_iteration(self) -> IterationResult | None:
        """Run each planned request once; admit later arrivals next iteration."""
        plan = self.scheduler.begin_iteration()
        if plan is None:
            return None

        emitted: list[tuple[str, int]] = []
        completed: list[CompletedRequest] = []
        completed_ids: list[str] = []
        prefill_groups: dict[tuple[int, torch.device], list[ScheduledRequest]] = {}
        for request in plan.prefill:
            state = self._requests[request.request_id]
            if state.cache is not None:
                raise RuntimeError("Scheduler phase disagrees with request cache")
            key = (request.prompt_tokens, state.prompt_ids.device)
            prefill_groups.setdefault(key, []).append(request)

        for (prompt_length, device), group in prefill_groups.items():
            if device != self.model.device:
                raise ValueError("Prompt IDs and model must be on the same device")
            if len(group) == 1 or prompt_length >= self.model.config.max_position_embeddings:
                results = (
                    (request, self._requests[request.request_id].step(self.model))
                    for request in group
                )
            else:
                batch = torch.cat(
                    [self._requests[request.request_id].prompt_ids for request in group],
                    dim=0,
                )
                selected_ids, batched_cache = prefill_batch_once(self.model, batch)
                row_caches = split_dynamic_cache_rows(batched_cache)
                results = (
                    (request, self._requests[request.request_id].accept_model_output(
                        selected_ids[row:row + 1], row_caches[row]
                    ))
                    for row, request in enumerate(group)
                )
            for request, selected_id in results:
                if selected_id is not None:
                    emitted.append((request.request_id, selected_id))
                state = self._requests[request.request_id]
                if state.stop_reason is not None:
                    completed_ids.append(request.request_id)
                    completed.append(CompletedRequest(
                        request_id=request.request_id,
                        generated_ids=state.generated_ids,
                        stop_reason=state.stop_reason,
                    ))

        for request in plan.decode:
            state = self._requests[request.request_id]
            if state.cache is None:
                raise RuntimeError("Scheduler phase disagrees with request cache")
            selected_id = state.step(self.model)
            if selected_id is not None:
                emitted.append((request.request_id, selected_id))
            if state.stop_reason is not None:
                completed_ids.append(request.request_id)
                completed.append(CompletedRequest(
                    request_id=request.request_id,
                    generated_ids=state.generated_ids,
                    stop_reason=state.stop_reason,
                ))

        self.scheduler.end_iteration(completed_ids)
        for request_id in completed_ids:
            del self._requests[request_id]
        return IterationResult(plan, tuple(emitted), tuple(completed))
