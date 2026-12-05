"""Request admission at generation-iteration boundaries, without model execution."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduledRequest:
    """Scheduling metadata; prompt content belongs to the model executor."""

    request_id: str
    prompt_tokens: int
    max_new_tokens: int


@dataclass(frozen=True)
class IterationPlan:
    """One step for every active request, grouped by its next model phase."""

    prefill: tuple[ScheduledRequest, ...]
    decode: tuple[ScheduledRequest, ...]


class IterationScheduler:
    """Admit queued requests only between completed generation iterations.

    The caller serializes access, executes every request in a returned plan
    exactly once, then reports completed IDs. Limits count requests, not GPU
    bytes; this is not yet a memory-aware admission controller.
    """

    def __init__(self, *, max_active: int, max_pending: int) -> None:
        if max_active < 1 or max_pending < 1:
            raise ValueError("Active and pending limits must be positive")
        self.max_active = max_active
        self.max_pending = max_pending
        self._pending: deque[ScheduledRequest] = deque()
        self._active: dict[str, ScheduledRequest] = {}
        self._decode_ready: set[str] = set()
        self._known_ids: set[str] = set()
        self._in_flight: IterationPlan | None = None

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def active_count(self) -> int:
        return len(self._active)

    def submit(self, request: ScheduledRequest) -> None:
        """Queue a request; a running iteration cannot admit it mid-step."""
        if not request.request_id:
            raise ValueError("Request ID must be nonempty")
        if request.prompt_tokens < 1 or request.max_new_tokens < 1:
            raise ValueError("Prompt length and output budget must be positive")
        if request.request_id in self._known_ids:
            raise ValueError("Request ID is already pending or active")
        if len(self._pending) >= self.max_pending:
            raise OverflowError("Pending request queue is full")
        self._pending.append(request)
        self._known_ids.add(request.request_id)

    def begin_iteration(self) -> IterationPlan | None:
        """Fill free active slots in FIFO order and snapshot the next work."""
        if self._in_flight is not None:
            raise RuntimeError("Previous iteration has not finished")
        while self._pending and len(self._active) < self.max_active:
            request = self._pending.popleft()
            self._active[request.request_id] = request

        if not self._active:
            return None
        plan = IterationPlan(
            prefill=tuple(
                request for request in self._active.values()
                if request.request_id not in self._decode_ready
            ),
            decode=tuple(
                request for request in self._active.values()
                if request.request_id in self._decode_ready
            ),
        )
        self._in_flight = plan
        return plan

    def end_iteration(self, completed_ids: list[str]) -> None:
        """Retire completed requests and mark surviving prefills decode-ready."""
        if self._in_flight is None:
            raise RuntimeError("No iteration is running")
        completed = set(completed_ids)
        if len(completed) != len(completed_ids):
            raise ValueError("Completed request IDs must be unique")
        if not completed.issubset(self._active):
            raise ValueError("Completed request ID is not active")

        for request in self._in_flight.prefill:
            if request.request_id not in completed:
                self._decode_ready.add(request.request_id)
        for request_id in completed:
            del self._active[request_id]
            self._decode_ready.discard(request_id)
            self._known_ids.remove(request_id)
        self._in_flight = None
