"""CPU ownership bookkeeping for a fixed, exclusively owned KV page pool."""

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Allocation:
    committed_len: int
    page_ids: tuple[int, ...]


@dataclass(frozen=True)
class ReservedAppend:
    request_id: str
    committed_len: int
    target_len: int
    page_ids: tuple[int, ...]


@dataclass(frozen=True)
class Reservation:
    appends: tuple[ReservedAppend, ...]
    new_page_ids: tuple[int, ...]


class PageAllocator:
    """Serialize reserve -> execute -> commit/abort for one iteration at a time.

    This class allocates page IDs, not GPU tensors. A page ID addresses the same
    slot in every layer's pool. The caller serializes access and must ensure all
    GPU users have finished before commit, abort, or release. Aborting restores
    bookkeeping only: stale bytes in the uncommitted suffix are not erased.
    A failed GPU context requires worker recovery, not merely calling abort.
    """

    def __init__(self, *, num_pages: int, max_context: int, page_size: int = 16):
        for name, value in (("num_pages", num_pages), ("max_context", max_context),
                            ("page_size", page_size)):
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"{name} must be a positive int32 integer")
        self.num_pages = num_pages
        self.max_context = max_context
        self.page_size = page_size
        self._free = list(range(num_pages - 1, -1, -1))
        self._allocations: dict[str, Allocation] = {}
        self._pending: Reservation | None = None

    @property
    def free_page_count(self) -> int:
        return len(self._free)

    def allocation(self, request_id: str) -> Allocation | None:
        """Return an immutable committed snapshot; pending growth is excluded."""
        return self._allocations.get(request_id)

    def reserve(self, target_lengths: Mapping[str, int]) -> Reservation:
        """Reserve all requested growth, or leave the entire pool unchanged.

        New request IDs start at zero cached tokens. Existing requests must
        grow strictly; shortening/freeing a cache is a separate lifecycle step.
        Mapping order determines append order; the forward planner may reorder
        it by phase. No logical length advances until commit.
        """
        self._require_idle()
        targets = tuple(target_lengths.items())
        if not targets:
            raise ValueError("Reservation requires at least one request")
        growth = []
        needed = 0
        for request_id, target in targets:
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("Request IDs must be nonempty strings")
            current = self._allocations.get(request_id, Allocation(0, ()))
            if type(target) is not int or not current.committed_len < target <= self.max_context:
                raise ValueError("Target length must grow within the context limit")
            extra = (target + self.page_size - 1) // self.page_size - len(current.page_ids)
            growth.append((request_id, current, target, extra))
            needed += extra
        if needed > len(self._free):
            raise MemoryError(f"Reservation needs {needed} new pages; {len(self._free)} free")

        # Construct the complete snapshot before removing any free pages.
        new_pages = tuple(reversed(self._free[len(self._free) - needed:])) if needed else ()
        appends = []
        offset = 0
        for request_id, current, target, extra in growth:
            appends.append(ReservedAppend(
                request_id, current.committed_len, target,
                current.page_ids + new_pages[offset:offset + extra],
            ))
            offset += extra
        reservation = Reservation(tuple(appends), new_pages)
        if needed:
            del self._free[-needed:]
        self._pending = reservation
        return reservation

    def commit(self, reservation: Reservation) -> None:
        """Publish lengths only after every layer's append/forward succeeds."""
        self._require_pending(reservation)
        for append in reservation.appends:
            self._allocations[append.request_id] = Allocation(append.target_len, append.page_ids)
        self._pending = None

    def abort(self, reservation: Reservation) -> None:
        """Return new pages after GPU work is quiescent; retain committed KV."""
        self._require_pending(reservation)
        self._free.extend(reversed(reservation.new_page_ids))
        self._pending = None

    def release(self, request_id: str) -> None:
        """Retire an allocation between iterations, after its last GPU access."""
        self._require_idle()
        allocation = self._allocations.pop(request_id)  # Unknown/double release is an error.
        self._free.extend(reversed(allocation.page_ids))

    def _require_idle(self) -> None:
        if self._pending is not None:
            raise RuntimeError("Resolve the outstanding reservation first")

    def _require_pending(self, reservation: Reservation) -> None:
        # Identity rejects stale handles, copied handles, and another pool's handle.
        if self._pending is None or reservation is not self._pending:
            raise RuntimeError("Reservation is not the outstanding handle for this pool")
