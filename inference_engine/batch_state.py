"""Per-request completion bookkeeping for an equal-length fixed batch."""

from dataclasses import dataclass


@dataclass
class BatchProgress:
    """Keep emitted tokens separate even while model rows stay in one batch."""

    generated_ids: list[list[int]]
    stop_reasons: list[str | None]
    max_new_tokens: int
    eos_token_id: int | None

    @classmethod
    def start(
        cls, batch_size: int, *, max_new_tokens: int, eos_token_id: int | None
    ) -> "BatchProgress":
        if batch_size < 1:
            raise ValueError("A batch needs at least one request")
        if max_new_tokens < 0:
            raise ValueError("Maximum generated tokens must be nonnegative")
        initial_reason = "generation limit" if max_new_tokens == 0 else None
        return cls(
            generated_ids=[[] for _ in range(batch_size)],
            stop_reasons=[initial_reason for _ in range(batch_size)],
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )

    @property
    def active_mask(self) -> list[bool]:
        return [reason is None for reason in self.stop_reasons]

    def finish_active(self, reason: str) -> None:
        """Stop only requests that have not already finished."""
        for row_index, active in enumerate(self.active_mask):
            if active:
                self.stop_reasons[row_index] = reason

    def record(self, selected_token_ids: list[int]) -> None:
        """Record one selected ID per row, ignoring rows already finished.

        The caller converts a [B, 1] device tensor to host IDs once per step.
        EOS is included in a request's generated IDs and takes precedence over
        a simultaneous token-budget stop, matching the single-request path.
        """
        if len(selected_token_ids) != len(self.generated_ids):
            raise ValueError("Selected token count must match batch size")
        if not any(self.active_mask):
            raise ValueError("No active requests remain")

        for row_index, token_id in enumerate(selected_token_ids):
            if self.stop_reasons[row_index] is not None:
                continue
            generated = self.generated_ids[row_index]
            generated.append(token_id)
            if token_id == self.eos_token_id:
                self.stop_reasons[row_index] = "end of sequence"
            elif len(generated) == self.max_new_tokens:
                self.stop_reasons[row_index] = "generation limit"
