"""One request's greedy model state, independent of scheduler membership."""

from dataclasses import dataclass

import torch

from inference_engine.batch_state import BatchProgress
from inference_engine.generate_batch import prefill_batch_once, decode_batch_once


@dataclass
class RequestExecution:
    """Own one request's KV cache and its next, not-yet-forwarded token.

    The caller owns the prompt tensor and must not mutate it. Calls to `step`
    are serialized by the scheduler. `step` executes one request at a time;
    a grouped prefill can pass its row through `accept_model_output` instead.
    """

    request_id: str
    prompt_ids: torch.Tensor
    progress: BatchProgress
    cache: object | None = None
    pending_token: torch.Tensor | None = None

    @classmethod
    def start(
        cls, request_id: str, prompt_ids: torch.Tensor, *, max_new_tokens: int,
        eos_token_id: int | None,
    ) -> "RequestExecution":
        if not request_id:
            raise ValueError("Request ID must be nonempty")
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
            raise ValueError("Expected one nonempty prompt with shape [1, P]")
        if prompt_ids.dtype != torch.long:
            raise TypeError("Token IDs must have torch.long dtype")
        if max_new_tokens < 1:
            raise ValueError("Output budget must be positive")
        return cls(
            request_id=request_id,
            prompt_ids=prompt_ids,
            progress=BatchProgress.start(
                1, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id
            ),
        )

    @property
    def generated_ids(self) -> tuple[int, ...]:
        return tuple(self.progress.generated_ids[0])

    @property
    def stop_reason(self) -> str | None:
        return self.progress.stop_reasons[0]

    def step(self, model) -> int | None:
        """Run one prefill or decode forward and return one selected token ID.

        `None` means the context limit stopped the request before a forward.
        On any terminal stop, release this request's cache and pending token.
        The model must be in evaluation mode on the prompt tensor's device.
        """
        if self.stop_reason is not None:
            raise RuntimeError("Request has already finished")
        if self.prompt_ids.device != model.device:
            raise ValueError("Prompt IDs and model must be on the same device")

        prefix_length = self.prompt_ids.shape[1] + len(self.generated_ids)
        if prefix_length >= model.config.max_position_embeddings:
            self.progress.finish_active("context limit")
            self.cache = None
            self.pending_token = None
            return None

        if self.cache is None:
            selected_ids, cache = prefill_batch_once(model, self.prompt_ids)
        else:
            assert self.pending_token is not None
            selected_ids, cache = decode_batch_once(
                model, self.pending_token, self.cache
            )
        return self.accept_model_output(selected_ids, cache)

    def accept_model_output(self, selected_ids: torch.Tensor, cache: object) -> int:
        """Record one model result; the selected ID is not yet in `cache`."""
        if self.stop_reason is not None:
            raise RuntimeError("Request has already finished")
        if selected_ids.shape != (1, 1) or selected_ids.device != self.prompt_ids.device:
            raise ValueError("Expected one selected token on the prompt device")
        expected_cached_positions = self.prompt_ids.shape[1] + len(self.generated_ids)
        if cache.get_seq_length() != expected_cached_positions:
            raise ValueError("Cache length does not match forwarded prefix")
        selected_id = selected_ids[:, 0].tolist()[0]
        self.progress.record([selected_id])
        self.cache = cache
        self.pending_token = selected_ids

        if self.stop_reason is not None:
            self.cache = None
            self.pending_token = None
        return selected_id
