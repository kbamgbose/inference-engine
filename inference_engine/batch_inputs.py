"""Input preparation for the first, equal-length fixed-batch experiment."""

import torch


def pack_equal_length_prompts(
    token_id_rows: list[list[int]], *, device: torch.device | str
) -> torch.Tensor:
    """Return unpadded token IDs with one nonempty, equal-length prompt per row.

    The tokenizer has already produced each row. Mixed token lengths are rejected
    until padding, attention masks, and position handling are implemented.
    """
    if not token_id_rows:
        raise ValueError("A batch needs at least one prompt")
    prompt_length = len(token_id_rows[0])
    if prompt_length == 0:
        raise ValueError("Prompts must contain at least one token")
    if any(len(row) != prompt_length for row in token_id_rows):
        raise ValueError("All prompts must have the same tokenized length")

    return torch.tensor(token_id_rows, dtype=torch.long, device=device)
