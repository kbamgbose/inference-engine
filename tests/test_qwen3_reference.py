"""Reference-loop invariants without downloading Qwen3 weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from inference_engine.qwen3_reference import FIXTURES, load_fixtures, run_reference


class FakeCache:
    def __init__(self, length):
        self.length = length
        self.layers = [object()] * 36

    def get_seq_length(self):
        return self.length


class FakeModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(num_hidden_layers=36, vocab_size=4)
        self.calls = []

    def __call__(self, *, input_ids, past_key_values, use_cache, logits_to_keep, return_dict):
        self.calls.append((input_ids.tolist(), None if past_key_values is None else past_key_values.length))
        assert use_cache and logits_to_keep == 1 and return_dict
        length = input_ids.shape[1] + (past_key_values.length if past_key_values else 0)
        scores = torch.zeros((1, 1, 4))
        scores[0, 0, 2 if len(self.calls) == 1 else 3] = 10
        return SimpleNamespace(logits=scores, past_key_values=FakeCache(length))


class Qwen3ReferenceTests(unittest.TestCase):
    def test_cached_reference_forwards_only_pending_token_and_keeps_eos(self):
        model = FakeModel()
        generated, logits, lengths = run_reference(model, [8, 9, 10], eos_token_id=3)
        self.assertEqual(model.calls, [([[8, 9, 10]], None), ([[2]], 3)])
        self.assertEqual(generated, [2, 3])
        self.assertEqual(lengths, [3, 4])
        self.assertEqual(tuple(logits.shape), (2, 4))

    def test_fixture_tampering_is_rejected_before_model_loading(self):
        with TemporaryDirectory() as tmp:
            fixture = json.loads(FIXTURES.read_text())
            fixture["cases"][0]["input_ids"][0] += 1
            path = Path(tmp) / "tampered.json"
            path.write_text(json.dumps(fixture))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_fixtures(path)


if __name__ == "__main__":
    unittest.main()
