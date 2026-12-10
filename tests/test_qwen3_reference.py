"""Reference-loop invariants without downloading Qwen3 weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from inference_engine.qwen3_cache_parity import compare_case
from inference_engine.qwen3_layer_diagnostic import (
    capture_last_token_layers, capture_layer0_components, compare_layer0_components, compare_layers,
)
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

    def test_tiny_qwen3_cached_and_full_prefix_agree_and_detect_corruption(self):
        torch.manual_seed(7)
        config = Qwen3Config(
            vocab_size=64, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=64,
        )
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config).eval()
        generated, cached_logits, _ = run_reference(model, [8, 9, 10], eos_token_id=1000)
        result = compare_case(model, [8, 9, 10], generated[:3], cached_logits[:3])
        self.assertTrue(result["passed"])
        self.assertEqual([step["forwarded_tokens"] for step in result["steps"]], [3, 4, 5])

        corrupted = cached_logits[:3].clone()
        losing_id = int(corrupted[1].argmin())
        corrupted[1, losing_id] -= 1.0
        result = compare_case(model, [8, 9, 10], generated[:3], corrupted)
        self.assertFalse(result["passed"])
        self.assertGreater(result["steps"][1]["logit_violations"], 0)

    def test_layer_diagnostic_captures_matching_positions_and_detects_first_change(self):
        torch.manual_seed(7)
        config = Qwen3Config(
            vocab_size=64, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=64,
        )
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config).eval()
        prompt = torch.tensor([[8, 9, 10]])
        with torch.inference_mode():
            with capture_layer0_components(model) as prefill_components:
                prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
            pending_id = int(prefill.logits[0, -1].argmax())
            with capture_layer0_components(model) as cached_components:
                _, cached = capture_last_token_layers(
                    model, torch.tensor([[pending_id]]),
                    cache=prefill.past_key_values, use_cache=True,
                )
            with capture_layer0_components(model) as full_components:
                _, full = capture_last_token_layers(model, torch.tensor([[8, 9, 10, pending_id]]))
        self.assertEqual(list(cached), [0, 1])
        self.assertTrue(all(cached[i]["position"] == full[i]["position"] == 3 for i in cached))
        components = compare_layer0_components(prefill_components, cached_components, full_components, 3)
        self.assertEqual(set(components), {
            "pending_attention_input", "pending_query_pre_rope", "pending_key_pre_rope",
            "pending_value", "historical_keys_pre_rope", "historical_values",
            "pending_attention_output_pre_projection",
            "pending_attention_projection", "pending_post_attention_residual",
            "pending_mlp_input", "pending_mlp_output",
        })
        self.assertEqual(components["pending_attention_input"]["max_abs_error"], 0)
        # Different matrix shapes can differ even on CPU; test the comparator
        # against identical captured states rather than assuming bitwise parity.
        self.assertEqual(compare_layers(cached, cached)["first_layer_with_nonidentical_output"], None)

        changed = {index: dict(row) for index, row in cached.items()}
        changed[0]["output"] = cached[0]["output"].clone()
        changed[0]["output"][0] += 1
        report = compare_layers(cached, changed)
        self.assertEqual(report["first_layer_with_nonidentical_output"], 0)
        self.assertGreater(report["layers"][0]["output_max_abs_error"], 0)


if __name__ == "__main__":
    unittest.main()
