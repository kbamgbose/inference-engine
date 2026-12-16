"""Packed layer wiring against HF, without model downloads or CUDA claims."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer, Qwen3RotaryEmbedding, eager_attention_forward,
)

from inference_engine.forward_plan import RequestAppend, build_forward_plan
from inference_engine.packed_qwen3 import PackedQwen3DecoderLayer, PackedQwen3Model
from inference_engine.paged_kv import PagedKVPool


class DenseTestAttention:
    """Test double: logical per-request KV, deliberately no physical paging."""

    def __init__(self, pool, module):
        self.pool, self.module = pool, module
        self.num_q_heads = module.config.num_attention_heads
        self.history = {}
        self.events = []

    def append(self, layer, keys, values, metadata):
        self.events.append("append")
        self.last_keys, self.last_values = keys.clone(), values.clone()
        self.asserted_metadata = metadata
        for i, request in enumerate(self.plan.request_ids):
            lo, hi = self.plan.append_indptr[i:i + 2].tolist()
            old_k, old_v = self.history.get(request, (keys[:0], values[:0]))
            self.history[request] = (torch.cat((old_k, keys[lo:hi])),
                                     torch.cat((old_v, values[lo:hi])))

    def run_layer(self, layer, queries):
        self.events.append("attention")
        self.last_queries = queries.clone()
        outputs = []
        for i, request in enumerate(self.plan.request_ids):
            lo, hi = self.plan.append_indptr[i:i + 2].tolist()
            keys, values = self.history[request]
            positions = self.plan.position_ids[lo:hi]
            mask = torch.zeros(hi - lo, keys.shape[0], dtype=torch.bfloat16)
            mask.masked_fill_(torch.arange(keys.shape[0])[None] > positions[:, None], -torch.inf)
            result, _ = eager_attention_forward(
                self.module, queries[lo:hi].transpose(0, 1)[None],
                keys.transpose(0, 1)[None], values.transpose(0, 1)[None],
                mask[None, None], scaling=self.pool.head_dim ** -0.5,
            )
            outputs.append(result[0])
        return torch.cat(outputs)


class PackedQwen3Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.config = Qwen3Config(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=64,
        )
        self.config._attn_implementation = "eager"
        self.layer = Qwen3DecoderLayer(self.config, 0).to(torch.bfloat16).eval()
        self.rope = Qwen3RotaryEmbedding(self.config)
        self.pool = PagedKVPool(num_pages=5, num_layers=1, page_size=4,
                                num_kv_heads=2, head_dim=8, device="cpu")
        self.attention = DenseTestAttention(self.pool, self.layer.self_attn)
        self.adapter = PackedQwen3DecoderLayer(self.layer, self.pool, self.attention)

    @torch.inference_mode()
    def test_mixed_packed_layer_matches_independent_hf_requests_and_cached_kv(self):
        caches = {name: DynamicCache(config=self.config) for name in ("A", "B")}
        batches = [
            [RequestAppend("B", "prefill", 0, 3, (2,)),
             RequestAppend("A", "prefill", 0, 5, (3, 0))],
            [RequestAppend("B", "prefill", 3, 2, (2, 4)),
             RequestAppend("A", "decode", 5, 1, (3, 0))],
        ]
        for requests in batches:
            plan = build_forward_plan(requests, num_pages=5, page_size=4, max_context=64)
            metadata = self.pool.prepare_append(plan)
            self.attention.plan = plan
            hidden = torch.randn(plan.position_ids.numel(), 32, dtype=torch.bfloat16)
            original = hidden.clone()
            cos, sin = self.rope(hidden, plan.position_ids[None])
            expected, expected_k, expected_v, expected_q = [], [], [], []
            for i, name in enumerate(plan.request_ids):
                lo, hi = plan.append_indptr[i:i + 2].tolist()
                end = plan.target_lengths[i]
                positions = plan.position_ids[lo:hi]
                mask = torch.zeros(hi - lo, end, dtype=torch.bfloat16)
                mask.masked_fill_(torch.arange(end)[None] > positions[:, None], -torch.inf)

                def record(module, query, key, value, *args, **kwargs):
                    expected_q.append(query[0].transpose(0, 1).clone())
                    return eager_attention_forward(module, query, key, value, *args, **kwargs)

                with patch("transformers.models.qwen3.modeling_qwen3.eager_attention_forward", side_effect=record):
                    expected.append(self.layer(
                        hidden[None, lo:hi], attention_mask=mask[None, None],
                        position_embeddings=(cos[:, lo:hi], sin[:, lo:hi]),
                        past_key_values=caches[name], use_cache=True,
                    )[0])
                expected_k.append(caches[name].layers[0].keys[0, :, -(hi - lo):].transpose(0, 1))
                expected_v.append(caches[name].layers[0].values[0, :, -(hi - lo):].transpose(0, 1))
            with patch.object(self.pool, "append_layer", side_effect=self.attention.append), \
                 patch.object(self.layer, "forward", side_effect=AssertionError("Packed path called HF layer forward")):
                actual = self.adapter(hidden, (cos[0], sin[0]), metadata)
            # Synthetic BF16 wiring bounds, not a replacement for model-logit criteria.
            for actual_tensor, reference in (
                (actual, torch.cat(expected)),
                (self.attention.last_keys, torch.cat(expected_k)),
                (self.attention.last_values, torch.cat(expected_v)),
                (self.attention.last_queries, torch.cat(expected_q)),
            ):
                torch.testing.assert_close(actual_tensor, reference, atol=0.01, rtol=0.01)
            torch.testing.assert_close(hidden, original, atol=0, rtol=0)
            self.assertIs(self.attention.asserted_metadata, metadata)
            self.assertFalse(actual.requires_grad)
        self.assertEqual(self.attention.events, ["append", "attention"] * 2)
        self.assertIs(self.adapter.layer, self.layer)

    def test_rejects_incompatible_layer_configuration(self):
        with patch.object(self.layer, "training", True):
            with self.assertRaisesRegex(ValueError, "eval"):
                PackedQwen3DecoderLayer(self.layer, self.pool, self.attention)
        with patch.object(self.attention, "num_q_heads", 8):
            with self.assertRaisesRegex(ValueError, "query heads"):
                PackedQwen3DecoderLayer(self.layer, self.pool, self.attention)
        with patch.object(self.pool, "head_dim", 16):
            with self.assertRaisesRegex(ValueError, "head geometry"):
                PackedQwen3DecoderLayer(self.layer, self.pool, self.attention)
        with patch.object(self.layer.self_attn, "sliding_window", 16):
            with self.assertRaisesRegex(ValueError, "full attention"):
                PackedQwen3DecoderLayer(self.layer, self.pool, self.attention)
        with self.assertRaisesRegex(ValueError, "same pool"):
            PackedQwen3DecoderLayer(self.layer, self.pool, SimpleNamespace(pool=object()))
        self.layer.float()
        with self.assertRaisesRegex(ValueError, "BF16"):
            PackedQwen3DecoderLayer(self.layer, self.pool, self.attention)

    def test_invalid_input_fails_before_cache_write(self):
        plan = build_forward_plan([RequestAppend("A", "prefill", 0, 2, (0,))],
                                  num_pages=5, page_size=4, max_context=64)
        metadata = self.pool.prepare_append(plan)
        hidden = torch.zeros(2, 32, dtype=torch.bfloat16)
        cos, sin = self.rope(hidden, plan.position_ids)
        with patch.object(self.pool, "append_layer") as append:
            for x, pair in ((hidden[:1], (cos, sin)), (hidden.float(), (cos, sin)),
                            (hidden, (cos[:1], sin)), (hidden, (cos.float(), sin)),
                            (hidden.clone().requires_grad_(), (cos, sin))):
                with self.assertRaises(ValueError):
                    self.adapter(x, pair, metadata)
            append.assert_not_called()

    def test_attention_failure_propagates_after_append_without_committing(self):
        plan = build_forward_plan([RequestAppend("A", "prefill", 0, 1, (0,))],
                                  num_pages=5, page_size=4, max_context=64)
        metadata = self.pool.prepare_append(plan)
        hidden = torch.zeros(1, 32, dtype=torch.bfloat16)
        cos, sin = self.rope(hidden, plan.position_ids)
        events = []
        def fail(*args):
            events.append("attention")
            raise RuntimeError("kernel failure")
        with patch.object(self.pool, "append_layer", side_effect=lambda *args: events.append("append")), \
             patch.object(self.attention, "run_layer", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "kernel failure"):
                self.adapter(hidden, (cos, sin), metadata)
        self.assertEqual(events, ["append", "attention"])
        self.assertEqual(plan.committed_lengths.tolist(), [0])


class DenseModelAttention:
    """Independent logical KV per layer; records the executor lifecycle."""

    def __init__(self, pool, model):
        self.pool = pool
        self.num_q_heads = model.config.num_attention_heads
        self.layers = [DenseTestAttention(pool, layer.self_attn) for layer in model.model.layers]
        self.active = False
        self.events = []

    def begin_forward(self, plan):
        if self.active:
            raise RuntimeError("Already active")
        self.events.append("begin")
        self.active = True
        for layer in self.layers:
            layer.plan = plan

    def append(self, index, keys, values, metadata):
        self.events.append(("append", index))
        self.layers[index].append(index, keys, values, metadata)

    def run_layer(self, index, queries):
        if not self.active:
            raise RuntimeError("Not active")
        self.events.append(("attention", index))
        return self.layers[index].run_layer(index, queries)

    def end_forward(self):
        self.events.append("end")
        self.active = False


class PackedQwen3ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(83)
        config = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=64,
        )
        config._attn_implementation = "eager"
        self.model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        self.pool = PagedKVPool(num_pages=5, num_layers=2, page_size=4,
                                num_kv_heads=2, head_dim=8, device="cpu")
        self.attention = DenseModelAttention(self.pool, self.model)
        self.executor = PackedQwen3Model(self.model, self.pool, self.attention)

    def plan(self, requests=None):
        return build_forward_plan(
            requests or [RequestAppend("A", "prefill", 0, 2, (0,))],
            num_pages=5, page_size=4, max_context=64,
        )

    @torch.inference_mode()
    def test_complete_model_matches_hf_and_preserves_output_ownership(self):
        caches = {name: DynamicCache(config=self.model.config) for name in ("A", "B")}
        cases = [
            ([RequestAppend("B", "prefill", 0, 3, (2,), emit_logits=False),
              RequestAppend("A", "prefill", 0, 5, (3, 0))],
             {"A": [1, 2, 3, 4, 5], "B": [6, 7, 8]}),
            ([RequestAppend("B", "prefill", 3, 2, (2, 4)),
              RequestAppend("A", "decode", 5, 1, (3, 0))],
             {"A": [9], "B": [10, 11]}),
        ]
        for requests, ids in cases:
            plan = self.plan(requests)
            references = {}
            for name in plan.request_ids:
                references[name] = self.model(
                    input_ids=torch.tensor([ids[name]]), past_key_values=caches[name],
                    use_cache=True, logits_to_keep=1,
                ).logits[0, -1]
            packed = torch.tensor([token for name in plan.request_ids for token in ids[name]])
            with patch.object(self.pool, "append_layer", side_effect=self.attention.append), \
                 patch.object(self.pool, "prepare_append", wraps=self.pool.prepare_append) as prepare, \
                 patch.object(self.model.model.rotary_emb, "forward", wraps=self.model.model.rotary_emb.forward) as rope, \
                 patch.object(self.model.lm_head, "forward", wraps=self.model.lm_head.forward) as head, \
                 patch.object(self.model, "forward", side_effect=AssertionError("HF model forward used")):
                output = self.executor(packed, plan)
            self.assertEqual(output.request_ids, plan.output_request_ids)
            torch.testing.assert_close(output.logit_row_indices, plan.logit_row_indices)
            self.assertNotEqual(output.logit_row_indices.data_ptr(), plan.logit_row_indices.data_ptr())
            expected = torch.stack([references[name] for name in output.request_ids])
            torch.testing.assert_close(output.logits, expected, atol=0.01, rtol=0.01)
            torch.testing.assert_close(output.logits.argmax(-1), expected.argmax(-1), atol=0, rtol=0)
            self.assertEqual(output.logits.dtype, torch.bfloat16)
            prepare.assert_called_once()
            rope.assert_called_once()
            self.assertEqual(head.call_args.args[0].shape, (len(output.request_ids), 32))
            torch.testing.assert_close(rope.call_args.args[1], plan.position_ids[None])
            for i, layer in enumerate(self.attention.layers):
                for name in plan.request_ids:
                    actual_k, actual_v = layer.history[name]
                    torch.testing.assert_close(actual_k, caches[name].layers[i].keys[0].transpose(0, 1),
                                               atol=0.01, rtol=0.01)
                    torch.testing.assert_close(actual_v, caches[name].layers[i].values[0].transpose(0, 1),
                                               atol=0.01, rtol=0.01)
        self.assertEqual(self.attention.events, ["begin", ("append", 0), ("attention", 0),
                                               ("append", 1), ("attention", 1), "end"] * 2)
        self.assertFalse(self.attention.active)

    def test_partial_prefill_only_writes_all_layers_without_head_projection(self):
        plan = self.plan([RequestAppend("C", "prefill", 0, 2, (1,), emit_logits=False)])
        with patch.object(self.pool, "append_layer", side_effect=self.attention.append), \
             patch.object(self.model.lm_head, "forward", side_effect=AssertionError("Unneeded head call")):
            output = self.executor(torch.tensor([1, 2]), plan)
        self.assertEqual(output.logits.shape, (0, 64))
        self.assertEqual(output.request_ids, ())
        self.assertEqual(output.logit_row_indices.numel(), 0)
        for layer in self.attention.layers:
            self.assertEqual(layer.history["C"][0].shape[0], 2)

    def test_success_waits_before_retiring_attention(self):
        with patch.object(self.pool, "append_layer", side_effect=self.attention.append), \
             patch.object(self.executor, "_synchronize", side_effect=lambda: self.attention.events.append("sync")):
            self.executor(torch.tensor([1, 2]), self.plan())
        self.assertEqual(self.attention.events[-2:], ["sync", "end"])

    def test_layer_failure_drains_work_before_retiring_attention(self):
        with patch.object(self.pool, "append_layer", side_effect=self.attention.append), \
             patch.object(self.model.model.layers[1].mlp, "forward", side_effect=RuntimeError("MLP failure")), \
             patch.object(self.executor, "_synchronize", side_effect=lambda: self.attention.events.append("sync")):
            with self.assertRaisesRegex(RuntimeError, "MLP failure"):
                self.executor(torch.tensor([1, 2]), self.plan())
        self.assertEqual(self.attention.events[-2:], ["sync", "end"])
        self.assertFalse(self.attention.active)
        self.assertFalse(self.executor.requires_worker_restart)
        # Writes are not rolled back: caller must abort, then overwrite on retry.
        self.assertEqual(self.attention.layers[1].history["A"][0].shape[0], 2)

    def test_completion_failure_disables_executor_and_does_not_retire_attention(self):
        with patch.object(self.pool, "append_layer", side_effect=self.attention.append), \
             patch.object(self.executor, "_synchronize", side_effect=RuntimeError("CUDA failure")):
            with self.assertRaisesRegex(RuntimeError, "CUDA failure"):
                self.executor(torch.tensor([1, 2]), self.plan())
        self.assertTrue(self.attention.active)
        self.assertTrue(self.executor.requires_worker_restart)
        self.assertNotIn("end", self.attention.events)
        with self.assertRaisesRegex(RuntimeError, "unusable"):
            self.executor(torch.tensor([1, 2]), self.plan())

    def test_planning_failure_drains_staged_work_without_ending_unopened_scope(self):
        with patch.object(self.attention, "begin_forward", side_effect=RuntimeError("Planning failure")), \
             patch.object(self.executor, "_synchronize") as sync, \
             patch.object(self.pool, "append_layer") as append:
            with self.assertRaisesRegex(RuntimeError, "Planning failure"):
                self.executor(torch.tensor([1, 2]), self.plan())
        sync.assert_called_once()
        append.assert_not_called()
        self.assertEqual(self.attention.events, [])
        self.assertFalse(self.executor.requires_worker_restart)

    def test_bad_tokens_and_geometry_fail_before_planning(self):
        plan = self.plan()
        with patch.object(self.executor, "_synchronize") as sync:
            for tokens in (torch.tensor([1]), torch.tensor([[1, 2]]),
                           torch.tensor([1., 2.]), torch.tensor([-1, 2]), torch.tensor([64, 2])):
                with self.assertRaises(ValueError):
                    self.executor(tokens, plan)
            sync.assert_not_called()
        self.assertEqual(self.attention.events, [])
        with patch.object(self.pool, "num_layers", 1):
            with self.assertRaisesRegex(ValueError, "layer counts"):
                PackedQwen3Model(self.model, self.pool, self.attention)
        with patch.object(self.model.model.rotary_emb, "rope_type", "dynamic"):
            with self.assertRaisesRegex(ValueError, "default RoPE"):
                PackedQwen3Model(self.model, self.pool, self.attention)


if __name__ == "__main__":
    unittest.main()
