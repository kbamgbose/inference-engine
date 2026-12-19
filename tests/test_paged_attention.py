"""Independent dense attention oracle and phase/visibility contract tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from inference_engine.forward_plan import RequestAppend, build_forward_plan
from inference_engine.paged_kv import PagedKVPool
from inference_engine.paged_attention import PagedAttention, _plan_phase, _run_phases


# Precommitted synthetic attention-output bounds, NOT the model-logit contract.
ATOL, RTOL = 0.01, 0.01


def dense_reference(q, k, v, committed_len):
    """CPU FP64 math on the same BF16 inputs, with an explicit absolute mask."""
    group = q.shape[1] // k.shape[1]
    q = q.double()
    k = k.double().repeat_interleave(group, dim=1)
    v = v.double().repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * q.shape[-1] ** -0.5
    visible = torch.arange(k.shape[0])[None, :] <= (
        committed_len + torch.arange(q.shape[0])[:, None]
    )
    scores.masked_fill_(~visible[None], -torch.inf)
    return torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), v)


def mixed_requests():
    return [
        RequestAppend("B", "prefill", 0, 19, (1, 4)),
        RequestAppend("A", "decode", 32, 1, (6, 2, 8)),
        RequestAppend("C", "prefill", 17, 3, (0, 5)),
        RequestAppend("D", "decode", 7, 1, (7,)),
    ]


class PagedAttentionContractTests(unittest.TestCase):
    def test_prefill_plan_failure_leaves_adapter_inactive_and_retry_uses_new_plan(self):
        # Exercise the real lifecycle on CPU with wrapper test doubles, without
        # constructing CUDA workspaces or claiming FlashInfer recovery coverage.
        attention = object.__new__(PagedAttention)
        attention.pool = PagedKVPool(num_pages=9, num_layers=1, device="cpu")
        attention.num_q_heads = 32
        attention._decode_wrapper, attention._prefill_wrapper = Mock(), Mock()
        attention._plan = attention._decode = attention._prefill = None
        failed = build_forward_plan(mixed_requests(), num_pages=9, max_context=64)
        attention._prefill_wrapper.plan.side_effect = RuntimeError("prefill planning failed")

        with self.assertRaisesRegex(RuntimeError, "prefill planning failed"):
            attention.begin_forward(failed)
        attention._decode_wrapper.plan.assert_called_once()
        attention._prefill_wrapper.plan.assert_called_once()
        self.assertIsNone(attention._plan)
        self.assertIsNone(attention._decode)
        self.assertIsNone(attention._prefill)
        with self.assertRaisesRegex(RuntimeError, "Begin a forward"):
            attention.run_layer(0, torch.zeros(24, 32, 128, dtype=torch.bfloat16))
        attention._decode_wrapper.run.assert_not_called()
        attention._prefill_wrapper.run.assert_not_called()

        # Different owners, pages, and row counts expose stale phase metadata.
        retry = build_forward_plan([
            RequestAppend("new-prefill", "prefill", 0, 2, (3,)),
            RequestAppend("new-decode", "decode", 1, 1, (0,)),
        ], num_pages=9, max_context=64)
        attention._prefill_wrapper.plan.side_effect = None
        attention.begin_forward(retry)
        self.assertIs(attention._plan, retry)
        self.assertEqual(attention._decode.request_ids, ("new-decode",))
        self.assertEqual(attention._prefill.request_ids, ("new-prefill",))
        self.assertEqual(attention._decode.pages.indices.tolist(), [0])
        self.assertEqual(attention._prefill.pages.indices.tolist(), [3])
        self.assertEqual(attention._decode_wrapper.plan.call_count, 2)
        self.assertEqual(attention._prefill_wrapper.plan.call_count, 2)
        attention._decode_wrapper.run.side_effect = lambda q, cache, out: out.fill_(1)
        attention._prefill_wrapper.run.side_effect = lambda q, cache, out: out.fill_(2)
        actual = attention.run_layer(0, torch.zeros(3, 32, 128, dtype=torch.bfloat16))
        expected = torch.tensor([1, 2, 2], dtype=torch.bfloat16)[:, None, None].expand_as(actual)
        torch.testing.assert_close(actual, expected)
        attention.end_forward()
        self.assertIsNone(attention._plan)
        self.assertIsNone(attention._decode)
        self.assertIsNone(attention._prefill)

    def test_phase_planning_pins_mask_scale_dtype_and_rebased_tables(self):
        pool = PagedKVPool(num_pages=9, num_layers=1, device="cpu")
        plan = build_forward_plan(mixed_requests(), num_pages=9, max_context=64)
        decode, prefill = Mock(), Mock()
        d = _plan_phase(decode, plan.decode, pool, 32, prefill=False)
        p = _plan_phase(prefill, plan.prefill, pool, 32, prefill=True)
        for wrapper in (decode, prefill):
            wrapper.plan.assert_called_once()
            options = wrapper.plan.call_args.kwargs
            self.assertEqual(options["pos_encoding_mode"], "NONE")
            self.assertEqual(options["q_data_type"], torch.bfloat16)
            self.assertEqual(options["kv_data_type"], torch.bfloat16)
            self.assertEqual(options["sm_scale"], 128 ** -0.5)
            self.assertFalse(options["non_blocking"])
        self.assertTrue(prefill.plan.call_args.kwargs["causal"])
        self.assertFalse(prefill.plan.call_args.kwargs["use_fp16_qk_reduction"])
        self.assertEqual(d.pages.indices.tolist(), [6, 2, 8, 7])
        self.assertEqual(p.pages.indices.tolist(), [1, 4, 0, 5])
        self.assertEqual(p.pages.indptr.tolist(), [0, 2, 4])
        self.assertEqual(p.qo_indptr.tolist(), [0, 19, 22])
        self.assertNotEqual(p.pages.indices.data_ptr(), plan.prefill.pages.indices.data_ptr())

    def test_planning_keeps_host_tables_and_stages_only_page_indices(self):
        # The meta device has no backing storage. It distinguishes host inputs
        # from staged inputs locally; this does not execute a CUDA transfer.
        pool = SimpleNamespace(device=torch.device("meta"), num_kv_heads=8,
                               page_size=16, head_dim=128)
        plan = build_forward_plan(mixed_requests(), num_pages=9, max_context=64)
        for phase, prefill in ((plan.decode, False), (plan.prefill, True)):
            with self.subTest(prefill=prefill):
                wrapper = Mock()
                staged = _plan_phase(wrapper, phase, pool, 32, prefill=prefill)
                self.assertIs(staged.qo_indptr, phase.qo_indptr)
                self.assertIs(staged.pages.indptr, phase.pages.indptr)
                self.assertIs(staged.pages.last_page_len, phase.pages.last_page_len)
                self.assertEqual(staged.pages.indices.device, pool.device)
                self.assertEqual(staged.pages.indices.dtype, torch.int32)
                self.assertEqual(staged.pages.indices.shape, phase.pages.indices.shape)
                args = wrapper.plan.call_args.args
                host_tables = (args[0], args[1], args[3]) if prefill else (args[0], args[2])
                for tensor in host_tables:
                    self.assertEqual(tensor.device.type, "cpu")
                    self.assertEqual(tensor.dtype, torch.int32)
                    self.assertTrue(tensor.is_contiguous())
                self.assertIs(args[2 if prefill else 1], staged.pages.indices)

    def test_output_rows_stay_packed_and_run_does_not_replan(self):
        pool = PagedKVPool(num_pages=9, num_layers=2, device="cpu")
        plan = build_forward_plan(mixed_requests(), num_pages=9, max_context=64)
        decode, prefill = Mock(), Mock()
        d = _plan_phase(decode, plan.decode, pool, 32, prefill=False)
        p = _plan_phase(prefill, plan.prefill, pool, 32, prefill=True)
        decode.run.side_effect = lambda q, cache, out: out.copy_(q + 1)
        prefill.run.side_effect = lambda q, cache, out: out.copy_(q + 2)
        q = torch.zeros(24, 32, 128, dtype=torch.bfloat16)
        for layer in range(2):
            output = _run_phases(q, pool.layer(layer), d, p, decode, prefill)
            self.assertTrue(torch.all(output[:2] == 1))
            self.assertTrue(torch.all(output[2:] == 2))
        self.assertEqual(decode.plan.call_count, 1)
        self.assertEqual(prefill.plan.call_count, 1)
        self.assertEqual(decode.run.call_count, 2)

    def test_empty_phase_is_not_planned_or_run(self):
        pool = PagedKVPool(num_pages=1, num_layers=1, device="cpu")
        for request in (RequestAppend("A", "prefill", 0, 1, (0,)),
                        RequestAppend("A", "decode", 1, 1, (0,))):
            plan = build_forward_plan([request], num_pages=1, max_context=64)
            decode, prefill = Mock(), Mock()
            decode.run.side_effect = prefill.run.side_effect = lambda q, cache, out: out.copy_(q)
            d = _plan_phase(decode, plan.decode, pool, 32, prefill=False)
            p = _plan_phase(prefill, plan.prefill, pool, 32, prefill=True)
            q = torch.ones(1, 32, 128, dtype=torch.bfloat16)
            torch.testing.assert_close(_run_phases(q, pool.layer(0), d, p, decode, prefill), q)
            unused = decode if request.phase == "prefill" else prefill
            unused.plan.assert_not_called()
            unused.run.assert_not_called()

    def test_dense_oracle_has_offset_causality_and_gqa_head_mapping(self):
        q = torch.zeros(2, 8, 4, dtype=torch.bfloat16)
        k = torch.zeros(3, 2, 4, dtype=torch.bfloat16)
        v = torch.tensor([1, 3, 8], dtype=torch.bfloat16)[:, None, None].expand(3, 2, 4).clone()
        v[:, 1] += 10
        output = dense_reference(q, k, v, committed_len=1)
        self.assertTrue(torch.all(output[0, :4] == 2))
        self.assertTrue(torch.all(output[0, 4:] == 12))
        self.assertTrue(torch.all(output[1, :4] == 4))
        self.assertTrue(torch.all(output[1, 4:] == 14))

    def test_constructor_rejects_cpu_and_invalid_head_groups(self):
        pool = PagedKVPool(num_pages=1, num_layers=1, device="cpu")
        with self.assertRaisesRegex(ValueError, "multiple"):
            PagedAttention(pool, num_q_heads=31)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            PagedAttention(pool)


@unittest.skipUnless(torch.cuda.is_available(), "Real paged attention requires CUDA")
class PagedAttentionCudaTests(unittest.TestCase):
    def setUp(self):
        self.pool = PagedKVPool(num_pages=9, num_layers=2, device="cuda")
        self.attention = PagedAttention(self.pool)

    def populate(self, requests, *, zeros=False):
        """Seed history from independent sequences; append new tokens via real kernel."""
        plan = build_forward_plan(requests, num_pages=9, max_context=64)
        by_id = {r.request_id: r for r in requests}
        metadata = self.pool.prepare_append(plan)
        generator = torch.Generator().manual_seed(901)
        layers = []
        for layer in range(2):
            self.pool.layer(layer).fill_(777)  # Poison free pages and unwritten tails.
            qs, ks, vs, references = [], [], [], []
            for request_id in plan.request_ids:
                r = by_id[request_id]
                total = r.committed_len + r.append_count
                q = torch.randn(r.append_count, 32, 128, generator=generator).bfloat16()
                k = torch.randn(total, 8, 128, generator=generator).bfloat16()
                v = torch.randn(total, 8, 128, generator=generator).bfloat16()
                if zeros:
                    q.zero_()
                    k.zero_()
                    v = torch.arange(total).bfloat16()[:, None, None].expand(total, 8, 128).clone()
                # Populate only committed history; the oracle never reads physical storage.
                for position in range(r.committed_len):
                    page, slot = r.page_ids[position // 16], position % 16
                    self.pool.layer(layer)[page, 0, slot] = k[position].to(self.pool.device)
                    self.pool.layer(layer)[page, 1, slot] = v[position].to(self.pool.device)
                qs.append(q)
                ks.append(k[r.committed_len:])
                vs.append(v[r.committed_len:])
                references.append(dense_reference(q, k, v, r.committed_len))
            self.pool.append_layer(layer, torch.cat(ks).to(self.pool.device),
                                   torch.cat(vs).to(self.pool.device), metadata)
            layers.append((torch.cat(qs).to(self.pool.device), torch.cat(references)))
        return plan, layers

    def test_mixed_and_single_phase_outputs_match_dense_reference(self):
        cases = [mixed_requests(), [RequestAppend("P", "prefill", 0, 19, (5, 1))],
                 [RequestAppend("D", "decode", 32, 1, (6, 2, 8))]]
        for requests in cases:
            plan, layers = self.populate(requests)
            self.attention.begin_forward(plan)
            with self.assertRaises(RuntimeError):
                self.attention.begin_forward(plan)
            with self.assertRaises(ValueError):
                self.attention.run_layer(0, layers[0][0].float())
            for layer, (q, expected) in enumerate(layers):
                actual = self.attention.run_layer(layer, q).cpu().double()
                torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
            torch.cuda.synchronize(self.pool.device)
            self.attention.end_forward()
            with self.assertRaises(RuntimeError):
                self.attention.run_layer(0, layers[0][0])

    def test_future_other_request_and_unwritten_slots_are_invisible(self):
        plan, layers = self.populate(mixed_requests(), zeros=True)
        self.attention.begin_forward(plan)
        q, expected = layers[0]
        before = self.attention.run_layer(0, q).clone()
        torch.testing.assert_close(before.cpu().double(), expected, atol=ATOL, rtol=RTOL)
        # Packed order A, D, B, C: C's rows are 21..23 (positions 17..19).
        # Change C's final value: earlier C queries and every other request
        # must stay identical; C's final query must change substantially.
        self.pool.layer(0)[5, 1, 3].fill_(1000)  # C logical position 19.
        after = self.attention.run_layer(0, q)
        torch.testing.assert_close(after[:23], before[:23], atol=0, rtol=0)
        self.assertGreater((after[23] - before[23]).abs().max().item(), 1.0)
        baseline = after.clone()
        # Change every invalid tail and the completely free page, K and V.
        for r in mixed_requests():
            total = r.committed_len + r.append_count
            last = (total - 1) % 16 + 1
            self.pool.layer(0)[r.page_ids[-1], :, last:].fill_(-1000)
        self.pool.layer(0)[3].fill_(-1000)
        after_poison = self.attention.run_layer(0, q)
        torch.testing.assert_close(after_poison, baseline, atol=0, rtol=0)
        torch.cuda.synchronize(self.pool.device)
        self.attention.end_forward()


if __name__ == "__main__":
    unittest.main()
