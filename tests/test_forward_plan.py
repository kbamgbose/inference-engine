"""Verify packed append addresses, phase-local tables, and output ownership."""

from dataclasses import replace
import unittest

import torch

from inference_engine.forward_plan import INT32_MAX, RequestAppend, build_forward_plan


class ForwardPlanTests(unittest.TestCase):
    def test_mixed_batch_rebases_tables_and_selects_request_outputs(self):
        requests = (
            RequestAppend("B", "prefill", 0, 5, (2,)),
            RequestAppend("A", "decode", 19, 1, (7, 4)),
        )
        plan = build_forward_plan(requests, num_pages=8, max_context=64)
        self.assertEqual(plan.request_ids, ("A", "B"))
        self.assertEqual(plan.committed_lengths.tolist(), [19, 0])
        self.assertEqual(plan.target_lengths.tolist(), [20, 5])
        self.assertEqual(plan.append_indptr.tolist(), [0, 1, 6])
        self.assertEqual(plan.batch_indices.tolist(), [0, 1, 1, 1, 1, 1])
        self.assertEqual(plan.append_positions.tolist(), [19, 0, 1, 2, 3, 4])
        self.assertEqual(plan.position_ids.tolist(), plan.append_positions.tolist())
        self.assertEqual(plan.pages.indptr.tolist(), [0, 2, 3])
        self.assertEqual(plan.pages.indices.tolist(), [7, 4, 2])
        self.assertEqual(plan.pages.last_page_len.tolist(), [4, 5])
        self.assertEqual(plan.decode.pages.indptr.tolist(), [0, 2])
        self.assertEqual(plan.prefill.pages.indptr.tolist(), [0, 1])
        self.assertEqual(plan.prefill.pages.indices.tolist(), [2])
        self.assertEqual(plan.prefill.qo_indptr.tolist(), [0, 5])
        self.assertEqual((plan.prefill.token_start, plan.prefill.token_end), (1, 6))
        hidden = torch.arange(6 * 4).reshape(6, 4)
        self.assertEqual(hidden.index_select(0, plan.logit_row_indices).tolist(),
                         [hidden[0].tolist(), hidden[5].tolist()])
        self.assertEqual(plan.output_request_ids, ("A", "B"))
        self.assertEqual(requests[0].committed_len, 0)
        self.assertEqual(requests[1].committed_len, 19)

    def test_physical_writes_reconstruct_each_request_and_hide_unwritten_tail(self):
        requests = (
            RequestAppend("A", "decode", 16, 1, (5, 1)),
            RequestAppend("B", "prefill", 0, 19, (3, 0)),
        )
        plan = build_forward_plan(requests, num_pages=6, max_context=64)
        # Scalar markers stand in for per-token KV vectors; sentinel marks unused memory.
        pool = torch.full((6, 16), -1, dtype=torch.int64)
        pool[5] = torch.arange(16)
        markers = torch.tensor([16] + list(range(100, 119)))
        for marker, request_index, position in zip(
            markers, plan.batch_indices.tolist(), plan.append_positions.tolist()
        ):
            table_offset = int(plan.pages.indptr[request_index]) + position // 16
            page = int(plan.pages.indices[table_offset])
            pool[page, position % 16] = marker
        for index, expected in enumerate((list(range(17)), list(range(100, 119)))):
            start, end = plan.pages.indptr[index:index + 2].tolist()
            physical_pages = plan.pages.indices[start:end].long()
            visible = pool[physical_pages].flatten()[:int(plan.target_lengths[index])]
            self.assertEqual(visible.tolist(), expected)
        self.assertEqual(pool[1, 1:].tolist(), [-1] * 15)
        self.assertEqual(pool[0, 3:].tolist(), [-1] * 13)

    def test_full_page_is_sixteen_and_next_append_requires_a_new_page(self):
        before = RequestAppend("A", "prefill", 0, 16, (3,))
        first = build_forward_plan([before], num_pages=5, max_context=64)
        self.assertEqual(first.pages.last_page_len.tolist(), [16])
        next_step = RequestAppend("A", "decode", 16, 1, (3, 1))
        second = build_forward_plan([next_step], num_pages=5, max_context=64)
        self.assertEqual(second.pages.last_page_len.tolist(), [1])
        with self.assertRaisesRegex(ValueError, "page count"):
            build_forward_plan([replace(next_step, page_ids=(3,))], num_pages=5, max_context=64)

    def test_partial_prefill_has_positions_but_no_logit_row(self):
        request = RequestAppend("A", "prefill", 16, 3, (4, 1), emit_logits=False)
        plan = build_forward_plan([request], num_pages=5, max_context=64)
        self.assertIsNone(plan.decode)
        self.assertEqual(plan.position_ids.tolist(), [16, 17, 18])
        self.assertEqual(plan.logit_row_indices.shape, (0,))
        self.assertEqual(plan.logit_row_indices.dtype, torch.int64)
        self.assertEqual(plan.output_request_ids, ())
        final = build_forward_plan([replace(request, emit_logits=True)], num_pages=5, max_context=64)
        self.assertEqual(final.logit_row_indices.tolist(), [2])

    def test_phase_order_is_stable_and_kernel_metadata_is_int32_on_cpu(self):
        requests = (
            RequestAppend("P", "prefill", 0, 1, (0,)),
            RequestAppend("D2", "decode", 2, 1, (1,)),
            RequestAppend("D1", "decode", 2, 1, (2,)),
        )
        plan = build_forward_plan(requests, num_pages=3, max_context=64)
        self.assertEqual(plan.request_ids, ("D2", "D1", "P"))
        for tensor in (plan.append_indptr, plan.batch_indices, plan.append_positions,
                       plan.pages.indptr, plan.pages.indices, plan.pages.last_page_len):
            self.assertEqual(tensor.dtype, torch.int32)
            self.assertEqual(tensor.device.type, "cpu")
        self.assertEqual(plan.position_ids.dtype, torch.int64)
        self.assertEqual(plan.logit_row_indices.dtype, torch.int64)

    def test_invalid_lengths_phases_and_ownership_are_rejected(self):
        valid = RequestAppend("A", "decode", 19, 1, (0, 1))
        invalid = (
            replace(valid, request_id=""), replace(valid, phase="unknown"),
            replace(valid, committed_len=-1), replace(valid, committed_len=0),
            replace(valid, append_count=0), replace(valid, append_count=2),
            replace(valid, emit_logits=False), replace(valid, append_count=True),
            replace(valid, committed_len=64), replace(valid, page_ids=(0, 0)),
            replace(valid, page_ids=(0, 4)), replace(valid, page_ids=(0, -1)),
        )
        for request in invalid:
            with self.subTest(request=request), self.assertRaises(ValueError):
                build_forward_plan([request], num_pages=4, max_context=64)
        for requests in ([], [valid, valid], [valid, replace(valid, request_id="B")]):
            with self.subTest(requests=requests), self.assertRaises(ValueError):
                build_forward_plan(requests, num_pages=4, max_context=64)

    def test_offset_overflow_is_rejected_before_tensor_allocation(self):
        requests = [RequestAppend(str(i), "prefill", 0, INT32_MAX, (i,)) for i in range(2)]
        with self.assertRaisesRegex(ValueError, "offsets exceed"):
            build_forward_plan(requests, num_pages=2, max_context=INT32_MAX, page_size=INT32_MAX)


if __name__ == "__main__":
    unittest.main()
