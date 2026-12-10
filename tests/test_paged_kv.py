"""CPU storage/API contracts plus a real, model-free CUDA append test."""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import torch

from inference_engine.forward_plan import RequestAppend, build_forward_plan
from inference_engine.page_allocator import PageAllocator
from inference_engine.paged_kv import PagedKVPool, _dispatch_append


def make_plan():
    return build_forward_plan([
        RequestAppend("A", "decode", 16, 1, (2, 0)),
        RequestAppend("B", "prefill", 0, 3, (1,)),
    ], num_pages=4, max_context=64)


class PagedKVContractTests(unittest.TestCase):
    def test_qwen_geometry_bytes_and_layer_views(self):
        pool = PagedKVPool(num_pages=2, device="cpu")
        self.assertEqual(pool.layer(0).shape, (2, 2, 16, 8, 128))
        self.assertEqual(pool.layer(0).dtype, torch.bfloat16)
        self.assertTrue(pool.layer(0).is_contiguous())
        self.assertEqual(pool.payload_bytes, 2 * 16 * 147456)
        first, again, second = pool.layer(0), pool.layer(0), pool.layer(1)
        self.assertEqual(first.data_ptr(), again.data_ptr())
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        first.fill_(7)
        self.assertTrue(torch.all(again == 7))
        for index in (-1, 36, True):
            with self.assertRaises(ValueError):
                pool.layer(index)

    def test_prepare_keeps_post_append_lengths_and_independent_snapshot(self):
        pool = PagedKVPool(num_pages=4, num_layers=2, device="cpu")
        plan = make_plan()
        metadata = pool.prepare_append(plan)
        self.assertEqual(metadata.token_count, 4)
        self.assertEqual(metadata.batch_indices.tolist(), [0, 1, 1, 1])
        self.assertEqual(metadata.positions.tolist(), [16, 0, 1, 2])
        self.assertEqual(metadata.page_indices.tolist(), [2, 0, 1])
        self.assertEqual(metadata.page_indptr.tolist(), [0, 2, 3])
        self.assertEqual(metadata.last_page_len.tolist(), [1, 3])
        plan.append_positions.fill_(42)
        self.assertEqual(metadata.positions.tolist(), [16, 0, 1, 2])

    def test_dispatch_maps_named_arguments_to_external_api(self):
        pool = PagedKVPool(num_pages=4, num_layers=1, device="cpu")
        metadata = pool.prepare_append(make_plan())
        keys, values = torch.empty(4, 8, 128), torch.empty(4, 8, 128)
        cache, kernel = pool.layer(0), Mock()
        # This tests wiring only, not a substitute CPU implementation of FlashInfer.
        _dispatch_append(kernel, keys, values, cache, metadata)
        kernel.assert_called_once()
        kwargs = kernel.call_args.kwargs
        self.assertEqual(set(kwargs), {
            "append_key", "append_value", "batch_indices", "positions", "paged_kv_cache",
            "kv_indices", "kv_indptr", "kv_last_page_len", "kv_layout",
        })
        for name, tensor in {
            "append_key": keys, "append_value": values, "paged_kv_cache": cache,
            "batch_indices": metadata.batch_indices, "positions": metadata.positions,
            "kv_indices": metadata.page_indices, "kv_indptr": metadata.page_indptr,
            "kv_last_page_len": metadata.last_page_len,
        }.items():
            self.assertIs(kwargs[name], tensor)
        self.assertEqual(kwargs["kv_layout"], "NHD")

    def test_reject_invalid_storage_or_plan(self):
        for args in ({"num_pages": 0}, {"num_layers": True}, {"head_dim": -1},
                     {"device": "mps"}):
            with self.assertRaises(ValueError):
                PagedKVPool(**({"num_pages": 4, "device": "cpu"} | args))
        pool = PagedKVPool(num_pages=4, num_layers=1, device="cpu")
        plan = make_plan()
        for invalid in (replace(plan, num_pages=5), replace(plan, page_size=32),
                        replace(plan, batch_indices=plan.batch_indices.long())):
            with self.assertRaises(ValueError):
                pool.prepare_append(invalid)

    def test_append_rejects_bad_inputs_before_loading_flashinfer(self):
        pool = PagedKVPool(num_pages=4, num_layers=1, device="cpu")
        metadata = pool.prepare_append(make_plan())
        valid = torch.empty(4, 8, 128, dtype=torch.bfloat16)
        bad_inputs = [valid.float(), valid[:1], valid.transpose(0, 1).contiguous(),
                      torch.empty(4, 8, 256, dtype=torch.bfloat16)[:, :, ::2],
                      valid.clone().requires_grad_(True)]
        with patch("inference_engine.paged_kv._load_append_kernel") as load:
            for keys in bad_inputs:
                with self.subTest(shape=keys.shape), self.assertRaises(ValueError):
                    pool.append_layer(0, keys, valid, metadata)
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                pool.append_layer(0, valid, valid, metadata)
            load.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available(), "Real FlashInfer append requires CUDA")
class PagedKVCudaTests(unittest.TestCase):
    def test_real_append_preserves_history_tails_and_layer_isolation(self):
        pool = PagedKVPool(num_pages=5, num_layers=2, device="cuda")
        allocator = PageAllocator(num_pages=5, max_context=64)
        expected = [torch.full_like(pool.layer(i), -1, device="cpu") for i in range(2)]
        for i in range(2):
            pool.layer(i).fill_(-1)

        def execute(targets, phases):
            reservation = allocator.reserve(targets)
            requests = [RequestAppend(
                a.request_id, phases[a.request_id], a.committed_len,
                a.target_len - a.committed_len, a.page_ids,
            ) for a in reservation.appends]
            plan = build_forward_plan(requests, num_pages=5, max_context=64)
            metadata = pool.prepare_append(plan)
            ownership = {a.request_id: a for a in reservation.appends}
            for layer in range(2):
                # Exactly representable BF16 markers vary across vector components.
                keys = (torch.arange(metadata.token_count * 8 * 128)
                        .reshape(metadata.token_count, 8, 128) % 61 + layer * 64).bfloat16()
                values = -keys - 2
                # Independent address oracle uses reservation page tuples, not the
                # flattened device page table passed to the kernel.
                row = 0
                for request_id in plan.request_ids:
                    append = ownership[request_id]
                    for position in range(append.committed_len, append.target_len):
                        page = append.page_ids[position // 16]
                        expected[layer][page, 0, position % 16] = keys[row]
                        expected[layer][page, 1, position % 16] = values[row]
                        row += 1
                pool.append_layer(layer, keys.to(pool.device), values.to(pool.device), metadata)
                torch.cuda.synchronize(pool.device)
                # Compare the ENTIRE layer, including untouched history, tails,
                # and free pages; another layer must remain unchanged.
                for index in range(2):
                    torch.testing.assert_close(pool.layer(index).cpu(), expected[index], rtol=0, atol=0)
            allocator.commit(reservation)

        execute({"A": 16}, {"A": "prefill"})
        execute({"B": 19, "A": 17}, {"B": "prefill", "A": "decode"})
        allocator.release("B")
        execute({"C": 2, "A": 18}, {"C": "prefill", "A": "decode"})


if __name__ == "__main__":
    unittest.main()
