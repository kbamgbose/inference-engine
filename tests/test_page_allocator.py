"""Ownership, transactional capacity failure, and forward-plan integration."""

from dataclasses import replace
import random
import unittest

from inference_engine.forward_plan import RequestAppend, build_forward_plan
from inference_engine.page_allocator import PageAllocator


class PageAllocatorTests(unittest.TestCase):
    def test_growth_within_page_and_across_boundary(self):
        pool = PageAllocator(num_pages=3, max_context=64)
        first = pool.reserve({"A": 15})
        self.assertIsNone(pool.allocation("A"))
        self.assertEqual(pool.free_page_count, 2)
        pool.commit(first)
        pages = pool.allocation("A").page_ids
        same_page = pool.reserve({"A": 16})
        self.assertEqual(same_page.new_page_ids, ())
        self.assertEqual(pool.allocation("A").committed_len, 15)
        pool.commit(same_page)
        next_page = pool.reserve({"A": 17})
        self.assertEqual(len(next_page.new_page_ids), 1)
        self.assertEqual(next_page.appends[0].page_ids[:1], pages)
        pool.commit(next_page)
        self.assertEqual(pool.allocation("A").committed_len, 17)
        self.assertEqual(pool.free_page_count, 1)

    def test_batch_capacity_failure_leaves_every_request_unchanged(self):
        pool = PageAllocator(num_pages=2, max_context=64)
        pool.commit(pool.reserve({"A": 16}))
        original = pool.allocation("A")
        with self.assertRaises(MemoryError):
            pool.reserve({"A": 17, "B": 1})
        self.assertEqual(pool.allocation("A"), original)
        self.assertIsNone(pool.allocation("B"))
        self.assertEqual(pool.free_page_count, 1)
        pool.commit(pool.reserve({"B": 1}))

    def test_abort_restores_old_lengths_and_returns_only_new_pages(self):
        pool = PageAllocator(num_pages=4, max_context=64)
        pool.commit(pool.reserve({"A": 15}))
        original = pool.allocation("A")
        reservation = pool.reserve({"A": 17, "B": 17})
        self.assertEqual(pool.free_page_count, 0)
        pool.abort(reservation)
        self.assertEqual(pool.allocation("A"), original)
        self.assertIsNone(pool.allocation("B"))
        self.assertEqual(pool.free_page_count, 3)
        retry = pool.reserve({"A": 17, "B": 17})
        self.assertEqual(retry.appends, reservation.appends)
        pool.abort(retry)
        within_page = pool.reserve({"A": 16})
        pool.abort(within_page)
        self.assertEqual(pool.allocation("A"), original)
        self.assertEqual(pool.free_page_count, 3)

    def test_release_and_reuse_preserve_other_live_requests(self):
        pool = PageAllocator(num_pages=3, max_context=64)
        pool.commit(pool.reserve({"A": 17, "B": 1}))
        a_pages = pool.allocation("A").page_ids
        b = pool.allocation("B")
        pool.release("A")
        pool.commit(pool.reserve({"C": 17}))
        self.assertEqual(pool.allocation("C").page_ids, a_pages)
        self.assertEqual(pool.allocation("B"), b)
        with self.assertRaises(KeyError):
            pool.release("A")

    def test_overlapping_operations_and_stale_handles_are_rejected(self):
        pool = PageAllocator(num_pages=3, max_context=64)
        other = PageAllocator(num_pages=3, max_context=64)
        reservation = pool.reserve({"A": 1})
        foreign = other.reserve({"A": 1})
        with self.assertRaises(RuntimeError):
            pool.reserve({"B": 1})
        with self.assertRaises(RuntimeError):
            pool.release("A")
        for handle in (foreign, replace(reservation)):
            with self.assertRaises(RuntimeError):
                pool.commit(handle)
        pool.commit(reservation)
        next_step = pool.reserve({"A": 2})
        with self.assertRaises(RuntimeError):
            pool.abort(reservation)
        pool.abort(next_step)
        with self.assertRaises(RuntimeError):
            pool.commit(next_step)

    def test_invalid_inputs_do_not_reserve_pages(self):
        for kwargs in ({"num_pages": 0}, {"page_size": True}, {"max_context": 2**31}):
            with self.assertRaises(ValueError):
                PageAllocator(**({"num_pages": 4, "max_context": 64} | kwargs))
        pool = PageAllocator(num_pages=4, max_context=64)
        pool.commit(pool.reserve({"A": 16}))
        for targets in ({}, {"": 1}, {"B": 0}, {"B": True}, {"B": 65},
                        {"A": 16}, {"A": 15}, {"B": 1, "C": -1}):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                pool.reserve(targets)
            self.assertEqual(pool.free_page_count, 3)
            self.assertIsNone(pool.allocation("B"))

    def test_reservation_feeds_mixed_forward_plan(self):
        pool = PageAllocator(num_pages=8, max_context=64)
        pool.commit(pool.reserve({"A": 19}))
        reservation = pool.reserve({"B": 5, "A": 20})
        requests = [RequestAppend(
            a.request_id, "decode" if a.request_id == "A" else "prefill",
            a.committed_len, a.target_len - a.committed_len, a.page_ids,
        ) for a in reservation.appends]
        plan = build_forward_plan(requests, num_pages=pool.num_pages,
                                  max_context=pool.max_context, page_size=pool.page_size)
        self.assertEqual(plan.request_ids, ("A", "B"))
        self.assertEqual(plan.target_lengths.tolist(), [20, 5])
        self.assertEqual(plan.logit_row_indices.tolist(), [0, 5])
        self.assertEqual(pool.allocation("A").committed_len, 19)
        self.assertIsNone(pool.allocation("B"))
        pool.commit(reservation)
        self.assertEqual(pool.allocation("A").committed_len, 20)
        self.assertEqual(pool.allocation("B").committed_len, 5)

    def test_seeded_churn_conserves_pages_and_exclusive_ownership(self):
        rng = random.Random(41)
        pool = PageAllocator(num_pages=12, max_context=64)
        expected = {}
        for _ in range(300):
            request_id = str(rng.randrange(8))
            if request_id in expected and rng.random() < 0.4:
                pool.release(request_id)
                del expected[request_id]
            else:
                target = expected.get(request_id, 0) + rng.randint(1, 20)
                try:
                    reservation = pool.reserve({request_id: target})
                except (MemoryError, ValueError):
                    pass
                else:
                    if rng.random() < 0.3:
                        pool.abort(reservation)
                    else:
                        pool.commit(reservation)
                        expected[request_id] = target
            pages = []
            for request_id, length in expected.items():
                allocation = pool.allocation(request_id)
                self.assertEqual(allocation.committed_len, length)
                self.assertEqual(len(allocation.page_ids), (length + 15) // 16)
                pages.extend(allocation.page_ids)
            self.assertEqual(len(pages), len(set(pages)))
            self.assertEqual(len(pages) + pool.free_page_count, pool.num_pages)


if __name__ == "__main__":
    unittest.main()
