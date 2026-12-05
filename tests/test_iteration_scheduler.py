"""Check request membership and phase transitions at iteration boundaries."""

import unittest

from inference_engine.iteration_scheduler import (
    IterationScheduler, ScheduledRequest,
)


def request(request_id: str) -> ScheduledRequest:
    return ScheduledRequest(request_id, prompt_tokens=5, max_new_tokens=10)


class IterationSchedulerTests(unittest.TestCase):
    def test_arrival_waits_for_boundary_and_completed_slot_is_reused(self):
        scheduler = IterationScheduler(max_active=2, max_pending=2)
        scheduler.submit(request("A"))
        scheduler.submit(request("B"))

        first = scheduler.begin_iteration()
        self.assertEqual([item.request_id for item in first.prefill], ["A", "B"])
        self.assertEqual(first.decode, ())

        scheduler.submit(request("C"))
        self.assertEqual(scheduler.pending_count, 1)
        self.assertEqual(scheduler.active_count, 2)
        with self.assertRaises(RuntimeError):
            scheduler.begin_iteration()

        scheduler.end_iteration(["A"])
        second = scheduler.begin_iteration()
        self.assertEqual([item.request_id for item in second.prefill], ["C"])
        self.assertEqual([item.request_id for item in second.decode], ["B"])

        scheduler.end_iteration(["B"])
        third = scheduler.begin_iteration()
        self.assertEqual(third.prefill, ())
        self.assertEqual([item.request_id for item in third.decode], ["C"])
        scheduler.end_iteration(["C"])
        self.assertIsNone(scheduler.begin_iteration())

    def test_pending_limit_and_fifo_admission(self):
        scheduler = IterationScheduler(max_active=1, max_pending=2)
        scheduler.submit(request("A"))
        scheduler.submit(request("B"))
        with self.assertRaises(OverflowError):
            scheduler.submit(request("C"))

        self.assertEqual(scheduler.begin_iteration().prefill[0].request_id, "A")
        scheduler.end_iteration(["A"])
        self.assertEqual(scheduler.begin_iteration().prefill[0].request_id, "B")

    def test_invalid_completion_does_not_change_running_iteration(self):
        scheduler = IterationScheduler(max_active=1, max_pending=1)
        scheduler.submit(request("A"))
        scheduler.begin_iteration()
        with self.assertRaises(ValueError):
            scheduler.end_iteration(["missing"])
        with self.assertRaises(ValueError):
            scheduler.end_iteration(["A", "A"])
        scheduler.end_iteration([])
        self.assertEqual(scheduler.begin_iteration().decode[0].request_id, "A")

    def test_duplicate_and_invalid_requests_are_rejected(self):
        scheduler = IterationScheduler(max_active=1, max_pending=1)
        with self.assertRaises(ValueError):
            scheduler.submit(ScheduledRequest("", 5, 10))
        with self.assertRaises(ValueError):
            scheduler.submit(ScheduledRequest("A", 0, 10))
        scheduler.submit(request("A"))
        with self.assertRaises(ValueError):
            scheduler.submit(request("A"))
        scheduler.begin_iteration()
        with self.assertRaises(ValueError):
            scheduler.submit(request("A"))
        scheduler.end_iteration(["A"])
        scheduler.submit(request("A"))


if __name__ == "__main__":
    unittest.main()
