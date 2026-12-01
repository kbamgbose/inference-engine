"""Check independent completion when fixed-batch rows finish at different steps."""

import unittest

from inference_engine.batch_state import BatchProgress


class BatchProgressTests(unittest.TestCase):
    def test_eos_finishes_one_request_while_another_reaches_budget(self):
        progress = BatchProgress.start(2, max_new_tokens=3, eos_token_id=9)

        progress.record([2, 4])
        self.assertEqual(progress.active_mask, [True, True])

        progress.record([9, 5])
        self.assertEqual(progress.active_mask, [False, True])

        # The model still returns a token for the finished row, but it is not
        # appended to that request's visible output.
        progress.record([7, 6])
        self.assertEqual(progress.generated_ids, [[2, 9], [4, 5, 6]])
        self.assertEqual(progress.stop_reasons, ["end of sequence", "generation limit"])
        self.assertEqual(progress.active_mask, [False, False])


if __name__ == "__main__":
    unittest.main()
