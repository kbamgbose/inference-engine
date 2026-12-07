"""Check staggered arrivals and completion across real model forwards."""

import unittest
from time import perf_counter

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from inference_engine.generate_naive import generate_tokens
from inference_engine.iteration_runner import IterationRunner


def tiny_model(*, positions: int = 12) -> GPT2LMHeadModel:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return GPT2LMHeadModel(GPT2Config(
            vocab_size=32, n_positions=positions, n_embd=16, n_layer=2,
            n_head=2, bos_token_id=0, eos_token_id=31,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        )).eval()


class IterationRunnerTests(unittest.TestCase):
    def test_equal_length_prefills_share_forward_then_keep_independent_caches(self):
        model = tiny_model()
        runner = IterationRunner(model, max_active=3, max_pending=3)
        prompts = {
            "A": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "B": torch.tensor([[4, 5]], dtype=torch.long),
            "C": torch.tensor([[6, 7, 8]], dtype=torch.long),
        }
        budgets = {"A": 3, "B": 2, "C": 3}
        for request_id, prompt in prompts.items():
            runner.submit(
                request_id, prompt, max_new_tokens=budgets[request_id],
                eos_token_id=None,
            )

        forward_batch_sizes = []

        def record_forward(_model, _args, kwargs, _output):
            forward_batch_sizes.append(kwargs["input_ids"].shape[0])

        hook = model.register_forward_hook(record_forward, with_kwargs=True)
        first = runner.run_iteration()
        hook.remove()
        self.assertEqual(forward_batch_sizes, [2, 1])
        self.assertEqual({request_id for request_id, _ in first.emitted}, set(prompts))

        a_cache = runner._requests["A"].cache
        c_cache = runner._requests["C"].cache
        self.assertIsNot(a_cache, c_cache)
        self.assertEqual(a_cache.get_seq_length(), 3)
        self.assertEqual(c_cache.get_seq_length(), 3)
        self.assertNotEqual(
            a_cache.layers[0].keys.untyped_storage().data_ptr(),
            c_cache.layers[0].keys.untyped_storage().data_ptr(),
        )

        completed = list(first.completed)
        while (result := runner.run_iteration()) is not None:
            completed.extend(result.completed)
        self.assertEqual({r.request_id for r in completed}, set(prompts))
        for result in completed:
            baseline = generate_tokens(
                model, prompts[result.request_id],
                max_new_tokens=budgets[result.request_id], use_kv_cache=True,
                eos_token_id=None, request_start=perf_counter(),
            )
            self.assertEqual(
                result.generated_ids,
                tuple(baseline.output_ids[0, prompts[result.request_id].shape[1]:].tolist()),
            )

    def test_arrival_during_forward_waits_and_completed_slot_is_reused(self):
        model = tiny_model()
        runner = IterationRunner(model, max_active=2, max_pending=2)
        prompts = {
            "A": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "B": torch.tensor([[4, 5]], dtype=torch.long),
            "C": torch.tensor([[6, 7, 8, 9]], dtype=torch.long),
        }
        budgets = {"A": 1, "B": 3, "C": 2}
        for request_id in ("A", "B"):
            runner.submit(
                request_id, prompts[request_id],
                max_new_tokens=budgets[request_id], eos_token_id=None,
            )

        def submit_during_forward(_model, _inputs, _output):
            hook.remove()
            runner.submit("C", prompts["C"], max_new_tokens=2, eos_token_id=None)

        hook = model.register_forward_hook(submit_during_forward)
        first = runner.run_iteration()
        self.assertEqual([r.request_id for r in first.plan.prefill], ["A", "B"])
        self.assertEqual([r.request_id for r in first.completed], ["A"])
        self.assertEqual(runner.scheduler.pending_count, 1)

        second = runner.run_iteration()
        self.assertEqual([r.request_id for r in second.plan.prefill], ["C"])
        self.assertEqual([r.request_id for r in second.plan.decode], ["B"])
        third = runner.run_iteration()
        self.assertEqual([r.request_id for r in third.plan.decode], ["B", "C"])
        self.assertIsNone(runner.run_iteration())

        results = first.completed + second.completed + third.completed
        self.assertEqual({r.request_id for r in results}, set(prompts))
        self.assertEqual(len(first.emitted + second.emitted + third.emitted), 6)
        for result in results:
            baseline = generate_tokens(
                model, prompts[result.request_id],
                max_new_tokens=budgets[result.request_id], use_kv_cache=True,
                eos_token_id=None, request_start=perf_counter(),
            )
            self.assertEqual(
                result.generated_ids,
                tuple(baseline.output_ids[0, prompts[result.request_id].shape[1]:].tolist()),
            )
            self.assertEqual(result.stop_reason, baseline.stop_reason)

    def test_rejected_submission_does_not_register_request(self):
        runner = IterationRunner(tiny_model(), max_active=1, max_pending=1)
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        runner.submit("A", prompt, max_new_tokens=1, eos_token_id=None)
        with self.assertRaises(OverflowError):
            runner.submit("B", prompt, max_new_tokens=1, eos_token_id=None)
        self.assertEqual([r.request_id for r in runner.run_iteration().completed], ["A"])
        self.assertIsNone(runner.run_iteration())
        runner.submit("B", prompt, max_new_tokens=1, eos_token_id=None)
        self.assertEqual([r.request_id for r in runner.run_iteration().completed], ["B"])

    def test_context_stop_reports_completion_without_emitting_token(self):
        runner = IterationRunner(tiny_model(positions=5), max_active=1, max_pending=1)
        runner.submit(
            "A", torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            max_new_tokens=3, eos_token_id=None,
        )
        self.assertEqual(len(runner.run_iteration().emitted), 1)
        final = runner.run_iteration()
        self.assertEqual(final.emitted, ())
        self.assertEqual(final.completed[0].stop_reason, "context limit")
        self.assertIsNone(runner.run_iteration())


if __name__ == "__main__":
    unittest.main()
