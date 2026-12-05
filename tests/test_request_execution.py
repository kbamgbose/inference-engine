"""Check independent KV ownership across interleaved model steps."""

import unittest
from time import perf_counter

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from inference_engine.generate_naive import generate_tokens
from inference_engine.request_execution import RequestExecution


def tiny_model(*, positions: int = 12) -> GPT2LMHeadModel:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return GPT2LMHeadModel(GPT2Config(
            vocab_size=32, n_positions=positions, n_embd=16, n_layer=2, n_head=2,
            bos_token_id=0, eos_token_id=31,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        )).eval()


class RequestExecutionTests(unittest.TestCase):
    def test_interleaved_requests_match_independent_generation(self):
        model = tiny_model()
        prompt_a = torch.tensor([[1, 2, 3]], dtype=torch.long)
        prompt_b = torch.tensor([[4, 5]], dtype=torch.long)
        a = RequestExecution.start(
            "A", prompt_a, max_new_tokens=3, eos_token_id=None
        )
        b = RequestExecution.start(
            "B", prompt_b, max_new_tokens=2, eos_token_id=None
        )

        a.step(model)
        b.step(model)
        self.assertIsNot(a.cache, b.cache)
        self.assertEqual(a.cache.get_seq_length(), 3)
        self.assertEqual(b.cache.get_seq_length(), 2)

        a.step(model)
        self.assertEqual(b.cache.get_seq_length(), 2)
        b.step(model)
        a.step(model)

        for state, prompt, budget in ((a, prompt_a, 3), (b, prompt_b, 2)):
            expected = generate_tokens(
                model, prompt, max_new_tokens=budget, use_kv_cache=True,
                eos_token_id=None, request_start=perf_counter(),
            )
            self.assertEqual(
                list(state.generated_ids), expected.output_ids[0, prompt.shape[1]:].tolist()
            )
            self.assertEqual(state.stop_reason, expected.stop_reason)
            self.assertIsNone(state.cache)
            self.assertIsNone(state.pending_token)
            with self.assertRaises(RuntimeError):
                state.step(model)

    def test_context_limit_stops_before_an_extra_forward(self):
        model = tiny_model(positions=5)
        prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        state = RequestExecution.start(
            "A", prompt, max_new_tokens=3, eos_token_id=None
        )

        self.assertIsInstance(state.step(model), int)
        self.assertIsNone(state.step(model))
        self.assertEqual(state.stop_reason, "context limit")
        self.assertEqual(len(state.generated_ids), 1)
        self.assertIsNone(state.cache)

    def test_eos_stops_and_releases_cache(self):
        model = tiny_model()
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        baseline = generate_tokens(
            model, prompt, max_new_tokens=1, use_kv_cache=True,
            eos_token_id=None, request_start=perf_counter(),
        )
        first_id = baseline.output_ids[0, -1].item()
        state = RequestExecution.start(
            "A", prompt, max_new_tokens=3, eos_token_id=first_id
        )

        self.assertEqual(state.step(model), first_id)
        self.assertEqual(state.generated_ids, (first_id,))
        self.assertEqual(state.stop_reason, "end of sequence")
        self.assertIsNone(state.cache)


if __name__ == "__main__":
    unittest.main()
