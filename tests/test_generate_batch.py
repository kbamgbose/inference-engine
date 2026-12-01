"""Check that batched prefill and decode keep request rows independent."""

import unittest
from time import perf_counter

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from inference_engine.batch_inputs import pack_equal_length_prompts
from inference_engine.generate_batch import (
    decode_batch_once, generate_fixed_batch, prefill_batch_once,
)
from inference_engine.generate_naive import generate_tokens, prefill


class BatchPrefillTests(unittest.TestCase):
    def test_batched_rows_match_separate_prefill_and_decode(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = GPT2LMHeadModel(GPT2Config(
                vocab_size=32, n_positions=16, n_embd=16, n_layer=2, n_head=2,
                bos_token_id=0, eos_token_id=31,
                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            )).eval()

        prompt_batch = pack_equal_length_prompts(
            [[1, 2, 3], [4, 5, 6]], device="cpu"
        )
        next_ids, batched_cache = prefill_batch_once(model, prompt_batch)

        expected_ids = []
        with torch.inference_mode():
            for row_index in range(prompt_batch.shape[0]):
                single = prefill(model, prompt_batch[row_index:row_index + 1])
                expected_ids.append(single.logits[:, -1, :].argmax(dim=-1).item())
                torch.testing.assert_close(
                    batched_cache.layers[0].keys[row_index:row_index + 1],
                    single.past_key_values.layers[0].keys,
                )

        self.assertEqual(next_ids.shape, (2, 1))
        self.assertEqual(next_ids[:, 0].tolist(), expected_ids)
        self.assertEqual(batched_cache.get_seq_length(), 3)

        second_ids, decoded_cache = decode_batch_once(model, next_ids, batched_cache)
        full_prefixes = torch.cat((prompt_batch, next_ids), dim=1)
        expected_second_ids = []
        with torch.inference_mode():
            for row_index in range(full_prefixes.shape[0]):
                single = prefill(model, full_prefixes[row_index:row_index + 1])
                expected_second_ids.append(
                    single.logits[:, -1, :].argmax(dim=-1).item()
                )
                torch.testing.assert_close(
                    decoded_cache.layers[0].keys[row_index:row_index + 1],
                    single.past_key_values.layers[0].keys,
                )

        self.assertEqual(second_ids.shape, (2, 1))
        self.assertEqual(second_ids[:, 0].tolist(), expected_second_ids)
        self.assertEqual(decoded_cache.get_seq_length(), 4)

    def test_complete_batch_matches_independent_requests_at_context_limit(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            model = GPT2LMHeadModel(GPT2Config(
                vocab_size=32, n_positions=5, n_embd=16, n_layer=2, n_head=2,
                bos_token_id=0, eos_token_id=31,
                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            )).eval()

        prompt_batch = pack_equal_length_prompts(
            [[1, 2, 3], [4, 5, 6]], device="cpu"
        )
        progress, cache = generate_fixed_batch(
            model, prompt_batch, max_new_tokens=4, eos_token_id=None
        )

        for row_index, generated in enumerate(progress.generated_ids):
            single = generate_tokens(
                model, prompt_batch[row_index:row_index + 1],
                max_new_tokens=4, use_kv_cache=True, eos_token_id=None,
                request_start=perf_counter(),
            )
            self.assertEqual(generated, single.output_ids[0, 3:].tolist())
            self.assertEqual(progress.stop_reasons[row_index], single.stop_reason)

        self.assertEqual([len(row) for row in progress.generated_ids], [2, 2])
        self.assertEqual(progress.stop_reasons, ["context limit", "context limit"])
        self.assertEqual(cache.get_seq_length(), 4)

    def test_early_eos_row_stays_finished_while_other_row_continues(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = GPT2LMHeadModel(GPT2Config(
                vocab_size=32, n_positions=16, n_embd=16, n_layer=2, n_head=2,
                bos_token_id=0, eos_token_id=26,
                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            )).eval()

        prompt_batch = pack_equal_length_prompts(
            [[1, 2, 3], [4, 5, 6]], device="cpu"
        )
        progress, cache = generate_fixed_batch(
            model, prompt_batch, max_new_tokens=3, eos_token_id=26
        )

        for row_index, generated in enumerate(progress.generated_ids):
            single = generate_tokens(
                model, prompt_batch[row_index:row_index + 1],
                max_new_tokens=3, use_kv_cache=True, eos_token_id=26,
                request_start=perf_counter(),
            )
            self.assertEqual(generated, single.output_ids[0, 3:].tolist())
            self.assertEqual(progress.stop_reasons[row_index], single.stop_reason)

        self.assertEqual(progress.generated_ids[0], [26])
        self.assertEqual(len(progress.generated_ids[1]), 3)
        self.assertEqual(progress.stop_reasons, ["end of sequence", "generation limit"])
        # The shared cache still has the finished row at every decode position.
        self.assertEqual(cache.layers[0].keys.shape[0], 2)
        self.assertEqual(cache.get_seq_length(), 5)


if __name__ == "__main__":
    unittest.main()
