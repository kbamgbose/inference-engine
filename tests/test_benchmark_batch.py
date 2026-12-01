"""Validate batch trial accounting and summary artifacts without CUDA."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from inference_engine.batch_inputs import pack_equal_length_prompts
from inference_engine.benchmark_batch import main, measure_trial, summarize_batch_size


class BatchBenchmarkTests(unittest.TestCase):
    def test_trial_counts_all_rows_and_excludes_cuda_memory_on_cpu(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            model = GPT2LMHeadModel(GPT2Config(
                vocab_size=32, n_positions=8, n_embd=16, n_layer=2, n_head=2,
                bos_token_id=0, eos_token_id=31,
                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            )).eval()
        batch = pack_equal_length_prompts([[1, 2], [1, 2]], device="cpu")

        trial = measure_trial(model, batch, max_new_tokens=2)

        self.assertEqual(trial["generated_tokens"], 4)
        self.assertGreater(trial["generation_seconds"], 0)
        self.assertIsNone(trial["peak_cuda_allocated_bytes"])
        self.assertIsNone(trial["peak_cuda_reserved_bytes"])

    def test_summary_uses_batch_trials_and_total_token_work(self):
        metadata = {
            "prompt_tokens": 2, "max_new_tokens": 2, "gpu_name": "test GPU",
            "model_revision": "test revision",
        }
        trials = [
            {"generation_seconds": 0.1, "generated_tokens": 4,
             "peak_cuda_allocated_bytes": 1048576,
             "peak_cuda_reserved_bytes": 2097152},
            {"generation_seconds": 0.2, "generated_tokens": 4,
             "peak_cuda_allocated_bytes": 3145728,
             "peak_cuda_reserved_bytes": 4194304},
        ]

        row = summarize_batch_size(2, trials, metadata=metadata)

        self.assertAlmostEqual(row["batch_latency_p50_ms"], 150)
        self.assertAlmostEqual(row["batch_latency_p99_ms"], 199)
        self.assertAlmostEqual(row["generation_tokens_per_second"], 8 / 0.3)
        self.assertEqual(row["peak_cuda_allocated_mib"], 3)
        self.assertEqual(row["peak_cuda_reserved_mib"], 4)

    def test_cli_writes_raw_trials_and_one_csv_row_per_batch_size(self):
        class TinyTokenizer:
            def encode(self, prompt, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("Benchmark unexpectedly added special tokens")
                return [1, 2]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            model = GPT2LMHeadModel(GPT2Config(
                vocab_size=32, n_positions=8, n_embd=16, n_layer=2, n_head=2,
                bos_token_id=0, eos_token_id=31,
                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            )).eval()
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw.json"
            summary = Path(directory) / "summary.csv"
            argv = [
                "benchmark_batch", "--revision", "test revision",
                "--batch-sizes", "1", "2", "--max-new-tokens", "2",
                "--warmup-runs", "0", "--trials", "1",
                "--raw-json", str(raw), "--summary-csv", str(summary),
            ]
            with (
                patch("sys.argv", argv),
                patch("inference_engine.benchmark_batch.AutoTokenizer.from_pretrained",
                      return_value=TinyTokenizer()),
                patch("inference_engine.benchmark_batch.AutoModelForCausalLM.from_pretrained",
                      return_value=model),
                redirect_stdout(io.StringIO()),
            ):
                main()

            report = json.loads(raw.read_text())
            with summary.open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([item["batch_size"] for item in report["results"]], [1, 2])
            self.assertEqual(
                [item["trials"][0]["generated_tokens"] for item in report["results"]],
                [2, 4],
            )
            self.assertEqual([int(row["batch_size"]) for row in rows], [1, 2])
            self.assertEqual([int(row["total_generated_tokens"]) for row in rows], [2, 4])
            self.assertTrue(all(row["peak_cuda_allocated_mib"] == "" for row in rows))
            self.assertTrue(report["complete"])

            partial_raw = Path(directory) / "partial.json"
            partial_csv = Path(directory) / "partial.csv"
            partial_argv = argv[:-4] + [
                "--raw-json", str(partial_raw), "--summary-csv", str(partial_csv)
            ]
            first_trial = {
                "generation_seconds": 0.01, "generated_tokens": 2,
                "peak_cuda_allocated_bytes": None,
                "peak_cuda_reserved_bytes": None,
            }
            with (
                patch("sys.argv", partial_argv),
                patch("inference_engine.benchmark_batch.AutoTokenizer.from_pretrained",
                      return_value=TinyTokenizer()),
                patch("inference_engine.benchmark_batch.AutoModelForCausalLM.from_pretrained",
                      return_value=model),
                patch("inference_engine.benchmark_batch.measure_trial",
                      side_effect=[first_trial, RuntimeError("simulated out of memory")]),
                redirect_stdout(io.StringIO()),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated out of memory"):
                    main()

            partial_report = json.loads(partial_raw.read_text())
            with partial_csv.open(newline="") as source:
                partial_rows = list(csv.DictReader(source))
            self.assertFalse(partial_report["complete"])
            self.assertEqual([item["batch_size"] for item in partial_report["results"]], [1])
            self.assertEqual([int(row["batch_size"]) for row in partial_rows], [1])


if __name__ == "__main__":
    unittest.main()
