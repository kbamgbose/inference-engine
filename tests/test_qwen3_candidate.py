"""Candidate replay and reporting contracts without weights, FlashInfer, or CUDA."""

import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

import inference_engine.qwen3_candidate as candidate
from inference_engine.packed_qwen3 import PackedForwardOutput
from inference_engine.page_allocator import PageAllocator
from inference_engine.qwen3_candidate import compare_case, driver_metadata, load_reference, main
from inference_engine.qwen3_reference import MODEL_ID, REVISION, MAX_NEW_TOKENS, EOS_TOKEN_ID


class FakeExecutor:
    def __init__(self, rows, allocator):
        self.rows, self.allocator = rows, allocator
        self.calls = []
        self.requires_worker_restart = False
        self.fail_at = None
        self.completion_failure = False

    def __call__(self, tokens, plan):
        step = len(self.calls)
        self.calls.append((tokens.tolist(), plan))
        current = self.allocator.allocation(plan.request_ids[0])
        assert (current.committed_len if current else 0) == int(plan.committed_lengths[0])
        if step == self.fail_at:
            self.requires_worker_restart = self.completion_failure
            raise RuntimeError("injected execution failure")
        return PackedForwardOutput(self.rows[step:step + 1].bfloat16(),
                                   plan.output_request_ids, plan.logit_row_indices.clone())


class Qwen3CandidateTests(unittest.TestCase):
    def setUp(self):
        self.reference = torch.tensor([[0., 4., 1., 2.], [0., 1., 4., 2.], [0., 1., 2., 4.]])
        self.allocator = PageAllocator(num_pages=2, page_size=4, max_context=16)
        self.executor = FakeExecutor(self.reference, self.allocator)

    def replay(self):
        return compare_case(self.executor, self.allocator, [7, 8, 9], [1, 2, 3],
                            self.reference, request_id="case")

    def test_replay_uses_real_reservations_and_does_not_cache_final_selected_token(self):
        result = self.replay()
        self.assertTrue(result["passed"])
        self.assertEqual([tokens for tokens, _ in self.executor.calls], [[7, 8, 9], [1], [2]])
        self.assertEqual([r["cached_positions_after_forward"] for r in result["steps"]], [3, 4, 5])
        self.assertEqual([r["allocated_pages"] for r in result["steps"]], [1, 1, 2])
        self.assertEqual([r["forwarded_tokens"] for r in result["steps"]], [3, 1, 1])
        self.assertIsNone(self.allocator.allocation("case"))
        self.assertEqual(self.allocator.free_page_count, 2)

    def test_wrong_greedy_id_does_not_change_next_input_and_all_logits_are_checked(self):
        self.executor.rows = self.reference.clone()
        self.executor.rows[0, 0] = 8  # Flip greedy choice at the first step.
        self.executor.rows[1, 0] = 1  # Violate a losing logit without flipping greedy.
        result = self.replay()
        self.assertFalse(result["passed"])
        self.assertEqual(self.executor.calls[1][0], [1])
        self.assertEqual(result["steps"][0]["candidate_greedy_id"], 0)
        self.assertEqual(result["steps"][1]["candidate_greedy_id"], 2)
        self.assertGreater(result["steps"][1]["logit_violations"], 0)
        self.assertTrue(result["steps"][2]["passed"])

    def test_completed_execution_failure_aborts_growth_and_releases_history(self):
        self.executor.fail_at = 2  # Cross a page boundary after two committed steps.
        with self.assertRaisesRegex(RuntimeError, "injected execution"):
            self.replay()
        self.assertEqual(self.allocator.free_page_count, 2)
        self.assertIsNone(self.allocator.allocation("case"))
        reservation = self.allocator.reserve({"next": 1})
        self.allocator.abort(reservation)

    def test_completion_failure_keeps_pages_reserved_and_prevents_reuse(self):
        self.executor.fail_at, self.executor.completion_failure = 2, True
        with self.assertRaisesRegex(RuntimeError, "injected execution"):
            self.replay()
        self.assertEqual(self.allocator.free_page_count, 0)
        self.assertEqual(self.allocator.allocation("case").committed_len, 4)
        with self.assertRaisesRegex(RuntimeError, "outstanding reservation"):
            self.allocator.reserve({"next": 1})

    def test_nonfinite_logits_and_wrong_output_ownership_fail_without_commit(self):
        bad_outputs = [
            PackedForwardOutput(torch.full((1, 4), float("nan"), dtype=torch.bfloat16),
                                ("case",), torch.tensor([2])),
            PackedForwardOutput(self.reference[:1].bfloat16(), ("other",), torch.tensor([2])),
            PackedForwardOutput(self.reference[:1].bfloat16(), ("case",), torch.tensor([0])),
        ]
        for output in bad_outputs:
            with self.subTest(output=output), patch.object(FakeExecutor, "__call__", return_value=output):
                with self.assertRaises(RuntimeError):
                    self.replay()
                self.assertEqual(self.allocator.free_page_count, 2)
                self.assertIsNone(self.allocator.allocation("case"))

    def test_saved_artifact_validation_rejects_tampering(self):
        fixture = {"name": "fixture", "input_ids": [1, 2, 3],
                   "prompt_utf8_sha256": "prompt-hash", "token_ids_compact_json_sha256": "ids-hash"}
        saved = {"name": "fixture", "prompt_tokens": 3, "logits_tensor": "fixture",
                 "prompt_utf8_sha256": "prompt-hash", "token_ids_compact_json_sha256": "ids-hash",
                 "generated_ids": [1] * MAX_NEW_TOKENS, "stop_reason": "generation limit",
                 "cached_positions_after_forward": list(range(3, 3 + MAX_NEW_TOKENS))}
        report = {"model_id": MODEL_ID, "revision": REVISION, "max_new_tokens": MAX_NEW_TOKENS,
                  "eos_token_id": EOS_TOKEN_ID,
                  "execution": "Hugging Face eager attention, BF16, greedy, cached, unpadded",
                  "cases": [saved]}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            logits = self.reference[:1].repeat(MAX_NEW_TOKENS, 1)
            save_file({"fixture": logits}, str(directory / "logits.safetensors"))
            path = directory / "results.json"
            path.write_text(json.dumps(report))
            loaded, _ = load_reference(directory, [fixture], vocab_size=4)
            self.assertEqual(loaded, report)
            for key, bad in (("generated_ids", [2] * MAX_NEW_TOKENS),
                             ("cached_positions_after_forward", [0] * MAX_NEW_TOKENS),
                             ("token_ids_compact_json_sha256", "changed"),
                             ("stop_reason", "eos")):
                with self.subTest(key=key):
                    changed = json.loads(json.dumps(report))
                    changed["cases"][0][key] = bad
                    path.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        load_reference(directory, [fixture], vocab_size=4)

    def test_driver_is_queried_separately_and_unavailable_is_explicit(self):
        with patch("inference_engine.qwen3_candidate.subprocess.run",
                   return_value=SimpleNamespace(stdout="595.112.07\n595.112.07\n")) as run:
            self.assertEqual(driver_metadata()["version"], "595.112.07")
            self.assertIn("--query-gpu=driver_version", run.call_args.args[0])
        with patch("inference_engine.qwen3_candidate.subprocess.run", side_effect=FileNotFoundError("missing")):
            result = driver_metadata()
            self.assertIsNone(result["version"])
            self.assertIn("missing", result["error"])

    def test_cli_never_overwrites_existing_output(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text("original")
            with patch("sys.argv", ["checker", "--output-json", str(path)]), \
                 patch("inference_engine.qwen3_candidate.AutoModelForCausalLM.from_pretrained") as load, \
                 patch("sys.stderr"):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                load.assert_not_called()
            self.assertEqual(path.read_text(), "original")

    def test_cli_saves_numerical_and_execution_failures_with_nonzero_exit(self):
        software = {"python": candidate.platform.python_version(), "torch": torch.__version__,
                    "transformers": candidate.transformers.__version__, "torch_cuda_build": torch.version.cuda}
        reference = {"software": software,
                     "hardware": {"gpu": "test GPU", "vram_bytes": 100, "compute_capability": [9, 0]},
                     "cases": [{"generated_ids": [1, 2, 3]}]}
        model = Mock(config=SimpleNamespace(eos_token_id=EOS_TOKEN_ID, vocab_size=candidate.VOCAB_SIZE,
                                           max_position_embeddings=16))
        model.parameters.return_value = []
        model.to.return_value.eval.return_value = model
        replacements = {
            "load_fixtures": Mock(return_value=[{"name": "case", "input_ids": [7, 8, 9]}]),
            "load_reference": Mock(return_value=(reference, {"case": self.reference})),
            "version": Mock(return_value=candidate.FLASHINFER_VERSION),
            "driver_metadata": Mock(return_value={"version": "test", "source": "nvidia-smi", "error": None}),
            "PagedKVPool": Mock(return_value=SimpleNamespace(device=torch.device("cpu"), payload_bytes=123)),
            "PagedAttention": Mock(),
            "PackedQwen3Model": Mock(return_value=SimpleNamespace(requires_worker_restart=False)),
        }
        cuda = Mock()
        cuda.is_available.return_value = cuda.is_bf16_supported.return_value = True
        cuda.get_device_properties.return_value = SimpleNamespace(name="test GPU", total_memory=100, major=9, minor=0)
        cuda.max_memory_allocated.return_value = 456
        cuda.max_memory_reserved.return_value = 789
        with TemporaryDirectory() as tmp:
            for index, outcome in enumerate(({"passed": False, "steps": [{"passed": False}]},
                                             RuntimeError("kernel failure"))):
                path = Path(tmp) / f"report{index}.json"
                with self.subTest(outcome=outcome), ExitStack() as stack:
                    stack.enter_context(patch.multiple(candidate, **replacements))
                    stack.enter_context(patch.object(candidate.torch, "cuda", cuda))
                    stack.enter_context(patch.object(candidate.AutoModelForCausalLM, "from_pretrained", return_value=model))
                    comparison = Mock(side_effect=outcome) if isinstance(outcome, Exception) else Mock(return_value=outcome)
                    stack.enter_context(patch.object(candidate, "compare_case", comparison))
                    stack.enter_context(patch("sys.argv", ["checker", "--output-json", str(path)]))
                    stack.enter_context(patch("builtins.print"))
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 1)
                report = json.loads(path.read_text())
                self.assertFalse(report["passed"])
                self.assertEqual(report["nvidia_driver"]["version"], "test")
                if isinstance(outcome, Exception):
                    self.assertIn("kernel failure", report["cases"][0]["error"])
                else:
                    self.assertEqual(report["cases"][0]["peak_cuda_allocated_bytes"], 456)


if __name__ == "__main__":
    unittest.main()
