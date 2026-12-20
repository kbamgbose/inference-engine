"""Candidate replay and reporting contracts without weights, FlashInfer, or CUDA."""

import json
import math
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
from inference_engine.qwen3_candidate import (
    compare_case, compare_hf_case, compare_logits, driver_metadata, load_reference, main,
)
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


class LogitMetricTests(unittest.TestCase):
    def test_identical_and_constant_shift_pass_despite_legacy_violations(self):
        reference = torch.arange(32).float() / 4
        for offset in (0, 16):
            result = compare_logits(reference + offset, reference)
            self.assertTrue(result["passed"])
            self.assertLess(result["js_divergence"], 1e-7)
            self.assertLess(result["top20_log_softmax_max_abs_diff"], 1e-6)
            self.assertEqual(result["centered_logit_p99_abs_diff"], 0)
            self.assertEqual(result["logit_violations"], 32 if offset else 0)

    def test_kl_js_match_independent_scalar_formula_and_js_is_symmetric(self):
        ref, cand = torch.tensor([2., 1., -3.]), torch.tensor([1., 2., -4.])
        def probabilities(values):
            exp = [math.exp(x) for x in values]
            return [x / sum(exp) for x in exp]
        p, q = probabilities(ref.tolist()), probabilities(cand.tolist())
        m = [(a + b) / 2 for a, b in zip(p, q)]
        kl = sum(a * math.log(a / b) for a, b in zip(p, q))
        js = sum((a * math.log(a / c) + b * math.log(b / c)) / 2 for a, b, c in zip(p, q, m))
        result = compare_logits(cand, ref)
        reverse = compare_logits(ref, cand)
        self.assertAlmostEqual(result["kl_reference_to_candidate"], kl, places=6)
        self.assertAlmostEqual(result["js_divergence"], js, places=6)
        self.assertAlmostEqual(result["js_divergence"], reverse["js_divergence"], places=6)

    def test_top20_uses_full_normalizer_and_reference_selection(self):
        ref = torch.arange(24).float() / 10
        cand = ref.clone()
        cand[0] = 12  # Outside reference top-20; changes their probabilities via normalization.
        result = compare_logits(cand, ref)
        indices = ref.topk(20).indices
        expected = ((cand - cand.logsumexp(0))[indices]
                    - (ref - ref.logsumexp(0))[indices]).abs().max()
        self.assertEqual(result["top20_count"], 20)
        self.assertAlmostEqual(result["top20_log_softmax_max_abs_diff"], float(expected), places=5)
        self.assertFalse(result["gate_passed"]["top20_log_softmax"])
        self.assertFalse(result["gate_passed"]["js_divergence"])

    def test_centered_p99_catches_broad_tail_drift_but_ignores_one_outlier(self):
        ref = torch.full((1000,), -100.)
        ref[:20] = torch.arange(20).float()
        isolated = ref.clone()
        isolated[-1] -= 1
        result = compare_logits(isolated, ref)
        self.assertTrue(result["passed"])
        self.assertGreater(result["centered_logit_max_abs_diff"], 0.9)
        broad = ref.clone()
        broad[20:510] += 0.5
        broad[510:] -= 0.5
        result = compare_logits(broad, ref)
        self.assertEqual(result["failed_gates"], ["centered_logit_p99"])

    def test_near_tie_is_warning_only_for_greedy_gate(self):
        ref = torch.tensor([0.01, 0., -20.])
        result = compare_logits(torch.tensor([0., 0.01, -20.]), ref)
        self.assertTrue(result["passed"])
        self.assertFalse(result["greedy_match"])
        self.assertEqual(result["warnings"], ["near_tie_greedy_mismatch"])
        # A near tie does not waive a large change to the probability distribution.
        result = compare_logits(torch.tensor([0., 5., -20.]), ref)
        self.assertTrue(result["gate_passed"]["greedy_margin"])
        self.assertFalse(result["passed"])
        for margin, allowed in ((0.25, True), (0.5, False)):
            result = compare_logits(torch.tensor([0., margin]), torch.tensor([margin, 0.]))
            self.assertEqual(result["gate_passed"]["greedy_margin"], allowed)

    def test_underflowed_probability_tails_stay_finite_and_invalid_inputs_fail(self):
        result = compare_logits(torch.tensor([0., -2000.]), torch.tensor([0., -1000.]))
        self.assertEqual(result["kl_reference_to_candidate"], 0)
        self.assertEqual(result["js_divergence"], 0)
        json.dumps(result, allow_nan=False)
        for bad in (torch.tensor([float("nan"), 0.]), torch.tensor([float("inf"), 0.]),
                    torch.ones(3), torch.ones(1, 2)):
            with self.assertRaises(ValueError):
                compare_logits(bad, torch.zeros(2))

    def test_summary_separates_warning_from_failures_and_reports_observed_maxima(self):
        warning = compare_logits(torch.tensor([0., 0.01]), torch.tensor([0.01, 0.]))
        failure = compare_logits(torch.tensor([0., 4.]), torch.tensor([4., 0.]))
        summary = candidate.summarize_cases([{"steps": [warning, failure]}, {"error": "injected"}])
        self.assertEqual(summary["measured_steps"], 2)
        self.assertEqual(summary["near_tie_greedy_warnings"], 1)
        self.assertEqual(summary["failed_steps"], 1)
        self.assertEqual(summary["non_near_tie_steps"], 1)
        self.assertEqual(summary["non_near_tie_greedy_matches"], 0)
        self.assertEqual(summary["gate_failure_counts"]["greedy_margin"], 1)
        self.assertEqual(summary["observed_maxima"]["js_divergence"], failure["js_divergence"])
        self.assertIsNone(candidate.summarize_cases([])["observed_maxima"]["js_divergence"])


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

    def test_hf_modes_teacher_force_and_check_cached_length(self):
        for cached in (False, True):
            calls = []
            cache = SimpleNamespace(length=0)
            cache.get_seq_length = lambda: cache.length
            rows = self.reference.clone()
            rows[0, 0] = 8  # A mismatch must not change subsequent inputs.
            def forward(**kwargs):
                step = len(calls)
                calls.append(kwargs)
                self.assertEqual(kwargs["use_cache"], cached)
                self.assertEqual(kwargs["logits_to_keep"], 1)
                if cached:
                    self.assertIs(kwargs["past_key_values"], None if step == 0 else cache)
                    cache.length += kwargs["input_ids"].numel()
                else:
                    self.assertNotIn("past_key_values", kwargs)
                return SimpleNamespace(logits=rows[step].bfloat16()[None, None], past_key_values=cache)
            model = Mock(device=torch.device("cpu"), side_effect=forward)
            result = compare_hf_case(model, [7, 8, 9], [1, 2, 3], self.reference, cached=cached)
            self.assertFalse(result["passed"])
            self.assertEqual([c["input_ids"].tolist()[0] for c in calls],
                             [[7, 8, 9], [1], [2]] if cached else
                             [[7, 8, 9], [7, 8, 9, 1], [7, 8, 9, 1, 2]])
            self.assertEqual([r["cached_positions_after_forward"] for r in result["steps"]],
                             [3, 4, 5] if cached else [None, None, None])
        model = Mock(device=torch.device("cpu"), return_value=SimpleNamespace(
            logits=self.reference[:1, None].bfloat16(),
            past_key_values=SimpleNamespace(get_seq_length=lambda: 0)))
        with self.assertRaisesRegex(RuntimeError, "cache did not advance"):
            compare_hf_case(model, [7, 8, 9], [1, 2, 3], self.reference, cached=True)

    def test_full_medium_fused_control_and_direct_comparison_use_saved_prefixes(self):
        # Match medium's actual token counts and page crossing, with tiny fake
        # logits. This exercises orchestration, not a CUDA FlashAttention kernel.
        reference = torch.zeros(16, 24)
        reference[:, 1] = 4
        fused_rows = reference.clone()
        fused_rows[9, 2] = 8  # Fused winner differs from the saved teacher token.
        config = SimpleNamespace(_attn_implementation="sdpa")
        cache = SimpleNamespace(length=0)
        cache.get_seq_length = lambda: cache.length
        calls = []
        flags = lambda: (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled(),
                         torch.backends.cuda.mem_efficient_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled())
        original_flags = flags()
        def forward(**kwargs):
            self.assertEqual(flags(), (True, False, False, False))
            step = len(calls)
            self.assertIs(kwargs["past_key_values"], None if step == 0 else cache)
            calls.append(kwargs["input_ids"].tolist()[0])
            cache.length += kwargs["input_ids"].numel()
            return SimpleNamespace(logits=fused_rows[step].bfloat16()[None, None], past_key_values=cache)
        model = Mock(device=torch.device("cpu"), config=config,
                     model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(config=config))]),
                     side_effect=forward)
        hf_result, captured = candidate.compare_hf_fused_case(model, [7] * 534, [1] * 16, reference)
        self.assertEqual(flags(), original_flags)
        self.assertFalse(hf_result["passed"])
        self.assertEqual(calls, [[7] * 534] + [[1]] * 15)
        self.assertEqual(captured.dtype, torch.float32)
        self.assertEqual(captured.device.type, "cpu")
        torch.testing.assert_close(captured, fused_rows, atol=0, rtol=0)

        allocator = PageAllocator(num_pages=35, page_size=16, max_context=600)
        executor = FakeExecutor(fused_rows, allocator)
        result = compare_case(executor, allocator, [7] * 534, [1] * 16, reference,
                              request_id="medium", hf_fused_logits=captured)
        self.assertFalse(result["passed"])  # Candidate differs from saved eager at step 10.
        self.assertTrue(result["candidate_vs_hf_fused"]["passed"])
        self.assertEqual(result["candidate_vs_hf_fused"]["steps"][9]["reference_greedy_id"], 2)
        self.assertEqual(result["steps"][9]["reference_greedy_id"], 1)
        self.assertEqual(executor.calls[10][0], [1])  # Never feed fused/candidate argmax=2.
        self.assertEqual([r["cached_positions_after_forward"] for r in result["steps"]], list(range(534, 550)))
        self.assertEqual([r["allocated_pages"] for r in result["steps"]], [34] * 11 + [35] * 5)
        self.assertEqual(allocator.free_page_count, 35)
        bad = captured.clone()
        bad[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "HF fused logits"):
            compare_case(executor, allocator, [7] * 534, [1] * 16, reference,
                         request_id="medium", hf_fused_logits=bad)
        self.assertEqual(allocator.free_page_count, 35)

    def test_fused_hf_requires_sdpa_and_restores_flags_on_kernel_failure(self):
        config = SimpleNamespace(_attn_implementation="sdpa")
        model = Mock(device=torch.device("cpu"), config=config,
                     model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(config=config))]),
                     side_effect=RuntimeError("No available kernel"))
        before = torch.backends.cuda.math_sdp_enabled()
        with self.assertRaisesRegex(RuntimeError, "No available kernel"):
            candidate.compare_hf_fused_case(model, [7, 8, 9], [1, 2, 3], self.reference)
        self.assertEqual(torch.backends.cuda.math_sdp_enabled(), before)
        model.assert_called_once()  # No retry/fallback with another backend.
        config._attn_implementation = "eager"
        with self.assertRaisesRegex(ValueError, "requires SDPA"):
            candidate.compare_hf_fused_case(model, [7, 8, 9], [1, 2, 3], self.reference)
        model.assert_called_once()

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
            failed_row = compare_logits(torch.tensor([8., 0., 1., 2.]), self.reference[0])
            for index, outcome in enumerate(({"passed": False, "steps": [failed_row]},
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
                    self.assertEqual(report["summary"]["measured_steps"], 1)
                    self.assertEqual(report["summary"]["greedy_matches"], 0)

            # HF calibration uses the same reporter without installing/allocating FlashInfer.
            path = Path(tmp) / "hf.json"
            with ExitStack() as stack:
                stack.enter_context(patch.multiple(candidate, **replacements))
                stack.enter_context(patch.object(candidate.torch, "cuda", cuda))
                stack.enter_context(patch.object(candidate.AutoModelForCausalLM, "from_pretrained", return_value=model))
                hf_compare = stack.enter_context(patch.object(candidate, "compare_hf_case", return_value={
                    "passed": True, "steps": [compare_logits(self.reference[0], self.reference[0])]}))
                stack.enter_context(patch("sys.argv", ["checker", "--mode", "hf-full-prefix", "--output-json", str(path)]))
                stack.enter_context(patch("builtins.print"))
                for name in ("version", "PagedKVPool", "PagedAttention", "PackedQwen3Model"):
                    replacements[name].reset_mock()
                main()
                for name in ("version", "PagedKVPool", "PagedAttention", "PackedQwen3Model"):
                    replacements[name].assert_not_called()
                self.assertFalse(hf_compare.call_args.kwargs["cached"])
            report = json.loads(path.read_text())
            self.assertTrue(report["passed"])
            self.assertIsNone(report["kv_pool"])
            self.assertEqual(report["criteria"]["version"], "distribution-v1")

            # Fused mode runs only medium, loads SDPA once, and reports the
            # direct pair independently even when eager comparisons fail.
            replacements["load_fixtures"].return_value = [
                {"name": name, "input_ids": [7, 8, 9]} for name in ("short", "medium", "long")]
            multi_reference = {**reference, "cases": reference["cases"] * 3}
            replacements["load_reference"].return_value = (
                multi_reference, {name: self.reference for name in ("short", "medium", "long")})
            control = {"passed": False, "steps": [failed_row]}
            direct = {"passed": True, "steps": [compare_logits(self.reference[0], self.reference[0])]}
            for index, outcome in enumerate((
                    {"passed": False, "steps": [failed_row], "candidate_vs_hf_fused": direct},
                    RuntimeError("candidate failed after HF"))):
                path = Path(tmp) / f"fused{index}.json"
                with ExitStack() as stack:
                    stack.enter_context(patch.multiple(candidate, **replacements))
                    stack.enter_context(patch.object(candidate.torch, "cuda", cuda))
                    loader = stack.enter_context(patch.object(candidate.AutoModelForCausalLM, "from_pretrained", return_value=model))
                    hf = stack.enter_context(patch.object(candidate, "compare_hf_fused_case", return_value=(control, self.reference)))
                    comparison = Mock(side_effect=outcome) if isinstance(outcome, Exception) else Mock(return_value=outcome)
                    stack.enter_context(patch.object(candidate, "compare_case", comparison))
                    stack.enter_context(patch("sys.argv", ["checker", "--mode", "medium-fused", "--output-json", str(path)]))
                    stack.enter_context(patch("builtins.print"))
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 1)
                    loader.assert_called_once()
                    self.assertEqual(loader.call_args.kwargs["attn_implementation"], "sdpa")
                    hf.assert_called_once()
                    comparison.assert_called_once()
                    self.assertEqual(comparison.call_args.kwargs["request_id"], "medium")
                    self.assertIs(comparison.call_args.kwargs["hf_fused_logits"], self.reference)
                report = json.loads(path.read_text())
                self.assertEqual([case["name"] for case in report["cases"]], ["medium"])
                self.assertFalse(report["hf_control_backend"]["fallback_allowed"])
                self.assertFalse(report["comparison_passed"]["hf_fused_vs_saved_eager"])
                self.assertEqual(report["comparison_summaries"]["hf_fused_vs_saved_eager"]["measured_steps"], 1)
                self.assertEqual(report["comparison_passed"]["candidate_vs_hf_fused"], not isinstance(outcome, Exception))


if __name__ == "__main__":
    unittest.main()
