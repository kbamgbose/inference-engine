# Inference engine project roadmap

Status: agreed project direction; future milestones are not permission to build
them together. This file is the source of truth for **milestone order, scope,
evidence gates, and open decisions**. The
[continuous-batching plan](continuous_batching_plan.md) records what the GPT-2
prototype established and what moves to the modern-model runtime. Each core
feature follows the
[Socratic engineering cycle](../.agents/skills/socratic-engineering/SKILL.md):
design, build, understand, validate, independent assessment, then publish.

See the [engine map](ENGINE.md) for runtime ownership and an example iteration.
Keep milestone status and evidence here. Use the map to check cross-component
assumptions when drafting each major design.

## Project claim we want to earn

Build and explain a single-GPU LLM inference runtime for one pinned, modern
7B–8B model. It should execute BF16/FP16 prefill and decode correctly, schedule
heterogeneous requests, manage paged KV memory under churn, and expose honest
latency, goodput, memory, and quality tradeoffs against a mature serving engine
on the same workload and hardware. A profile should justify one additional
algorithmic or kernel optimization. Publish a design document before each major
implementation and a measured tradeoff report after validation. Pursue a
focused vLLM or SGLang contribution after this foundation is understood.

The project demonstrates engineering judgment and a reproducible experiment;
it does not claim production-scale operation or parity with vLLM/SGLang. Cloud
GPU access means the RTX 4090 used for the GPT-2 prototype is not a design limit.
Multi-node tensor or pipeline parallelism is outside this roadmap.

## Pinned modern-model target

Milestone 2 uses
[Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) at model and tokenizer
revision `b968826d9c46dd6066d109eabc6255188de91218`. The repository is
public and Apache-2.0 licensed. This pin identifies the weights, configuration,
and tokenizer artifacts; the recorded H100 run freezes the reference backend
and runtime library versions for direct comparison. Do not substitute `main`
or a newer revision in a comparison run.

The [pinned configuration](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)
has 36 layers, 32 query heads, 8 key/value heads, head dimension 128, and BF16
weights. Four query heads share each KV head (grouped-query attention). The
reference attention path applies per-head query/key RMS normalization before
rotary position embeddings; a custom model path must preserve that order.
For an unquantized BF16 cache, the calculated key/value tensor payload is
`2 × 36 × 8 × 128 × 2 = 147,456 bytes = 144 KiB` per processed token per
sequence. At 8,192 cached positions this is 1.125 GiB per sequence. These are
logical payload estimates, not measured peak GPU memory or a capacity claim;
paged-block slack, weights, workspaces, and allocator overhead still matter.

Qwen3's chat template enables thinking by default. For the first bounded
serving workload, use `enable_thinking=False` explicitly and keep the rendered
prompt, stopping rules, and decoding policy identical in our runtime and the
reference. Greedy token matching is a numerical correctness check, not a
claim about quality with thinking-mode greedy decoding. The GPU, prompt suite,
precision/error tolerance, and reference backend are specified below.

## Current evidence

- GPT-2 full-prefix and KV-cache greedy paths, fixed equal-length batching,
  CUDA measurements, and a single-request Nsight Systems profile exist.
- Iteration planning, per-request execution state, and equal-length grouped
  prefill are implemented. Decode is still one model call per request.
- [Fixed-batch CUDA measurements](../benchmarks/latency_vs_batch.md) are not
  mixed-arrival serving measurements. The short-request
  [KV comparison](../benchmarks/cuda_comparison.md) did not show a throughput
  gain from caching. These results must not be reused as 7B serving results.
- The detailed GPT-2 status lives in
  [continuous_batching_plan.md](continuous_batching_plan.md). Existing code and
  tests are prototype evidence, not proof of modern-model serving capability.
- The pinned Qwen3 BF16 reference produced full logits and greedy IDs for
  19-, 534-, and 2,073-token prompts on an H100. The saved tensors reproduce
  every reported ID and cache length. This is correctness evidence, not a
  latency or serving-throughput measurement.

GPT-2 prototype closeout status:

| Stage | Status and evidence still needed |
| --- | --- |
| Design | Scope decision made: stop before GPT-2 heterogeneous shared decode; design it for the modern paged executor. |
| Build | Scheduler, per-request state, runner, and equal-length prefill batching exist; decode remains per-request. |
| Understand | Complete for prototype scope: lifecycle, cache-copying boundary, and limits are explained in the continuous-batching closeout; independent A/B/C reasoning was demonstrated. |
| Benchmark and validate | Focused CPU correctness suite passed on 2026-12-06 (10 tests). Earlier fixed-batch CUDA measurements are separate prototype evidence; no grouped-prefill GPU speedup or mixed-arrival serving result is claimed. |
| Socratic assessment | Passed 2026-12-06: independently predicted iteration membership, slot reuse, per-request cache ownership, and cached-position/pending-token state for staggered A/B/C requests. The final selected token's cache boundary was clarified in feedback. |
| Publish | Complete: the prototype closeout was merged in PR #1 on 2026-12-06. This solo repository now uses direct commits/pushes by default. |

## Milestone 2: Qwen3 BF16 reference

The first oracle is the pinned Hugging Face `Qwen3ForCausalLM` and tokenizer,
loaded in BF16 on one CUDA GPU with `attn_implementation="eager"`, evaluation
mode, and inference mode. The exact Transformers/PyTorch/CUDA versions and GPU
will be recorded with the first run; do not silently change them within a
comparison. Eager attention is an inspectable reference implementation, not a
higher-precision truth or serving performance baseline. The workload uses the pinned Qwen chat template with
`enable_thinking=False`, `add_generation_prompt=True`, no sampling, and no
padding for a single request. The reference emits up to 16 greedy tokens,
stopping after the configured EOS token `151645`; compare the selected EOS ID
before stopping. Store the rendered prompt and token IDs so both paths receive
identical inputs. [The model card](https://huggingface.co/Qwen/Qwen3-8B)
documents the thinking switch; the [pinned config](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)
defines the EOS ID and geometry.

For a candidate model path, compare the final-position vocabulary logits at
every generated step **on the same reference token prefix**, after converting
both vectors to FP32. This teacher-forced comparison remains meaningful if
free-running greedy outputs diverge; record that token divergence separately.
**Explicit policy revision agreed on 2026-12-20:** the original per-entry
bound `|candidate-reference| <= 0.125 + 0.02 |reference|` rejected 37/40 steps
in the HF full-prefix versus cached control, and 40/40 in the initial packed
candidate run despite 40/40 matching greedy choices. Preserve those reports
and the old bound as diagnostics; they do not establish distributional error.
The new `distribution-v1` policy uses these provisional user-proposed gates:

| Metric | Gate |
| --- | --- |
| Jensen–Shannon divergence of full-vocabulary softmax distributions | < 1e-4 nats |
| Maximum absolute log-softmax difference at top-20 reference tokens | <= 0.15 |
| p99 absolute difference after subtracting each vector's own vocabulary mean | <= 0.25 |
| Greedy ID mismatch | Hard failure if reference top-two margin > 0.25; otherwise explicit warning |

All numerical gates still apply to near ties. Probabilities use temperature 1
and natural logarithms; p99 uses linear interpolation. KL(reference || candidate),
raw/centered maximum logit differences, and old per-entry violations are reported
without gating. Metrics are calculated per step in FP32 before vectors are
discarded. The JSON records thresholds, failed gates, warnings, and aggregate
observed maxima. No run automatically adjusts a threshold to its observed errors.

Cached HF remains the reference. Use `qwen3_candidate --mode hf-cached` for
repeatability, `--mode hf-full-prefix` for shape-dependent numerical sensitivity,
then `--mode candidate` on the same fixtures/environment. The HF modes use the
same metric implementation; their maxima are calibration evidence, not a universal
BF16 error budget or a candidate correctness certificate. Review calibration
before accepting the proposed gates. Layer diagnostics are deferred unless JS or
top-20 log-probability discrepancies warrant localization; centered-p99 or greedy
failures remain visible and unresolved, rather than silently waived.

The agreed follow-up is `--mode medium-fused`: all 16 medium steps, cached HF
with SDPA forced to PyTorch FlashAttention, followed by the existing paged
FlashInfer candidate using the same loaded weights and saved eager prefixes.
The checker compares HF fused versus saved eager, candidate versus saved eager,
and directly candidate versus HF fused. Unsupported FlashAttention execution
fails without fallback. Fresh HF logits are held briefly on CPU for the direct
pair, not substituted into the historical reference artifact. Per-pair thresholds
are unchanged; top-20 selection and greedy margins use that pair's reference.
This is a fused-versus-fused control, not identical kernels or layer diagnostics.

The fixed input suite is
[tests/fixtures/qwen3_reference_inputs.json](../tests/fixtures/qwen3_reference_inputs.json):
one user chat each of 19, 534, and 2,073 tokens after applying the pinned
non-thinking template. It stores the rendered prompt, exact IDs, and SHA-256
hashes of the UTF-8 prompt and compact JSON ID list. These are unequal prompt
lengths but are run as independent, unpadded requests at this stage. For each
cached run, verify 36 cache
layers, eight KV heads of width 128 per layer, monotonically advancing cache
positions, and no contribution from padding to attention. Heterogeneous
batched execution is a later milestone; this suite first checks independent
sequences. Memory estimates use 144 KiB of logical BF16 KV payload per
processed token per sequence, excluding allocator and attention workspace.

Milestone 2 checklist (the reference run is preserved; candidate executor work
is at **build**, with component validation and code study):

1. **Complete:** freeze exact prompt/token fixtures and hashes with the pinned
   tokenizer. Fixture generation used Transformers 5.20.2; this does not yet
   freeze the GPU runtime version.
2. **Capacity target chosen:** one [80 GB H100-class CUDA GPU](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)
   for the shared
   reference and later serving comparisons. The 8.2B BF16 weights imply about
   15.3 GiB of parameter payload; 32 sequences averaging 2,048 cached tokens
   imply about 9 GiB of logical BF16 KV payload. Both estimates exclude
   attention workspaces, allocator overhead, and other resident tensors. The
   H100 SKU and runtime versions are saved in the reference output; the driver
   version was not captured and should be recorded for direct benchmark runs.
3. **Complete:** `inference_engine/qwen3_reference.py` loads the
   pinned Hugging Face eager/BF16 model, verifies the fixed inputs, performs
   cached greedy decoding, and saves full logits, selected IDs, cache lengths,
   and environment metadata. Its two controlled CPU tests pass. A custom model
   path remains conditional on the paged executor design.
4. **Complete:** the H100 run is preserved in
   [results.json](../benchmarks/qwen3_reference_h100_run1/results.json) and
   [logits.safetensors](../benchmarks/qwen3_reference_h100_run1/logits.safetensors).
   Local checks confirmed finite tensors of shape `(8, 151936)`, `(16, 151936)`,
   and `(16, 151936)`, exact greedy IDs, and expected cache-position sequences.
   The largest per-case PyTorch peak allocation was 18,210,465,792 bytes for
   the long prompt; it is not a KV-only or whole-device measurement.
5. **Complete for code study:** traced Qwen3 normalization, GQA, RoPE,
   positions, and cache boundaries in the pinned Transformers implementation.
   Independent reasoning remains part of the later assessment.
6. **Full-prefix diagnostic complete; candidate validation pending:**
   `inference_engine/qwen3_cache_parity.py` replays each saved reference prefix
   without caching and checks every logit and greedy ID against the original
   bound. On the pinned H100 stack, only the three first-token prefills passed
   across 40 steps; medium step 10 changed greedy ID at a 0.125 top-two
   reference margin. The failed report is preserved in
   [qwen3_full_prefix_parity_h100_run1.json](../benchmarks/qwen3_full_prefix_parity_h100_run1.json).
   The short-case step-2 diagnostic reproduced cached logits exactly and
   localized the first consequential difference to layer 0's attention output
   projection: its input matched, while 13 output elements differed by at most
   0.000244140625. The [component report](../benchmarks/qwen3_short_step2_post_attention_h100_run1.json)
   supports shape-dependent BF16 arithmetic as the explanation, without
   identifying a particular kernel or proving all cache state is correct.
   Validate the future candidate path against the saved cached reference on
   the same fixed prefixes; report numerical failures and peak memory.
7. **Assessment in progress:** after feedback, correctly distinguished 534/535
   cached positions from the pending output token, and explained why paging
   cannot reduce the logical payload of unrelated, simultaneously live tokens.
   Numerical interpretation was discussed; candidate-executor reasoning and
   validation remain before milestone closeout.

Candidate executor checklist (the boundary into milestone 3's paged runtime):

1. **CPU contract implemented:** `inference_engine/forward_plan.py` describes
   reserved pages, committed/target lengths, packed decode-first ordering,
   per-token append addresses, separate rebased attention tables, and explicit
   logit-row/request ownership. Seven CPU tests cover mixed phases, simulated
   physical addressing, page boundaries, partial-prefill output suppression,
   dtypes, invalid ownership, and offset overflow. No GPU KV is allocated or
   written, and request state is not advanced.
2. **CPU reservation, CUDA append, and synthetic CUDA attention validated:**
   `inference_engine/page_allocator.py` owns a fixed page-ID pool. Whole-batch
   reservation checks capacity before mutation; commit advances cached lengths,
   abort returns only newly reserved pages, and release retires an allocation
   between iterations. One outstanding reservation is allowed. Eight allocator
   tests pass, including forward-plan integration and 300 seeded ownership
   transitions; combined with the plan suite, 15 tests pass. This establishes
   CPU bookkeeping, not GPU lifetime safety or scheduler integration. Current
   stage: build/validate with code study; independent assessment remains.
   `inference_engine/paged_kv.py` now owns contiguous BF16 NHD storage, stages
   append metadata once per forward, and dispatches one FlashInfer append per
   layer. The optional `paged` dependency pins `flashinfer-python==0.7.7`;
   the adapter enforces that version. The append test does not validate the
   full model execution stack.
   Five local storage/API tests pass; the real CUDA append test is skipped on
   this Mac (20 passed, 1 skipped across the three focused suites). The CUDA
   test needs no model weights: it checks exact BF16 copies, history, page
   boundaries, mixed phases, layer isolation, and reuse against a CPU oracle.
   On 2026-12-11, the RunPod run of
   `python -m unittest tests.test_paged_kv.PagedKVCudaTests -v` reported
   `Ran 1 test in 31.264s` and `OK` (no skip). The preceding environment check
   reported PyTorch 2.8.0+cu129, CUDA build 12.9, and NVIDIA H100 80GB HBM3;
   the rental was identified as SXM. This evidence is from the supplied terminal
   output; no separate run artifact or driver version was captured here. The
   wall time covers the test harness and is not append latency or throughput.
   `inference_engine/paged_attention.py` now uses separate persistent prefill
   and decode wrappers, pinned to `fa2` (tensor-core decode), BF16 NHD, and
   no in-kernel RoPE. Each wrapper has a zero-initialized 128 MiB workspace;
   the combined 256 MiB excludes library-internal allocations. Plans and device
   metadata are prepared once per nonempty phase and reused across layers.
   Prefill explicitly enables causality, including a nonzero committed prefix;
   output rows preserve packed query order. One active forward is permitted.
   Five new CPU tests pass. Two CUDA tests compare against explicit CPU FP64
   attention on identical BF16 inputs and perturb future/unused KV to check
   isolation. Precommitted synthetic attention bounds are
   `abs(actual - reference) <= 0.01 + 0.01 * abs(reference)`; masked perturbations
   must leave unaffected outputs exactly unchanged. These are not replacements
   for the existing full-model logit criteria. Local combined validation:
   25 passed, 3 CUDA tests skipped; the earlier append GPU pass stands separately.
   On 2026-12-11, the RunPod run of
   `python -m unittest tests.test_paged_attention.PagedAttentionCudaTests -v`
   reported `Ran 2 tests in 15.864s` and `OK` (no skip). This supplied terminal
   result validates the synthetic mixed-phase and single-phase cases, numerical
   bounds, and visibility perturbations. It does not establish full-model
   correctness or attention performance; elapsed time includes the test harness.
   Packed decoder-layer and model-forward assembly are implemented below;
   full-model GPU validation remains.
   The caller must keep the allocator
   reservation and plan consistent; storage checks geometry, not ownership.
   Abort does not erase KV bytes; the caller must ensure GPU work has finished
   and overwrite uncommitted positions before exposure.
3. **Packed layer and model-forward wiring implemented; GPU model parity pending:**
   `inference_engine/packed_qwen3.py` borrows the loaded HF submodules without
   copying weights or calling `Qwen3DecoderLayer.forward`. Packed token rows
   pass through input normalization, Q/K/V projection, per-head Q/K normalization,
   externally prepared RoPE, paged KV append, paged attention, output projection,
   and the two residual connections around attention/MLP. The caller prepares
   cosine/sine tables once per forward using request-local absolute positions;
   the layer neither plans attention nor commits allocator state.
   Four CPU tests in `tests/test_packed_qwen3.py` cover independent HF request
   comparison across unequal prefills followed by mixed decode/continued
   prefill, Q/K/V and final outputs, invalid inputs/configuration, and exception
   propagation after append. These use tiny random BF16 HF modules and a dense
   attention test double, not FlashInfer. Synthetic wiring comparisons use
   `atol=0.01, rtol=0.01`; the full-model logit criteria are unchanged.
   On 2026-12-13, local Transformers 5.20.2 validation passed 29 tests with
   3 CUDA skips across the five focused suites. This does not validate the
   combined layer on the pinned Transformers 5.27.0/H100 reference stack.
   `PackedQwen3Model` now assembles embeddings, once-per-forward RoPE and
   append metadata, once-per-phase attention planning, all decoder layers,
   final normalization, and selected-row vocabulary projection. Its output
   includes BF16 logits, request IDs, and a CPU snapshot of logit row indices.
   Partial-prefill-only batches execute all layers but skip vocabulary projection.
   Token IDs enter as a validated CPU int64 vector already in packed plan order.
   This first model executor owns a synchronous completion boundary: it drains
   submitted CUDA work before returning or retiring attention metadata, including
   after computation failures. A completion/cleanup failure disables reuse and
   exposes `requires_worker_restart`; pages must not be recycled in that case.
   The caller still owns reservation and commit/abort. No generation loop,
   scheduler integration, or automatic rollback is implemented.
   Seven additional CPU tests compare a tiny two-layer model with independent
   cached HF requests, verify output ownership and suppressed partial-prefill
   logits, check once-per-forward preparation, and inject planning/computation/
   completion failures. On 2026-12-13, the five focused suites passed 36 tests
   with 3 CUDA skips using local Transformers 5.20.2. Synthetic logit bounds
   remain `atol=0.01, rtol=0.01`, with exact greedy IDs on the tiny fixtures;
   these tests do not establish Qwen3-8B/FlashInfer parity or performance.
   Review follow-ups agreed on 2026-12-15, before further candidate validation:
   preserve the existing implementation/tests and workflow docs in Git, then
   fix partial-plan publication in `PagedAttention.begin_forward` as a bounded
   change with a failure/retry test. Remove redundant host/device planning
   round-trips before performance benchmarking and revalidate on CUDA after
   that change. Explicit append-metadata contiguity checks remain optional
   hardening, not a reproduced current-path bug. The focused suites again
   passed 36 tests with 3 CUDA skips on 2026-12-15; this is local evidence.
   The Git checkpoint is preserved in `11b7f31`. On 2026-12-17,
   `begin_forward` was changed to prepare both phase results locally before
   publishing adapter state. A CPU regression test first reproduced retained
   decode metadata after prefill planning failed, then verified inactive state,
   blocked execution, and a successful retry with different owners/pages/rows.
   The five focused suites passed 37 tests with 3 CUDA skips. Wrapper test
   doubles establish adapter lifecycle behavior, not FlashInfer-internal
   rollback or GPU recovery. GPU completion remains the executor's obligation;
   allocator commit/abort remains the caller's obligation.
   Also on 2026-12-17, attention planning was changed to retain read-only CPU
   query/page offsets and last-page lengths, copying only physical page indices
   in the adapter. FlashInfer 0.7.7 stages the required execution buffers;
   `non_blocking=False`, once-per-phase planning, and completion ownership are
   unchanged. A local device-placement regression test failed before the change
   and passed after it, using PyTorch's storage-free meta device and wrapper
   doubles. The five focused suites passed 38 tests with 3 CUDA skips.
   This verifies argument placement and existing CPU contracts, not actual
   CUDA transfers, FlashInfer parity, or a measured latency improvement.
   The existing CUDA attention tests must be rerun on the pinned stack.
   **Candidate checker implemented locally on 2026-12-17:**
   `inference_engine/qwen3_candidate.py` validates the saved artifact, requires
   the recorded software/GPU environment plus FlashInfer 0.7.7, and captures
   the installed driver using `nvidia-smi` before loading weights. The original
   reference driver remains unknown. It drives real page reservations/plans and
   `PackedQwen3Model`, replaying one case at a time with teacher-forced reference
   tokens. It reports every logit-bound/greedy comparison, cache lengths, page
   counts, and allocated/reserved CUDA peaks including the fixed pool/workspaces.
   Numerical mismatches continue replay but fail acceptance; execution failures
   stop and are saved in JSON. Unsafe completion failures prevent page reuse.
   Existing output files cannot be overwritten; failed acceptance exits nonzero.
   Nine CPU tests cover replay, mismatch isolation, page-boundary cleanup versus
   failed-worker retention, invalid outputs/artifacts, driver capture, and report
   failure behavior. Seven focused suites passed 51 tests with 3 CUDA skips.
   The actual saved artifact passed CPU preflight (8/16/16 rows, vocabulary
   151936). **First GPU result preserved:**
   `benchmarks/qwen3_candidate_h100_run1.json` records 40/40 exact greedy matches,
   0/40 passes under the original raw-logit gate, and no reported execution
   errors. This is correctness evidence on independent requests, not performance
   or mixed-batch validation. The 2026-12-20 checker revision implements the
   distribution metrics and HF comparison modes described above. The three
   `*_metrics_run1.json` GPU reports are now preserved in commit `60bbcbf`.
   Cached HF reproduces the reference logits exactly; full-prefix HF has 39/40
   greedy matches (one near-tie warning), and the candidate has 40/40. The
   provisional gates fail 34/40 and 35/40 steps respectively. Calibration and
   M2 acceptance remain unresolved; local metric/replay/report tests pass.
4. Connect heterogeneous execution to scheduler lifecycle, cancellation,
   admission, and recompute preemption under milestone 3. Validate isolation
   and page reuse under churn before mixed-arrival GPU measurement. Prefix
   sharing remains a later extension; the initial contract rejects page aliases.

The append table covers all requests; phase-local attention tables refer to the
same physical pages. Target lengths include the append, but become committed
only after successful execution. The initial executor uses one in-flight
iteration and one CUDA stream. Its intended per-layer pool is BF16 NHD
`[num_pages, 2, 16, 8, 128]`. Kernel metadata is int32; position IDs and
`logit_row_indices` are int64. CPU plan construction does not prove GPU
correctness or measure planning overhead. Partial-prefill metadata does not
implement a chunked-prefill scheduling policy.

## Fixed engineering and measurement standards

These five standards apply to the relevant milestones. They are requirements,
not a menu from which to choose one.

1. **Reproducible correctness contract.** Before implementing an optimized
   model path, pin the reference model/tokenizer revision, backend, precision,
   seeds, prompt-length cases, and generation length `N`. Specify exact
   structural invariants, margin-aware greedy criteria, and distribution/logit
   metrics with provisional bounds before new comparisons. Calibrate against
   independent HF controls, not solely against a failing candidate. Record raw
   absolute/relative errors and top-two margin alongside the acceptance gates.
   Any policy revision must be explicit and versioned; preserve historical
   reports under their original criteria. Run cache/no-cache comparison as a
   numerical-sensitivity diagnostic, preserving disagreements and warnings.
   Differences between independent BF16 backends must be reported, not silently
   waived. Quantized
   outputs are assessed separately and are not expected to match BF16 tokens.
2. **Single-GPU memory correctness under churn.** Paged KV block tables must
   actually feed the attention execution path. The core path owns and reuses
   blocks without aliasing live requests; test cancellation, block reuse,
   failure recovery, and request isolation. Under pressure, use recomputation
   as the required preemption policy: release KV, preserve logical token state,
   rebuild cache on resumption, verify resumed output, and account for repeated
   work. Estimate host-swap transfer costs but implement swapping only if a
   measured workload justifies it. Bound queues and GPU memory; define
   backpressure. Preemption and admission must not silently advance a request
   or strand its allocation. If prefix sharing is added, reference counts must
   pin live blocks and LRU may evict only blocks no active request needs;
   explicitly test tenant-isolation rules.
3. **Latency-qualified serving measurement.** Save a pinned request trace with
   mixed prompt/output lengths and controlled arrivals. Define arrival,
   admission, first-token, later-token, and completion timestamps. Freeze
   numerical TTFT and ITL service-level objectives (SLOs) before comparing
   configurations. Report both SLO attainment—the fraction of offered requests
   that complete within both limits—and goodput—output tokens from those
   compliant requests divided by wall-clock benchmark time. State how timeout,
   rejection, and client cancellation enter each denominator. Define whether
   the ITL condition applies to every gap or to a per-request statistic; keep
   that definition fixed. Also report raw throughput, p50/p99 TTFT, ITL and
   request latency, queue time, fairness by request-length group, GPU memory,
   KV occupancy, and preemption counts. Sweep offered load through saturation.
4. **Quantization paired with quality.** Compare a pinned BF16/FP16 baseline
   with at least one named quantized path on the same model, hardware, and
   workload. State whether it changes weights, activations, KV cache, or a
   combination; INT8, FP8, and INT4 implementations are not interchangeable.
   Measure memory, prefill/decode latency, throughput, and SLO goodput. Include
   perplexity on a fixed corpus and one deterministic downstream evaluation
   with pinned prompts, answer extraction, and evaluation code. Record the
   quality delta and any extra calibration or conversion cost separately.
5. **Profile before the extra optimization.** Use an unprofiled run for
   performance numbers. Use Nsight Systems or a flame graph to locate time in
   the request path; use Nsight Compute counters, where available, before
   asserting kernel-level memory or compute stalls. Choose one additional
   optimization from the observed critical path. For speculative decoding,
   measure acceptance length and net wall-clock gain including draft work. For
   a Triton kernel, measure correct output over relevant shapes and the
   end-to-end effect, not only isolated kernel time. Negative results count as
   evidence when the mechanism and measurement limits are explained.

## Ordered core milestones, hour budgets, and exit gates

Hours are planning budgets for focused design, implementation, code study,
validation, GPU experiments, and write-up. They are not measured delivery times
or permission to skip an evidence gate. The core total is **215–360 hours**;
at 15 focused hours/week, that is roughly 15–24 weeks before calendar delays.
The multi-turn benchmark trace accepted on 2026-12-11 adds 10–20 hours to
milestone 4. Prefix caching and a mandatory custom kernel are not added.
The paged executor has the largest uncertainty; revisit its budget after the
modern-model reference runs.

| Order | Milestone | Budget | Build and exit evidence | Hiring-relevant signal |
| --- | --- | ---: | --- | --- |
| 1 — complete | GPT-2 prototype closeout | 5–10 h | Scheduler, request-state code, tests, RTX 4090 results, and limitations are preserved; closeout merged in PR #1. No GPT-2 heterogeneous shared decode is claimed. | A justified prototype boundary and honest interpretation of measurements. |
| 2 — active | Modern Qwen3-8B BF16 reference | 30–50 h | Model and tokenizer revision are pinned above. Pin the GPU and specify positions, masks, KV geometry, stopping, and numerical tolerance before comparing optimized outputs with an independent Hugging Face reference. Use vLLM for output/serving comparison, not as an assumed full-logit oracle. Add a custom loader only if the execution design needs one. | Correct model execution across relevant shapes and precision limits. |
| 3 — planned | Continuous batching and paged KV | 80–130 h | Connect the scheduler to heterogeneous prefill/decode. Own block allocation, page tables and cache writes that feed an established paged-attention kernel such as FlashInfer; add cancellation, byte-aware admission, and recompute-only preemption. Pass output-parity, churn, failure, and isolation tests; measure capacity and preemption cost. | Runtime ownership, memory correctness, and data movement under concurrent load without claiming kernel authorship. |
| 4 — planned | Reproducible serving evaluation | 35–60 h | Freeze both a mixed-length arrival trace and an agentic multi-turn trace, numeric SLOs, hardware, versions, and sampling. Compare against vLLM or SGLang on matched workload and cache policies. Save per-request observations; report queue time, TTFT, ITL, request latency, p99, goodput, throughput, KV occupancy, and failure behavior across offered load. | Separation of local speed, system throughput, and latency-qualified service, including dependent conversation turns. |
| 5 — planned | Quantization experiment | 25–40 h | Select one supported format after checking model, GPU, and backend compatibility. Compare with BF16 on the same workload, including memory, latency, throughput, goodput, perplexity, and a deterministic downstream result. | A controlled precision–capacity–quality tradeoff. |
| 6 — planned | Profile-driven optimization | 25–45 h | Profile milestone 4, state a bottleneck hypothesis, choose one justified algorithmic or kernel change, and measure end-to-end benefit and regressions against the unchanged baseline. | Performance reasoning grounded in a measured critical path. |
| 7 — planned | Reproducibility, write-up, and upstream attempt | 15–25 h | Publish design and measured tradeoff reports with runnable benchmark commands, raw observations, diagrams, and limits. Prepare one focused, reviewable vLLM or SGLang contribution attempt; external merge is not guaranteed. | Reviewable evidence and transferable engineering judgment. |

The GPT-2 work is a prototype closeout, not a completed modern-model serving
milestone. Each later core milestone has design, build, understanding,
benchmark, Socratic assessment, and publication gates. An exit-evidence row
does not replace those gates or authorize all implementation steps at once.
We will explain and agree on one bounded step before its code changes.

Milestone 4's added multi-turn workload is a reproducible benchmark trace,
not a live agent or tool-execution framework. Include session/turn IDs, long
repeated system prompts, growing recorded tool histories, short JSON-oriented
responses, bursty session starts, and fixed or seeded simulated tool delays.
Replay frozen tokenized histories for comparable inputs across engines; make
each later turn eligible only after its predecessor completes and its tool
delay elapses. Record actual submission times and achieved request rate because
completion-dependent arrivals vary with engine speed. Define failed-turn and
dependent-turn handling before the run. Prompting for JSON does not add a
grammar-constrained decoding implementation.

Keep this workload separate from the existing independent-arrival load sweep.
Report per-turn queue time, TTFT, ITL, and SLO goodput, plus conversation
completion time with simulated tool delays identified separately. Record the
cache policy: repeated prefixes are a workload property, not evidence of KV
reuse. Our initial runtime may recompute them. Match cache policies for the
controlled comparison; any reference-engine prefix-cache-enabled result is a
separately labeled configuration. Actual prefix-hit telemetry is applicable
only where reuse exists. Implementing prefix sharing remains deferred.

## Possible extensions, subject to evidence and available time

These are outside the 215–360-hour core budget. Their hours are incremental
estimates, not preauthorized work. Choose an extension only after its trigger is
observed; record the scope decision here before implementation.

| Extension | Added budget | Decision trigger and evidence required |
| --- | ---: | --- |
| Reference-counted prefix sharing and LRU | 25–50 h | After the basic paged path passes churn tests, a repeated-prefix workload shows a worthwhile capacity or TTFT benefit. Define cache identity and tenant-isolation rules; prove live blocks are never evicted and cancellation releases exactly the right references. |
| Host KV swapping | 30–60 h | A transfer-cost model and measured recompute behavior suggest swapping can win for a specified context length, interconnect, and load. Include device-to-host and host-to-device bytes, pinned-host capacity, scheduling delays, and resumed-output parity. |
| Custom attention kernel | 50–100+ h | Profiling identifies attention as a critical path that an existing kernel cannot address. Validate numerical behavior over relevant shapes and compare both kernel time and end-to-end serving goodput. |

Speculative decoding, chunked prefill, or CUDA Graphs can be candidates for
milestone 6 only when its profile and workload motivate them; their presence
here does not select the optimization in advance. Multi-node parallelism is
still outside scope.

## Decisions to freeze at their milestone boundaries

| Decision | Deadline and selection rule |
| --- | --- |
| Modern model and GPU | Qwen3-8B and its revision are pinned above. Before milestone 2 code, choose a GPU with enough headroom for weights, KV, and workspaces. Use the same GPU for direct baseline comparisons; other GPUs are separate scaling studies. |
| Numerical contract | Pin prompt suite, `N`, reference backend, metrics, and provisional thresholds. Use independent HF controls for calibration; do not tune solely to pass a failing candidate. Version explicit policy revisions and preserve historical reports. |
| Block size and preemption | Before each milestone 3 substep: predict logical KV bytes, block slack, recompute cost, and failure modes. Analyze host-swap bandwidth/copy costs without treating a swap implementation as required. Compare predicted and actual costs. |
| Serving trace and SLOs | Before milestone 4 runs: freeze independent arrivals plus multi-turn histories, dependencies, session starts, tool delays, cache policies, and failure handling; pin length distributions, numeric TTFT/ITL thresholds, denominator rules, and request count sufficient to characterize tails. Publish inputs and actual arrivals with results. |
| Quantization method and quality suite | Before milestone 5 runs: choose a format supported by the selected GPU/backend and pin the calibration and evaluation setup. At least one quantized path is required; additional formats need a specific question. |
| Extra optimization | Only after milestone 4 profiling identifies a plausible critical path. Record the predicted mechanism and expected workload before implementing. |

## Documentation and change control

The roadmap records **what and in what order**. A milestone design document
records the architecture, interfaces, invariants, alternatives, expected
resource costs, and tests **before its code**. A tradeoff report records
predictions, measured results, failures, limitations, and the decision **after
its benchmark**. Neither document may present planned behavior as implemented
or estimates as measurements.

When scope or order changes, edit this roadmap in the same step and explain
the exact change and reason during review. Update the active milestone checklist
when its substeps change. At the end of each working step, report completed
evidence, the next bounded step, and the remaining checklist items.

**Publication checkpoint (2026-12-18):** the review fixes, candidate checker,
tests, and documentation are included together after checking remote changes.
**Current step (2026-12-20):** the three GPU metric reports were fetched and
fast-forwarded before offline analysis. Software, GPU, driver, criteria, and
reference metadata match; all 40 case/step pairs align. The derived
`benchmarks/qwen3_metrics_paired_run1.csv` preserves HF-full-prefix and candidate
metrics side by side, with all exported numeric values checked against the JSON.
Four JS-gate failures overlap; candidate-only JS failures are medium/1 and
long/1, long/2, long/15. HF-only JS failures are medium/12, medium/15 and
long/5, long/7, long/14. Candidate medium/14 has the largest JS (0.00231606),
3.96 times HF at the same step (0.000585136). Medium/8 is the shared worst
top-20 and centered-p99 step, with larger candidate errors. All three initial
HF prefills match the reference logits exactly, while candidate prefills differ.
**Interpretation correction:** initial HF prefill in the cached and full-prefix
paths performs the same computation, so its observed zero difference is a
repeatability control, not a cross-kernel BF16 noise estimate. Candidate-only
prefill failures do not by themselves justify an extra eager-attention adapter.
Retain those measurements, but separate them when interpreting the HF control.
Across the 37 decode comparisons, JS failures are HF=9/candidate=6; top-20
failures are 34/32, with no candidate-only top-20 failure; centered-p99 failures
are 2/2. Mean top-20 errors are 0.33796/0.35122 and mean centered-p99 errors are
0.16961/0.16819. Candidate mean JS is larger (0.00012644 versus 0.00009724),
with a heavier observed worst case, despite its lower median JS and fewer gate
failures. These are broadly comparable error scales, not demonstrated numerical
equivalence or a calibrated acceptance guarantee. No threshold was changed and
no new model run or layer diagnostic was performed during this offline analysis.
**Agreed next control, implemented locally:** the user selected cached HF fused
attention across the entire medium case in place of a custom eager adapter or
prefill-only diagnosis. `qwen3_candidate --mode medium-fused` provides all three
pairwise comparisons in one report, loads weights once, and preserves the saved
prefixes even if fused predictions differ. Local tests cover the 16-step replay,
534-to-549 cache growth, page allocation at step 12, pairwise reference ownership,
SDPA-only configuration, FlashAttention-only flags/restoration, and report
failure handling. Those tests use CPU doubles, not actual CUDA attention.
**Next bounded step:** publish the checker and run it on the pinned H100 stack;
inspect candidate-versus-HF-fused metrics alongside both eager comparisons.
No GPU run or numerical acceptance is claimed yet. Preserve existing reports
and larger observed tail errors rather than relabeling historical gates.
M2 acceptance and independent assessment remain open; serving performance is
still unmeasured. GPU provisioning is a separate explicit action.
The multi-turn trace is future milestone 4 work and does not change this order.
