# Inference engine project roadmap

Status: agreed project direction; future milestones are not permission to build
them together. This file is the source of truth for **milestone order, scope,
evidence gates, and open decisions**. The
[continuous-batching plan](continuous_batching_plan.md) records what the GPT-2
prototype established and what moves to the modern-model runtime. Each core
feature follows the
[Socratic engineering cycle](../.agents/skills/socratic-engineering/SKILL.md):
design, build, understand, validate, independent assessment, then publish.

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
and tokenizer artifacts; runtime library versions and the reference backend
will be frozen with the correctness contract before a GPU experiment. Do not
substitute `main` or a newer revision in a comparison run.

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
precision/error tolerance, and reference backend remain open until the
milestone 2 correctness contract is agreed.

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

GPT-2 prototype closeout status:

| Stage | Status and evidence still needed |
| --- | --- |
| Design | Scope decision made: stop before GPT-2 heterogeneous shared decode; design it for the modern paged executor. |
| Build | Scheduler, per-request state, runner, and equal-length prefill batching exist; decode remains per-request. |
| Understand | Complete for prototype scope: lifecycle, cache-copying boundary, and limits are explained in the continuous-batching closeout; independent A/B/C reasoning was demonstrated. |
| Benchmark and validate | Focused CPU correctness suite passed on 2026-12-06 (10 tests). Earlier fixed-batch CUDA measurements are separate prototype evidence; no grouped-prefill GPU speedup or mixed-arrival serving result is claimed. |
| Socratic assessment | Passed 2026-12-06: independently predicted iteration membership, slot reuse, per-request cache ownership, and cached-position/pending-token state for staggered A/B/C requests. The final selected token's cache boundary was clarified in feedback. |
| Publish | Closeout record is ready; a focused PR remains before this milestone's publication gate is complete. |

## Fixed engineering and measurement standards

These five standards apply to the relevant milestones. They are requirements,
not a menu from which to choose one.

1. **Reproducible correctness contract.** Before implementing an optimized
   model path, pin the reference model/tokenizer revision, backend, precision,
   seeds, prompt-length cases, and generation length `N`. Specify exact
   structural invariants, greedy-token agreement criteria, and the formula and
   value of the BF16/FP16 logit tolerance `epsilon` before inspecting optimized
   results. Compare logits with absolute and relative error and record the
   top-two logit margin; near ties can change argmax under small rounding
   differences. Cache/no-cache paths using the same execution backend should
   match greedy IDs exactly over the fixed test suite. Differences between
   independent BF16 backends must be reported, not silently waived. Quantized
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
or permission to skip an evidence gate. The core total is **205–340 hours**;
at 15 focused hours/week, that is roughly 14–23 weeks before calendar delays.
The paged executor has the largest uncertainty; revisit its budget after the
modern-model reference runs.

| Order | Milestone | Budget | Build and exit evidence | Hiring-relevant signal |
| --- | --- | ---: | --- | --- |
| 1 — closing | GPT-2 prototype closeout | 5–10 h | Preserve the scheduler, request-state code, tests, and RTX 4090 results. Explain the implemented lifecycle and its limits; resolve the existing worktree deliberately. Do not build GPT-2 heterogeneous shared decode or call its fixed-batch numbers a 7B baseline. | A justified prototype boundary and honest interpretation of measurements. |
| 2 — next | Modern Qwen3-8B BF16 reference | 30–50 h | Model and tokenizer revision are pinned above. Pin the GPU and specify positions, masks, KV geometry, stopping, and numerical tolerance before comparing optimized outputs with an independent Hugging Face reference. Use vLLM for output/serving comparison, not as an assumed full-logit oracle. Add a custom loader only if the execution design needs one. | Correct model execution across relevant shapes and precision limits. |
| 3 — planned | Continuous batching and paged KV | 80–130 h | Connect the scheduler to heterogeneous prefill/decode. Own block allocation, page tables and cache writes that feed an established paged-attention kernel such as FlashInfer; add cancellation, byte-aware admission, and recompute-only preemption. Pass output-parity, churn, failure, and isolation tests; measure capacity and preemption cost. | Runtime ownership, memory correctness, and data movement under concurrent load without claiming kernel authorship. |
| 4 — planned | Reproducible serving evaluation | 25–40 h | Freeze a mixed-length arrival trace, numeric SLOs, hardware, versions, and sampling. Compare against vLLM or SGLang on identical conditions. Save per-request observations; report queue time, TTFT, ITL, request latency, p99, goodput, throughput, KV occupancy, and failure behavior across offered load. | Separation of local speed, system throughput, and latency-qualified service. |
| 5 — planned | Quantization experiment | 25–40 h | Select one supported format after checking model, GPU, and backend compatibility. Compare with BF16 on the same workload, including memory, latency, throughput, goodput, perplexity, and a deterministic downstream result. | A controlled precision–capacity–quality tradeoff. |
| 6 — planned | Profile-driven optimization | 25–45 h | Profile milestone 4, state a bottleneck hypothesis, choose one justified algorithmic or kernel change, and measure end-to-end benefit and regressions against the unchanged baseline. | Performance reasoning grounded in a measured critical path. |
| 7 — planned | Reproducibility, write-up, and upstream attempt | 15–25 h | Publish design and measured tradeoff reports with runnable benchmark commands, raw observations, diagrams, and limits. Prepare one focused, reviewable vLLM or SGLang contribution attempt; external merge is not guaranteed. | Reviewable evidence and transferable engineering judgment. |

The GPT-2 work is a prototype closeout, not a completed modern-model serving
milestone. Each later core milestone has design, build, understanding,
benchmark, Socratic assessment, and publication gates. An exit-evidence row
does not replace those gates or authorize all implementation steps at once.
We will explain and agree on one bounded step before its code changes.

## Possible extensions, subject to evidence and available time

These are outside the 205–340-hour core budget. Their hours are incremental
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
| Numerical contract | Before optimized model code: select prompt suite, `N`, reference backend, error formula, and `epsilon` from a stated numerical rationale. Do not tune the tolerance after seeing a failing implementation. |
| Block size and preemption | Before each milestone 3 substep: predict logical KV bytes, block slack, recompute cost, and failure modes. Analyze host-swap bandwidth/copy costs without treating a swap implementation as required. Compare predicted and actual costs. |
| Serving trace and SLOs | Before milestone 4 runs: freeze arrival schedule, length distributions, numeric TTFT/ITL thresholds, denominator rules, and request count sufficient to characterize tails. Publish those inputs with results. |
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

**Next bounded step:** publish the GPT-2 prototype code, tests, closeout plan,
and project roadmap in a focused PR. Then choose the GPU and agree on the
Qwen3-8B numerical reference contract before writing model-path code.
