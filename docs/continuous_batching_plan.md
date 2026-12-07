# Continuous batching and iteration-level scheduling

Project-level sequence and evidence gates: [project roadmap](project_roadmap.md).

Workflow: [Socratic engineering cycle](../.agents/skills/socratic-engineering/SKILL.md).
This GPT-2 prototype predates the cycle. The scheduler and per-request state
are partial build evidence. The plan-to-execution design has been implemented:
equal-length prefills share a forward, while decode remains serial. The agreed
scope now stops before heterogeneous shared decode on GPT-2. The implementation
study and independent lifecycle assessment are complete for this prototype.
Mixed-arrival CUDA validation moves to the modern runtime.

This checklist distinguishes completed prototype evidence from unfinished
work transferred to the modern runtime. An unchecked transferred item is not
claimed complete on GPT-2. Tests belong with each implementation step; the
modern serving benchmark is not the first time correctness is checked.

1. [x] **Plan work at iteration boundaries.** `IterationScheduler` admits FIFO
   requests up to request-count limits, snapshots prefill and decode membership,
   and retires completed request IDs. It does not call the model.
2. [x] **Keep per-request model state.** `RequestExecution` owns one prompt, KV
   cache, selected-but-not-yet-forwarded token, and stopping state. Interleaved
   single-request steps match independent cached generation in CPU tests. It
   does not batch model forwards or connect to the scheduler.
3. [x] **Connect plans to request execution.** A runner executes each
   planned request once, reports actual completions to the scheduler, and admits
   new arrivals only at the next boundary. CPU tests cover staggered arrival,
   slot reuse, and per-request output correctness. The initial connection used
   one forward per request; step 4 now batches some prefills.
4. [ ] **Transferred: batch compatible model work across active requests.** Replace serial
   forwards with shared GPU forwards where possible. Handle separate cache
   ownership, varying prompt and cache lengths, positions, masks, and row-to-ID
   mapping without changing each request's output. This may require smaller
   steps for prefill and decode. Explicitly account for padding or grouping
   costs and phase scheduling; fixed batch code does not solve this automatically.
   **GPT-2 partial evidence:** equal-length prefill requests now share one
   forward and then receive independent cache copies. Decode remains serial;
   unequal-length prefills are grouped separately. Heterogeneous shared decode
   belongs in roadmap milestone 3 with paged KV.
5. [ ] **Transferred: support cancellation and teardown.** Define cancellation at an
   iteration boundary, stop future forwards for that request, release its cache
   reference and active slot, and test pending and active cancellation.
6. [ ] **Transferred: add memory-aware admission and failure recovery.** Bound estimated
   prompt and growing KV bytes as well as request counts, define backpressure,
   reserve GPU headroom, and recover consistently from a failed forward or
   out-of-memory event. Test that a failed iteration cannot silently advance a
   request's phase or strand its slot.
7. [ ] **Transferred: measure mixed arrivals on CUDA.** Specify an arrival trace and compare
   against fixed batching using request latency and time to first token (p50
   and p99), inter-token gaps, aggregate generated tokens/second, peak CUDA
   memory, and per-request fairness. Save reproducible inputs and results;
   interpret measured behavior separately from expected scaling. This belongs
   in roadmap milestone 4 on the modern paged executor.

8. [x] **Close out the GPT-2 prototype.** The lifecycle, cache-copying
   boundary, correctness evidence, and limits are recorded below. The
   independent lifecycle/ownership scenario passed on 2026-12-06: A/B prefill
   together; A completes and frees a slot before C's next-iteration admission;
   per-request cache lengths and pending tokens were predicted correctly
   through iteration 3. Publish these changes in a focused PR before starting
   the Qwen3 execution path; publication is still open.

## Implemented lifecycle and ownership boundary

`IterationRunner.submit` creates one `RequestExecution` state and queues its
request metadata. At the next iteration boundary, `IterationScheduler` admits
pending requests in FIFO order up to `max_active`, then freezes a prefill/decode
plan. New arrivals cannot join that plan partway through its execution.

The runner groups prefill requests by prompt length and device. Equal-length
token rows concatenate into one unpadded `[B, P]` input; one model forward
selects `[B, 1]` greedy IDs and produces per-layer key/value tensors with a
batch row for each request. `split_dynamic_cache_rows` clones each row's key and
value tensors into a separate `DynamicCache`. The row order maps model outputs
back to request IDs. Unequal lengths use separate groups, and a lone request
uses its ordinary single-request prefill. There is no padding or shared decode.

Each `RequestExecution` checks that its cache contains exactly the already
forwarded prefix, then records the selected ID as a pending token. Selection
does not add that ID's keys and values to the cache. On the next iteration,
decode forwards that pending `[1, 1]` token using only its request's cache,
extends the cache by one position, and selects another ID. The runner executes
these decode calls serially. On EOS, output-budget exhaustion, or context
limit, the request releases its cache and pending token; the scheduler retires
its active slot at the end of the iteration. The final selected output token
need never be forwarded. These rules preserve per-request prefix identity when
arrivals and completions interleave.

Copying each row establishes independent storage for this plain, non-offloaded
GPT-2 `DynamicCache`. The split rejects other cache-layer types. The copy reads
and writes the entire prefill KV payload and briefly coexists with the batched
cache, so its transfer and peak-memory costs grow with prompt length and batch
size. This is a correctness bridge for the prototype, not a paged-KV design.
The modern runtime must place KV into request-owned blocks and pass block-table
indirection to its attention kernel rather than rely on whole-prefix row clones.

## Evidence and limits at closeout

The focused CPU suite passed on 2026-12-06: `python -m unittest
tests.test_iteration_runner tests.test_request_execution
tests.test_generate_batch -q` (10 tests). It checks grouped prefill forward
count, distinct cache storage, greedy IDs against independent cached runs,
staggered admission and slot reuse, queue rejection, EOS, and context-limit
stopping. The independent A/B/C exercise checked iteration membership and
cache/pending-token accounting without running the code.

The existing [fixed-batch CUDA benchmark](../benchmarks/latency_vs_batch.md)
measured simultaneous equal-length GPT-2 rows in a different generation path.
The [single-request cache comparison](../benchmarks/cuda_comparison.md) and
[Nsight profile](../benchmarks/cuda_profile.md) also predate this grouped-prefill
runner. They establish prototype baselines and profiler practice; none measures
this runner's mixed-arrival throughput, TTFT, ITL, or p99 service latency.
No GPU speedup is claimed for the grouped prefill change.

`max_active` and `max_pending` bound request counts, not KV bytes. There is no
byte-aware admission, cancellation, preemption, or failed-forward recovery. A
model exception leaves the scheduler's iteration in flight; retrying on the
same runner is not safe without a recovery design. These are explicit handoff
requirements for the Qwen3 paged executor and serving evaluation, not hidden
behavior of this GPT-2 prototype.

The first three items are local code and CPU-test results. Roadmap milestones
3 and 4 own transferred items 4–7. A new or reordered item must be recorded
here and called out when reporting progress.
