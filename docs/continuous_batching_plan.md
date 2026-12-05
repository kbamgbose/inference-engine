# Continuous batching and iteration-level scheduling

Workflow: [Socratic engineering cycle](../.agents/skills/socratic-engineering/SKILL.md).
This milestone predates the cycle. The scheduler and per-request state are
partial build evidence, while the existing checklist records the current design.
The plan-to-execution design has now been reviewed and implemented with serial
single-request forwards. The dedicated implementation study, mixed-arrival GPU
validation, independent assessment, and publication remain open.

This is the current checklist for this milestone. Each item is a boundary for a
separate explanation and code step, not permission to implement subsequent items.
Tests belong with each implementation step; the final benchmark is not the first
time correctness is checked.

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
   slot reuse, and per-request output correctness. This connection still issues
   one model forward per request.
4. [ ] **Batch compatible model work across active requests.** Replace serial
   forwards with shared GPU forwards where possible. Handle separate cache
   ownership, varying prompt and cache lengths, positions, masks, and row-to-ID
   mapping without changing each request's output. This may require smaller
   steps for prefill and decode. Explicitly account for padding or grouping
   costs and phase scheduling; fixed batch code does not solve this automatically.
5. [ ] **Support cancellation and teardown.** Define cancellation at an
   iteration boundary, stop future forwards for that request, release its cache
   reference and active slot, and test pending and active cancellation.
6. [ ] **Add memory-aware admission and failure recovery.** Bound estimated
   prompt and growing KV bytes as well as request counts, define backpressure,
   reserve GPU headroom, and recover consistently from a failed forward or
   out-of-memory event. Test that a failed iteration cannot silently advance a
   request's phase or strand its slot.
7. [ ] **Measure mixed arrivals on CUDA.** Specify an arrival trace and compare
   against fixed batching using request latency and time to first token (p50
   and p99), inter-token gaps, aggregate generated tokens/second, peak CUDA
   memory, and per-request fairness. Save reproducible inputs and results;
   interpret measured behavior separately from expected scaling.

The first three items are local code and CPU-test results. No mixed-arrival GPU
performance result exists yet. `max_active` and `max_pending` currently limit
request counts only; they are not GPU-memory safeguards. A new or reordered item
must be recorded here and called out when reporting progress.
