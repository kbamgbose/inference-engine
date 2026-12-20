# How the inference engine fits together

The engine repeatedly decides which requests may advance, reserves memory for
their next work, runs a model forward, and publishes the resulting progress.
The [roadmap](project_roadmap.md) owns milestone status and acceptance criteria;
this map explains the component contracts and their interaction.

## Architecture and current boundary

The GPT-2 prototype has an iteration scheduler and runner: it batches
equal-length prefills and decodes requests individually with separate caches.
The modern Qwen3 path has a packed model executor and shared paged KV storage.
Its scheduler/request-lifecycle integration is still planned. These are distinct
execution paths; the GPT-2 runner does not currently drive the Qwen3 executor.

```mermaid
flowchart TD
    I[Prompt and generation settings] --> T[Tokenizer and request state]
    T -. Qwen3 integration planned .-> S[Scheduler: choose next work]
    S -.-> R[Iteration coordinator: reserve and pack]
    R --> A[Page allocator: CPU ownership]
    A --> P[Forward plan: rows, positions, pages, outputs]
    P --> M[Packed model executor]
    W[Loaded HF weights and submodules] --> M
    M --> L[Each decoder layer: projections, attention, MLP]
    L --> K[Append this layer's K and V]
    K --> V[(Persistent GPU KV pool)]
    K --> H[Separate decode and prefill attention calls]
    V --> H
    H --> L
    L --> O[Final norm and selected-row logits]
    O --> C[GPU completion checked by model executor]
    C -.-> U[Coordinator: validate, commit, select and publish tokens]
    U -.-> T
    U -. completed or cancelled .-> F[Release pages after GPU completion]
    F --> A
```

The layer loop runs 36 times for Qwen3-8B. Attention returns to the same layer's
output projection/residual/MLP before advancing to the next layer. Solid edges
describe existing component interfaces, not proof of full GPU model parity.
Dashed edges mark the unintegrated Qwen3 serving lifecycle. The coordinator is
a responsibility we must connect, not an existing Qwen3 service class.

## One sentence per component

| Component | Responsibility |
| --- | --- |
| Tokenizer and request state | Turn a rendered prompt into token IDs and track prompt progress, generated IDs, pending input, stopping rules, and lifecycle status. |
| Scheduler | Choose which requests and how many of their tokens may run in the next iteration within admission and work budgets. |
| Iteration coordinator, planned Qwen3 integration | Connect scheduling, reservation, input packing, model execution, commit/abort, token selection, cancellation, and release without publishing partial progress. |
| [Page allocator](../inference_engine/page_allocator.py) | Reserve exclusive page IDs atomically for the whole batch and track committed lengths, free pages, and one outstanding reservation. |
| [Forward planner](../inference_engine/forward_plan.py) | Describe decode-first packed row order, logical positions, physical KV destinations, phase-local tables, and output ownership. |
| Loaded HF model | Supply the pinned learned weights and reusable embedding, normalization, projection, RoPE, and MLP modules. |
| [Packed model executor](../inference_engine/packed_qwen3.py) | Prepare one forward, execute all layers, return selected logits with request ownership, and establish GPU completion before retiring attention metadata. |
| Packed decoder-layer adapter | Apply Qwen3's layer computation while routing normalized/rotated K and unrotated V into our pool and Q into our attention adapter. |
| [KV pool and append adapter](../inference_engine/paged_kv.py) | Own persistent per-layer BF16 storage and write new K/V to the plan's page-and-slot addresses. |
| [Paged attention adapter](../inference_engine/paged_attention.py) | Plan each nonempty phase once and call FlashInfer per layer with the correct request boundaries, causal visibility, and packed output order. |
| Token selection and stopping, planned Qwen3 integration | Convert each eligible logit row into a next token, update output state, and decide whether the request should continue. |
| [Reference and validation](../inference_engine/qwen3_reference.py) | Supply pinned inputs and expected outputs so numerical correctness is tested independently of serving performance. |
| Benchmark harness, future modern serving work | Drive controlled arrivals and measure queueing, latency, throughput, memory, and SLO attainment without changing the execution contract. |

The allocator owns IDs and counts, not GPU allocations. The pool owns bytes,
not scheduling decisions. The plan describes a proposed forward, not a completed
one. The executor returns logits, not generated text or committed request state.

## State that persists and state rebuilt each iteration

| State | Lifetime and location |
| --- | --- |
| Model weights | Shared GPU tensors loaded once; ordinary inference does not update them. |
| Request token history and progress | CPU-side logical state across iterations; modern lifecycle integration remains to be connected. |
| Allocator ownership and committed lengths | CPU bookkeeping across iterations. |
| KV pool | Preallocated GPU tensor across iterations; written values persist until their pages are safely reused. |
| Attention workspaces | Two persistent GPU scratch buffers, 128 MiB each in this adapter, separate from KV payload. |
| Forward plan, staged metadata, RoPE tables | Describe one iteration and are reused across its layers. |
| Hidden states and Q/K/V intermediates | Temporary GPU tensors for current work; K/V survive through their copies into the pool, while Q is not cached. |

Three distinct counts matter: committed positions are valid prior history;
target positions describe the proposed append; reserved slots describe physical
capacity, including unused page tails. They need not be equal.

## One mixed iteration, beginning to end

This worked trace uses the addresses from [make_plan()](../tests/test_paged_kv.py).
It connects existing components with the intended coordinator behavior; it is
not a claim that the complete serving loop has been integrated or GPU-validated.

**1. Select work.** A has 16 committed positions (0 through 15) in page 2 and
one pending token A16. B arrives with a complete three-token prompt B0/B1/B2
and no cache. A is decoding; B is prefilling. A16 is already known but has not
yet been forwarded; this iteration will use it to predict A17.

**2. Reserve.** A needs target length 17 and B needs target length 3. With
16-token pages, A needs two pages total and B needs one. Assume free-page
ownership permits A to receive page 0 and B page 1, as in the test. Reservation
is all-or-nothing and leaves committed lengths at 16 and 0. These example
page IDs are not a promise about the allocator's choice in every run.

**3. Build the forward plan and pack IDs.** Decode rows come first. The caller
must pack token IDs in exactly the same order; the executor cannot infer that
semantic mapping from integer IDs alone.

| Packed row | Input | Logical/RoPE position | Physical page, slot | Eligible for logits |
| ---: | --- | ---: | --- | --- |
| 0 | A16 | 16 | 0, 0 | A |
| 1 | B0 | 0 | 1, 0 | — |
| 2 | B1 | 1 | 1, 1 | — |
| 3 | B2 | 2 | 1, 2 | B |

The append offsets are `[0,1,4]`: A owns rows `[0,1)`, B owns `[1,4)`.
The combined page IDs are `[2,0,1]` with page offsets `[0,2,3]` and last-page
lengths `[1,3]`. A's logical page order is 2 then 0, regardless of numerical
page-ID order. Positions are `[16,0,1,2]`, output rows `[0,3]`, output owners
`(A,B)`. Metadata for kernel addresses is int32; positions for RoPE and output
selection use int64. Each attention phase gets its own rebased offsets.

**4. Prepare the model forward.** Copy token IDs, positions, output-row indices,
and append metadata to the GPU. For attention planning, retain read-only CPU
`qo_indptr`, page `indptr`, and `last_page_len`; copy physical page indices to
the GPU. FlashInfer reads the host tables to plan work and stages its own
device execution buffers. Retain the plan and staged metadata through GPU
completion; do not mutate the borrowed CPU tables during the forward.
Plan both attention phases, embed the four tokens into `[4,4096]`, and compute
cosine/sine tables `[4,128]` from logical positions. Do this once per forward,
not 36 times. The default RoPE parameters come from the loaded model.

**5. Execute each layer.** Input RMS normalization and projections produce
Q `[4,32,128]`, K `[4,8,128]`, and V `[4,8,128]`. Normalize Q/K per head, apply
RoPE to Q/K, then append K/V into this layer's pool. Four query heads share
each KV head; production storage does not expand eight KV heads to 32.

The decode attention call handles row 0 and reads A's 17 positions. The
prefill call handles rows 1–3: B0 sees only B0; B1 sees B0/B1; B2 sees all
three. Writing all three K/V pairs first is safe because causality still masks
future positions. Neither request can read the other's pages.

The attention results retain the four-row order, then pass through the output
projection and residual addition, post-attention normalization, MLP, and another
residual addition. Repeat through all 36 layers; each layer has distinct K/V.
Projections and MLP share the packed token batch; attention phases are separate
calls on one stream. This is not prefill/decode on separate GPUs or concurrent
streams, and A's result is not emitted midway through B's work.

**6. Produce eligible logits.** Final normalization returns `[4,4096]`.
Select rows 0 and 3, then project to `[2,151936]` BF16 logits. Partial prefill
may instead set `emit_logits=False`, still writing KV but producing no output
row. The planner supports this; a chunked-prefill scheduling policy is future
work. The prototype scheduler currently assumes surviving prefills are complete.

**7. Complete and publish.** The model executor synchronizes before returning
and before retiring attention metadata. The intended coordinator validates
the outcome, commits A=17/B=3, selects each greedy next token, and publishes
request progress. New selections A17 and B3 are pending, not cached. If a stop
condition ends a request, no extra forward is needed just to cache its last
selected token. Release its pages only after GPU access is complete.

**8. On failure.** A failure after some layer appends leaves tentative bytes.
After successful GPU draining, abort returns newly reserved pages and leaves
old committed history unchanged; retry overwrites the uncommitted suffix at
every layer. If completion itself fails, `requires_worker_restart` forbids
executor/page reuse. Memory reclamation after cancellation obeys the same
completion boundary; the Qwen3 cancellation policy is not integrated yet.

## Memory accounting for that iteration

For the fixed BF16 geometry, including both K and V at every layer:

`bytes/token = 2 × 36 × 8 × 128 × 2 bytes = 147,456 bytes = 144 KiB`.

One 16-token page ID reserves `16 × 144 KiB = 2.25 MiB` across the pool's
36 layer slices. The full storage shape is `[36, num_pages, 2, 16, 8, 128]`.
Physical pages need not be contiguous in a request's logical sequence.

After success, A and B have 20 valid positions: 2.8125 MiB of logical payload.
Their three assigned pages hold 48 slots: 6.75 MiB assigned capacity, including
28 unused slots (3.9375 MiB). If the whole pool has four pages, its allocation
is 9 MiB, including the free page. Reservation changes ownership inside that
already allocated tensor; it does not allocate another CUDA tensor per request.
Weights, temporary activations, attention scratch, and CUDA overhead are extra.

Paging controls placement and page-tail waste; it does not compress independent
live tokens. Prefix sharing is a separate extension, and aliases are currently
rejected. This distinction is central to the [PagedAttention paper](https://arxiv.org/abs/2309.06180).

## Correctness invariants and their failure modes

| Invariant | What a violation causes |
| --- | --- |
| Token rows, positions, append addresses, phase slices, and output owners describe the same iteration. | Plausible logits can be returned to the wrong request or written into the wrong cache. |
| Logical position is independent of packed row and physical page ID. | RoPE changes after repacking even when request content is unchanged. |
| Every live page has one owner in this initial design. | Requests overwrite or read one another's KV, causing corruption and potential tenant-data exposure. |
| Each layer appends normalized/rotated K and unrotated V before attention reads them. | Attention consumes stale, missing, or mathematically incompatible history. |
| Attention reads only the request's valid prefix, obeying causality and last-page lengths. | Future tokens, uninitialized memory, or previous occupants' stale bytes influence output. |
| All layers succeed and GPU completion is established before progress is committed or pages reused. | Different layers represent different sequence lengths, or in-flight work touches reassigned memory. |
| Selected tokens enter KV only when subsequently forwarded. | Off-by-one lengths, repeated inputs, or skipped tokens. |
| Incomplete prefills do not emit next-token logits or become decode-ready. | Generation starts from an incomplete prompt. |
| The reference comparison holds model, token prefix, precision, and execution environment fixed. | Input or environment drift is mistaken for an implementation difference. |

Some invariants are enforced by individual components; others require the
future coordinator. For example, the planner rejects aliases within its batch,
but only the allocator can establish ownership against inactive requests.
For saved-reference acceptance, the checker computes FP32 metrics per step:
JS divergence < 1e-4 nats, maximum log-softmax difference on the reference's
top 20 tokens <= 0.15, and p99 absolute centered-logit difference <= 0.25.
Each vector is centered by its own vocabulary mean; log-softmax normalization
uses the entire vocabulary at temperature 1. Greedy mismatches fail when the
reference top-two margin is > 0.25; tighter ties produce explicit warnings but
do not waive the numerical gates. These are provisional user-proposed bounds,
pending HF calibration. KL(reference || candidate), centered maximum error,
and the original elementwise-bound violations remain diagnostic-only. Reports
retain the exact policy/version; historical failures are not relabeled.
Synthetic CPU/attention-test bounds remain separate from model acceptance.

[Candidate checker](../inference_engine/qwen3_candidate.py) supplies a minimal
validation caller for the packed model: reserve, build a plan, execute, check
output ownership/logits, commit, and finally release. It replays the three saved
HF cases individually. Decode always consumes the previous reference token,
even after a candidate greedy mismatch, to keep later comparisons on the same
prefix. Failed numerical gates remain failures but allow diagnostic replay;
execution failures stop the run. A completion failure forbids abort/reuse.
This is not the serving coordinator or a mixed-arrival benchmark. Its per-case
PyTorch memory peaks include the fixed resident KV pool and attention workspaces.
The same checker supports `--mode hf-cached` for reference repeatability and
`--mode hf-full-prefix` for shape-dependent HF sensitivity, with no paged pool
or FlashInfer requirement in those modes. Each report records per-step gates,
near-tie warnings, and observed metric maxima; no automatic tolerance adjustment
occurs. CPU metric work and these sequential runs are not serving benchmarks.

`--mode medium-fused` runs all 16 medium steps (534-token prefill plus 15 cached
decode forwards). It loads the shared BF16 weights once, configures HF as SDPA,
and restricts its execution to PyTorch `SDPBackend.FLASH_ATTENTION`. Every HF
layer must be configured for SDPA; unsupported kernels cause an execution
error rather than fallback. HF backend flags are restored before the candidate
runs through its unchanged FlashInfer `fa2` wrappers. These are different fused
implementations, not an identical-kernel comparison.

The HF control retains about 9.3 MiB of FP32 logit rows on CPU, releases its HF
cache on return, and then the candidate replays the same saved eager tokens
with its own paged cache. A changed HF/candidate prediction never changes either
path's later inputs. The candidate scores are compared directly against both
saved eager and freshly captured HF fused rows. Each pair selects top-20 tokens
and computes margins from its own reference vector; the new HF rows need not
have the same argmax as the saved tokens. JSON `comparison_summaries` and
`comparison_passed` name all three pairs separately. The primary `summary`
remains candidate-versus-saved-eager. Overall `passed` requires all three pairs
to pass the provisional gates, so inspect the direct pair independently even
if the command exits 1. Combined HF/candidate memory peaks are not comparable
performance measurements. No new medium-fused GPU result has been collected yet.

## Expected bottlenecks and how to distinguish them

These are hypotheses for Qwen3, not measurements of the new runtime. Earlier
GPT-2 timings and launch-gap observations do not establish Qwen3 bottlenecks.

| Regime | Expected limiting mechanism | Evidence to collect |
| --- | --- | --- |
| Small decode batches | Weight/KV reads, small kernels, Python dispatch, and per-forward planning may outweigh useful arithmetic. | Timeline gaps, CPU dispatch/planning time, kernel time, memory traffic, and a batch-size sweep. |
| Larger decode batches | More token rows amortize weight reads, while independent KV histories add memory traffic and capacity demand. | Throughput and ITL versus batch size at fixed context, plus KV occupancy and hardware counters. |
| Long prefill | More matrix arithmetic and attention over many query/key pairs; growing temporary storage and long GPU work can delay active decoders. | Prefill duration and decode ITL while varying prefill length at fixed decode load. |
| Long-context decode | One new query still attends to the growing historical KV. | Decode latency versus cached length at fixed batch and implementation. |
| Short iterations | Blocking metadata transfers, many separate operations, and the completion wait can expose host overhead. | CPU/GPU timeline and time per preparation/forward/completion stage. |
| Arrival rate near or beyond capacity | Queues grow; larger batches or long prefills can improve aggregate throughput while violating latency targets. | Offered/completed rate, queue time, p99 TTFT/ITL, rejected requests, and SLO goodput. |
| KV capacity pressure | Free pages run out before the queue does, requiring bounded admission or future recompute preemption. | Valid/assigned/free slots, preemption counts, repeated compute, and fairness by request length. |

For a matrix multiplication with T token rows, input width H, and output width F,
work is approximately `2*T*H*F` FLOPs. BF16 weights occupy `2*H*F` bytes,
so the weight-only arithmetic intensity is roughly T FLOPs/byte if each weight
is fetched once. Real traffic includes activations, outputs, and cache effects.
This explains why increasing token rows can improve weight reuse, without
promising a particular speedup or proving saturation.

GPU HBM stores the large persistent tensors. Kernels bring working tiles through
on-chip caches/shared memory and registers; fitting all KV in HBM does not mean
it is cheap to scan. FlashAttention-style tiling reduces intermediate movement
between HBM and on-chip storage, but does not eliminate attention's dependence
on the visible history. See the [FlashAttention paper](https://arxiv.org/abs/2205.14135).
Our request KV stays on the GPU; ordinary decode does not copy the whole cache
over PCIe. CPU-to-GPU token/metadata transfers are a separate cost.

TTFT means arrival-to-first-token latency; ITL is the gap between emitted
tokens. Define SLOs before measurement. The roadmap reports both the fraction
of offered requests satisfying the limits and output tokens from those compliant
requests per benchmark second. Neither a busy GPU nor high raw tokens/second
alone establishes useful multi-tenant serving performance.

## Reconstruct it without the document

After studying the worked trace, close this file and use a blank page:

- [ ] Draw the architecture, marking CPU/GPU state and implemented/planned boundaries.
- [ ] Write one sentence for each component's responsibility and what it does not own.
- [ ] Trace a fresh mixed prefill/decode iteration, including reserved versus committed state.
- [ ] State the correctness invariants and a concrete failure for each.
- [ ] Predict a bottleneck for small-batch decode, long prefill, and memory pressure, then name a measurement that could disprove each prediction.

Fresh case for independent assessment: use 16-token pages, A with 31 committed
tokens and one pending decode token, B with a new 18-token prompt, and C with
48 committed tokens and one pending decode token. All currently owned pages
are exclusive and fully allocated to those prefixes. Only one additional page
is free. Propose a feasible next iteration, identify any scheduling capability
your proposal assumes, calculate new page demand and logit owners, and explain
what can be published if the model fails during layer 20. Do not consult an
answer before attempting it; this case is deliberately unsolved here.
