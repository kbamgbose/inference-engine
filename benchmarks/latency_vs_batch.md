# Fixed-batch CUDA benchmark

For this five-token prompt and ten-token output budget, raising the fixed batch
from one to sixteen rows increased measured active generation throughput from
115 to 1,937 generated tokens/s. Median batch completion time was about 79 ms
at both endpoints. This is one short-workload measurement on an RTX 4090, not a
prediction of serving throughput or latency under concurrent arrivals.

## Workload and measurement boundary

The [raw trials](latency_vs_batch_raw.json) and [CSV summary](latency_vs_batch.csv)
record the initial sweep. `inference_engine.benchmark_batch` loaded pinned
`openai-community/gpt2` in FP32 evaluation mode. The prompt was `The capital of
France is`, tokenized to five IDs and repeated across every row. Each row
generated ten greedy tokens. EOS stopping was disabled so every size did the
same amount of output work per row. The model revision was
`607a30d783dfa663caf39e06633721c8d4cfcd7e`.
The RunPod checkout reported source commit `a4f1809` before this measurement.

The run used Python 3.12.3, PyTorch 2.8.0+cu129, Transformers 5.24.1, and an
NVIDIA GeForce RTX 4090. Each batch size had three untimed warm-ups followed by
twenty sequential measured trials. Sizes ran in ascending order: 1, 2, 4, 8,
16. Inputs were prepared before each timer. The timed interval covers the
cached generation loop through a CUDA synchronization; it excludes model
loading, tokenization, final text decoding, queueing, and time between trials.
This is batch completion latency, not time to first token.

## Initial sweep

| Batch size | Batch p50 (ms) | Batch p99 (ms) | Generated tokens/s | Peak allocated (MiB) | Peak reserved (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.93 | 112.46 | 115.38 | 486.23 | 532 |
| 2 | 107.92 | 109.95 | 184.93 | 487.24 | 532 |
| 4 | 79.83 | 87.71 | 490.94 | 489.51 | 536 |
| 8 | 83.06 | 124.53 | 878.62 | 494.81 | 540 |
| 16 | 79.40 | 110.92 | 1,937.01 | 506.07 | 564 |

Each trial emitted `batch size × 10` tokens. Throughput is the sum of generated
tokens across a size's trials divided by the sum of their timed seconds. It is
not computed from p50 latency: for example, size one's early slow trials lower
its aggregate throughput even though its median is near 79 ms. The endpoint
throughput ratio is 16.79, slightly above the batch-size ratio of sixteen
because the measured mean trial times also differ. This number does not imply
superlinear hardware scaling.

The useful observation is that the GPU completed sixteen synchronized rows in
roughly the time it completed one for this tiny workload. At each decode step,
the batched model call applies shared weights to more rows. That can amortize
weight access and dispatch overhead and use more of the GPU. These measurements
do not isolate which mechanism dominates; a kernel-level attribution would
require additional profiling. The batch does not model a serving scheduler:
all rows arrive together, have equal prompt lengths and output budgets, and
remain allocated until the common end. There is no queueing, admission control,
cancellation, or multi-tenant isolation in this measurement.

Peak CUDA allocated memory rose by 19.84 MiB from size one to sixteen, while
the caching allocator's peak reserved memory rose by 32 MiB. Allocated peaks
include resident model weights, KV tensors, and temporary tensors; reserved
peaks also include reusable allocator blocks. Neither is a whole-device memory
measurement. The [GPT-2 cache model](../docs/kv_cache_memory_model.md) predicts
73,728 bytes per processed token per row. After selecting ten output tokens
from a five-token prompt, fourteen positions have been forwarded and cached;
the final selected token has not. The logical KV payload is therefore
`14 × 73,728 × batch size` bytes: 0.984375 MiB at size one and 15.75 MiB at
size sixteen. The 14.77 MiB payload increase is part of, but does not fully
explain, the measured allocated-memory increase. Longer contexts would make
cache capacity much more consequential.

## Check of the size-two anomaly

The initial size-two trials clustered near 108 ms, slower than size four's
roughly 80 ms. A subsequent check ran size four first, then size two, in fresh
processes with the same prompt, model revision, three warm-ups, twenty trials,
and ten-token budget. The saved [size-four trials](batch4_repeat_raw.json) and
[summary](batch4_repeat.csv) report 79.58 ms p50 and 502.27 generated tokens/s;
the [size-two trials](batch2_repeat_raw.json) and [summary](batch2_repeat.csv)
report 76.74 ms p50 and 260.56 generated tokens/s. All three raw reports mark
their runs complete and match on the recorded GPU, model revision, prompt hash,
warm-up count, trial count, and token budget. Size four stayed close to its
initial result, while size two did not.

The initial size-two slowdown is therefore not a stable, demonstrated property
of this batch shape. Reversing order and starting fresh processes changes more
than one condition, so the check does not identify the cause. Clock state,
host-side interference, or runtime execution choices remain possibilities, not
established explanations. The same caution applies to the early slow size-one
and size-eight trials in the initial sweep.

Each p99 above is linear interpolation from only twenty batch completions. It
is a descriptive near-maximum of this run, not evidence for a production p99
latency objective. The results also do not compare against simultaneous,
independently scheduled requests or establish the maximum sustainable arrival
rate. Those questions require a workload with arrivals, queueing, and per-request
latency measurement. The earlier [single-request CUDA comparison](cuda_comparison.md)
used a different generation path and Transformers 5.24.0, so its throughput
figures are not a controlled baseline for this batch sweep.
