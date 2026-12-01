# CUDA single-request profiling

This report records the focused Nsight Systems captures for the existing GPT-2
cached-versus-uncached CUDA workload. The captures explain what was observed
inside one request per mode; the unprofiled, twenty-trial performance baseline
remains in [cuda_comparison.md](cuda_comparison.md). Profiler-attached timings
must not replace that baseline.

## Workload and evidence

The model was `openai-community/gpt2` at revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, FP32, on an RTX 4090. The
prompt was `The capital of France is` (five tokens). Each capture used greedy
decoding, one request at a time, three warm-up requests, and one measured request
that generated ten tokens. `scripts/profile_cuda.sh` selected the `trial/1` NVTX
range and recorded CUDA activity without CPU sampling. The cached and uncached
captures were saved as `profile_cached.43Qsid` and `profile_uncached.9navI1`.
Raw reports are retained outside the repository because trace content needs
inspection before sharing; an earlier capture exposed a RunPod credential.

The figures below come from the Nsight Systems `nvtx_sum`, `cuda_api_sum`,
`cuda_gpu_kern_sum`, and `cuda_gpu_mem_time_sum` outputs collected during the
experiment, plus `scripts/kernel_gaps.py` applied to each SQLite export. The raw
reports are not included in this repository for independent re-analysis.

## Observations

| Measure | Cached | Uncached |
| --- | ---: | ---: |
| Captured request range `trial/1` | 91.311 ms | 94.525 ms |
| Forward-phase NVTX ranges | 1 prefill: 10.131 ms; 9 decode: 77.376 ms total | 10 full-prefix: 90.008 ms total |
| Recorded GPU kernels | 2,684 | 2,688 |
| Kernel-free gaps at least 10 µs | 2,395 | 2,195 |
| Sum of qualifying kernel-free gaps | 73.820 ms | 70.108 ms |
| Longest qualifying gap | 237.3 µs | 729.1 µs |
| `cudaLaunchKernel` calls | 2,648 | 2,328 |
| `cuLaunchKernel` calls | 36 | 360 |
| Recorded explicit GPU copy/memset duration | 0.0556 ms | 0.2106 ms |

NVTX ranges can be nested. The `trial/1` duration therefore must not be added
to its child-phase durations, and the phase totals need not exactly partition
the request: selection, checks, cache bookkeeping, and host work occur outside
the forward ranges. `cudaLaunchKernel` and `cuLaunchKernel` are two launch APIs;
the near-equal total launch counts do not mean that both modes perform equal
arithmetic. The uncached trace's largest kernel family was a SIMT SGEMM variant
with 360 instances totaling 8.581 ms, or 39.1% of the summed GPU kernel time in
that report. This is consistent with repeated full-prefix matrix work, though
the summary alone cannot attribute each instance to a specific model operation.

The gap script orders GPU kernel intervals by start time and compares each
start with the latest preceding kernel end, so overlapping kernels do not create
false gaps. It sums only gaps of at least 10 µs between the first and last
recorded kernels. These are **kernel-free** intervals, not a measurement that
the whole GPU was idle: copies and other GPU operations can occupy them. Their
sum is not a direct measure of launch overhead. The CUDA API summary reports
host-side time spent in API calls, not exclusive request time; summing those
durations does not assign causality to the gaps.

The GPU MemOps summary measures explicit device copies and memsets. Its small
duration does not measure memory traffic *inside* model kernels, so it cannot
establish whether attention or matrix kernels were bandwidth-limited. In this
single-request, short-context workload, thousands of small kernels and many
gaps are consistent with an underfed GPU. Python dispatch, kernel launches,
host-device synchronization, and kernel execution may all contribute. The
trace summaries do not isolate their relative shares. The generation loop
reads device scalars for checking and token selection, which can impose
synchronization; the aggregate report does not prove which specific copies or
waits correspond to those reads.

Nsight Compute was attempted on a cached decode kernel to inspect intra-kernel
memory behavior. It reported `ERR_NVGPUCTRPERM`: the Pod's effective capability
mask lacked both `CAP_SYS_ADMIN` and `CAP_PERFMON`, and the host driver reported
`RmProfilingAdminOnly: 1`. No memory-counter or warp-stall measurements were
collected. The profiler-affected two-token request printed during that failed
attempt is not a performance sample. Memory stalls remain **unmeasured**, not
ruled out.

## What transfers to serving systems

Prefill and decode are distinct scheduling phases: the cached trace has one
five-token prefill and nine one-token decode forwards, while the uncached path
forwards a growing prefix on every step. That distinction also matters in
production. Larger models, longer contexts, mixed prompt lengths, and concurrent
requests change the balance of matrix compute, KV-cache traffic, and launch
overhead. Continuous batching can place many requests' decode tokens in one
model call, increasing useful work per launch; it also consumes KV memory and
introduces scheduling and tail-latency tradeoffs. These traces establish no
multi-tenant throughput, saturation point, or service p99. Those require
separate load experiments and admission/scheduling measurements.

The profiling pass is complete for this single-request baseline. A later
counter-enabled environment would be required to test specific memory-stall
hypotheses; repeating the same Nsight Systems capture would not answer them.
