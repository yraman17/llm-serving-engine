# Benchmarks

Every number here was produced by the scripts in `benchmarks/` and is stored with its raw data
in `results/`. Nothing is estimated, extrapolated or rounded beyond what the tables show.

## Methodology

**Load generator** (`benchmarks/loadgen.py`) is open loop: each request is sent at its scheduled
arrival time, regardless of whether earlier requests have finished. There's no client-side
concurrency limit. A closed-loop client would slow its sending rate as the server slows down
and hide queueing delay (coordinated omission).

**Requests.** Public traces record arrival times and token counts, not text. Prompts are
therefore random token ids of exactly the traced length, and outputs are forced to the traced
length with `ignore_eos`. Every engine does identical work, and every run checks
`num_output_len_mismatch == 0`.

**Traces** (`benchmarks/traces.py`, downloaded on first use, not redistributed):

| name | source | used for |
|---|---|---|
| `azure-conv` | Azure LLM inference trace 2023, conversation ([Splitwise, ISCA'24](https://github.com/Azure/AzurePublicDataset)) | main workload |
| `azure-code` | Azure LLM inference trace 2023, code | long prompts, short outputs, bursty |
| `burstgpt` | [BurstGPT](https://github.com/HPMLL/BurstGPT) v1.1, first 2 months, no failures | bursty, short |
| `mooncake` | [Mooncake](https://github.com/kvcache-ai/Mooncake) FAST'25 conversation trace | prefix sharing (512-token block hashes) |

A run takes a contiguous window of N requests, starting at a seeded random offset, so the
trace's burst structure is preserved. Requests longer than `max_model_len` (4096) are skipped
and the number skipped is recorded. With `--arrival trace` the window's timestamps are scaled
uniformly to the requested mean rate.

**Metrics** (`benchmarks/metrics.py`), from client timestamps:

| metric | definition |
|---|---|
| TTFT | send → first streamed chunk with text |
| TPOT | per request: (E2E − TTFT) / (output tokens − 1) |
| E2E | send → final chunk |
| throughput | completed requests (or output tokens) / (last completion − first send) |
| max concurrency | max requests in flight, from the client's view |

The server also reports its own timings. Per request, these are `server_timing.queue/ttft/e2e`.
Per engine step, `/metrics` splits each step into `schedule` (CPU work before the forward
pass), `forward` (model plus sampling, ending at the GPU sync) and `post` (bookkeeping
afterwards). During a run, the load generator polls `/metrics?steps=false` (counters only)
every 0.25 s for the queue and KV time series.

**Environment.** Each run records chip, OS, library versions, git SHA and dirty flag, power
source, and the 1-minute load average at start and end (`results/raw/<experiment>/<run>/meta.json`).
There are 3 warmup requests before each run, which aren't recorded.

## Milestone 2: sequential baseline

One request at a time, FIFO (`scheduler.batching: sequential`). Qwen2.5-0.5B-Instruct, bf16,
MPS, Apple M5 Pro. Workload `trace:azure-conv`, 100 requests per row (prompt mean 1,023
tokens, output mean 214 tokens, 5 over-length requests skipped; the same window and seed for
every row).

| arrivals | offered req/s | achieved req/s | output tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | E2E p99 (ms) | max in flight |
|---|---|---|---|---|---|---|---|---|---|
| trace | 0.15 | 0.151 | 32.3 | 326 | 5,011 | 8.58 | 10.22 | 7,642 | 4 |
| trace | 0.30 | 0.299 | 64.1 | 1,000 | 13,786 | 8.61 | 11.33 | 15,557 | 8 |
| trace | 0.45 | 0.443 | 94.9 | 4,731 | 19,414 | 8.71 | 9.70 | 22,106 | 11 |
| trace | 0.60 | 0.500 | 107.1 | 18,360 | 36,242 | 8.78 | 9.69 | 38,755 | 21 |
| burst (all at t=0) | n/a | 0.525 | 112.5 | 95,297 | 185,115 | 8.52 | 9.27 | 186,663 | 100 |
| gamma, CV = 4 | 0.30 | 0.311 | 66.6 | 13,170 | 45,023 | 8.61 | 11.36 | 45,530 | 26 |

Per decode step (engine-measured mean, all rows): schedule 0.386–0.424 ms, forward
8.18–8.42 ms, post 0.014–0.017 ms.

![load sweep](../results/charts/m2_load_sweep.png)
![queue and KV at 0.6 req/s](../results/charts/m2_queue_r0.6.png)

**Reading the results**

* **Capacity is about 0.5 req/s** for this request mix (0.525 req/s when all 100 requests are
  queued at once). Up to 0.3 req/s, achieved rate equals offered rate. At 0.6 req/s the queue
  grows for as long as requests keep arriving (peak 19 waiting in the time series) and TTFT is mostly queueing.
* **TTFT, not TPOT, is what degrades.** TPOT stays at 8.5–8.8 ms (p50) at every load, because a
  running request never shares the GPU. All the extra latency is time waiting for the requests
  ahead to finish: **head-of-line blocking**. Even at 0.15 req/s (30% of capacity), p99 TTFT
  is 5.0 s, because an occasional long request blocks everything behind it.
* **Burstiness matters as much as average load.** At the same mean rate (0.3 req/s), gamma
  arrivals with CV = 4 produce 13× the median TTFT of the trace's own near-Poisson arrivals
  (13,170 vs 1,000 ms).
* **The GPU is badly underused.** Each decode step reads every weight to produce one token for
  one sequence. Throughput tops out at 112.5 output tok/s. Batching (milestones 3–4) shares
  that weight read across many sequences.
* **Serving overhead is small** at these rates. The client-measured TTFT median is 1.7–3.9 ms
  above the engine-measured one for paced arrivals. It's 86.5 ms in the burst run, where 100
  requests are parsed at once while the engine thread holds the GIL. Scheduling is 0.39–0.42 ms
  of each ~8.6–8.8 ms decode step (about 4.5–5%). Milestone 5 targets that bookkeeping.

**Caveats**

* The GPU wakes from idle slowly. After about 2 s of no work, the next GPU operation took an
  extra 20–30 ms in a standalone test, so at low load some prefill steps pay it. That shows
  up in prefill `schedule` time, so prefill `schedule` is not a clean bookkeeping measurement;
  decode steps are.
* These runs set `max_tokens` exactly to each request's output length, so the contiguous cache
  reserves little it doesn't use. Clients that ask for a larger `max_tokens` than they consume
  make contiguous reservation far more wasteful. That case is measured with the paged cache.
* An earlier run of this sweep happened while Spotlight indexing used about one CPU core.
  Capacity measured about 12% lower and decode times varied up to 3× between identical runs.
  Those results were discarded. The load average recorded with each run above ranged from
  2.2 to 5.9 (an interactive session was active on the machine).

**Reproduce:** `make bench-m2 && make charts-m2` (about 25 minutes).
