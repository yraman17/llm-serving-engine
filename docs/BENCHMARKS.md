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

## Milestone 3: static batching

When idle, the engine takes up to `max_batch_size` waiting requests (FIFO), prefills them in one
right-padded forward pass, then decodes them together until every one has finished
(`scheduler.batching: static`). Membership is fixed: nobody joins a running batch, and a finished
row stays in the batch (computed, then discarded) until the slowest member finishes. Same model,
hardware, workload window and seed as Milestone 2; 100 requests per row; all runs on AC power.

**Batch size sweep** (all 100 requests queued at t=0):

| max_batch_size | achieved req/s | output tok/s | TTFT p50 (ms) | TPOT p50 (ms) | decode step (ms) | live rows per decode step | tokens computed then discarded | peak KV reserved / used (MiB) | load avg |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.480 | 102.9 | 97,652 | 9.33 | 8.97 | 1.00 | 0% | 46 / 45 | 4.5–5.9 |
| 2 | 0.508 | 108.9 | 94,961 | 12.79 | 12.39 | 1.48 | 31% | 91 / 58 | 3.4–4.8 |
| 4 | 0.619 | 132.6 | 68,335 | 14.05 | 14.15 | 2.15 | 47% | 182 / 91 | 4.7–3.6 |
| 8 | 0.847 | 181.6 | 52,341 | 16.81 | 15.20 | 3.52 | 59% | 364 / 136 | 3.6–3.6 |
| 16 | 0.988 | 211.8 | 51,973 | 23.50 | 21.38 | 6.85 | 64% | 728 / 267 | 3.9–3.9 |
| 32 | 0.855 | 183.3 | 49,416 | 45.10 | 32.54 | 9.61 | 70% | 1,456 / 448 | 3.8–4.0 |

"Decode step" is the engine-measured mean of forward pass plus sampling. "Tokens computed then
discarded" is prompt padding plus finished rows, as a share of all token positions the model
computed (prefill and decode).

![batch size sweep](../results/charts/m3_batch_size.png)

**Load sweep** at `max_batch_size = 8`, compared with the Milestone 2 sequential engine:

| arrivals | offered req/s | achieved req/s | output tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | E2E p99 (ms) | max in flight | live rows per decode step |
|---|---|---|---|---|---|---|---|---|---|---|
| trace | 0.15 | 0.151 | 32.3 | 249 | 4,479 | 9.43 | 13.84 | 8,589 | 4 | 1.07 |
| trace | 0.30 | 0.299 | 64.1 | 492 | 6,331 | 9.39 | 13.06 | 8,987 | 7 | 1.22 |
| trace | 0.45 | 0.443 | 94.9 | 1,112 | 7,193 | 11.79 | 15.75 | 10,567 | 9 | 1.44 |
| trace | 0.60 | 0.584 | 125.2 | 1,869 | 8,370 | 12.68 | 15.45 | 11,860 | 11 | 1.74 |
| trace | 0.90 | 0.815 | 174.8 | 5,754 | 12,897 | 14.22 | 16.81 | 17,321 | 17 | 2.82 |
| trace | 1.20 | 0.746 | 159.9 | 23,323 | 47,604 | 18.87 | 22.71 | 52,099 | 41 | 3.58 |
| gamma, CV = 4 | 0.30 | 0.322 | 69.0 | 5,207 | 23,621 | 14.79 | 16.56 | 27,751 | 26 | 2.16 |

![sequential vs static](../results/charts/m3_load_sweep.png)

**Reading the results**

* **Batching raises capacity.** With all requests queued, throughput rises from 0.480 req/s at
  batch size 1 to 0.988 req/s at 16. Under the trace, the static engine keeps up with 0.6 req/s
  (0.584 achieved), where the sequential engine saturated at 0.500. Its median TTFT at 0.6 req/s
  is 1,869 ms against 18,360 ms for sequential, because the queue drains several requests at a
  time.
* **Each token gets slower.** Every step does work for every row, so TPOT p50 grows from 8.5–8.8 ms
  (sequential) to 12.7 ms at 0.6 req/s and 18.9 ms at 1.2 req/s. Batching trades
  per-request speed for total throughput.
* **Most of the batch is wasted.** At batch size 8, a decode step averaged 3.52 live rows out
  of 8, and 59% of all computed token positions were padding or finished rows. At 32, 70% were,
  and throughput fell below batch size 16. The longer a batch runs, the more of its rows have
  already finished. Prompt padding is the larger share (padding every prompt to the longest).
* **Memory is reserved for the longest row.** Every row gets a slab as long as the batch's
  longest prompt + max_tokens. At batch size 8, peak reserved KV was 364 MiB while peak used was
  136 MiB.
* **Low load gains little.** At 0.15 req/s, batches average 1.07 live rows: there's rarely
  more than one request waiting when a batch starts, so static ≈ sequential. Bursty arrivals
  fill batches better (2.16 live rows) but still give a 5.2 s median TTFT.
* **Batching is not free on this GPU.** Going from 1 to 2 rows raised the decode step from 8.97
  to 12.39 ms (38%), far more than the "weights are read once" argument predicts; from 2 to 8
  rows it rose only to 15.20 ms. The jump at 2 is not yet explained; a likely candidate is
  PyTorch MPS using a different matrix-multiply kernel for one row than for several. Profiling
  is milestone 7.
* **Batch size 1 is the sequential schedule** (a test checks identical steps and tokens), but
  measured 0.480 req/s against 0.525 for sequential in Milestone 2. An interleaved in-process
  A/B on one 1,000-token prompt, 6 runs each, gave a mean decode forward time of 8.40–9.09 ms
  for sequential vs 8.57–9.15 ms for static batch size 1: overlapping ranges, means about 0.2 ms
  apart. Most of the gap is attributed to the busier machine during that run (load average
  4.5–5.9).

**Correctness under batching.** On CPU fp32, a static batch of six real prompts decodes exactly
the Hugging Face greedy output for every prompt (`test_static_batch_greedy_matches_hf_cpu_fp32`).
On MPS bf16, batched and unbatched greedy output diverged for 2 of 6 prompts, at tokens 11 and
59. At both points the top two logits were exactly tied in bf16 (" second" vs " third",
" techniques" vs " mechanisms"). A different batch shape changes the reduction order in the
kernels, so the tie breaks differently. Benchmarks force output lengths with `ignore_eos`, so the
measured work is unaffected.

**Caveats**

* At 1.2 req/s the static engine achieved 0.746 req/s, below its 0.815 at 0.9 req/s and 0.847 in
  the burst run, with similar batch occupancy (3.58 vs 3.52 live rows). We have not isolated why;
  with 100 requests per point, the start-up and drain of a run are a sizeable share of it.
* Two runs of the first sweep (batch size 1 and gamma arrivals) happened partly on battery and
  were throttled (decode step 19.6 ms vs about 9 ms). They were discarded and rerun on AC. The
  benchmark now refuses to start on battery unless `--allow-battery` is passed, and records the
  power source at the start and end of each run.
* Load average during these runs ranged from 2.6 to 5.9.

**Reproduce:** `make bench-m3 && make charts-m3` (about 45 minutes).
