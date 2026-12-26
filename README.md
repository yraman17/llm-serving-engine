# minivllm

A from-scratch LLM serving engine (paged KV cache, continuous batching, prefix caching, C++ block
manager) with rigorous benchmarks. Work in progress, built milestone by milestone.

**Status:** Milestone 3. Our own Qwen2.5 forward pass, KV cache and sampler (verified against
Hugging Face); an OpenAI-compatible server with streaming; an open-loop load generator that
replays public request traces; and two engines measured against each other: one request at a
time (the baseline) and static batching. Results and methodology:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

```bash
make install
make test              # includes HF parity tests (downloads ~1 GB of weights once)
make generate PROMPT="Explain paged attention."
make serve             # OpenAI-style API on :8000 (set scheduler.batching in the config)
make bench-m2          # baseline benchmark sweep (~25 min), then: make charts-m2
make bench-m3          # static batching sweep (~45 min), then: make charts-m3
```

```bash
curl -N localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "stream": true}'
```
