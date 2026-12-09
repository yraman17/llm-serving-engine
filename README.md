# minivllm

A from-scratch LLM serving engine (paged KV cache, continuous batching, prefix caching, C++ block
manager) with rigorous benchmarks. Work in progress, built milestone by milestone.

**Status:** Milestone 1. Our own Qwen2.5 forward pass, KV cache and sampler, verified against
Hugging Face.

```bash
make install
make test              # includes HF parity tests (downloads ~1 GB of weights once)
make generate PROMPT="Explain paged attention."
```
