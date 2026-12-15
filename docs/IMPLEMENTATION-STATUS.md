# Implementation status — v0.1

The original SPEC and JOURNAL are retained unchanged. This is the first executable MVP, not the full design.

Local validation: Python compilation, Bash syntax, CLI help, hardware detection on CPU-only Linux, seven unit tests. Actual llama.cpp compile, Hub discovery/download and GPU inference were not run in this environment. CUDA/Metal, WSL and cloud execution require verification on real hosts. No performance results produced by this package yet.

Important differences from historical tests: deterministic temperature 0 instead of 0.7; repeated tests and warmup; actual completion counts; separate per-slot TG sum and wall throughput. Historical results are not controlled baseline runs of this package.

Next: validate quick on RTX 4090 and Mac, then exact Qwen artifact, architecture-specific memory estimates, streaming TTFT, long-context API validation, integrated energy, quality and bounded mock tools, multi-GPU and other runtimes. Do not publish raw logs or machine identifiers without review.
