# Universal LLM & Agentic AI Benchmark Framework

v0.1 — executable llama.cpp MVP, not a production-ready implementation of the complete specification. Linux / WSL2 / macOS; NVIDIA CUDA and Apple Metal are intended targets, not yet validated with this package on physical GPUs. CPU testing explicitly opt-in. No automatic host driver changes, cloud provisioning or billing shutdown.

## Start

```bash
./benchmark.sh detect
./benchmark.sh
```

Python 3.10+ and Bash. Existing `llama-bench` and `llama-server` are discovered in PATH, `/opt/llama.cpp/build/bin` or `.runtime/llama.cpp/build/bin`. Use `--bin-dir` to select a specific installation. To build from source on a fresh system, install Git, CMake, Ninja, a C/C++ toolchain and (NVIDIA) a compatible CUDA toolkit first. On WSL use Windows NVIDIA drivers, not a Linux display driver. Ubuntu example for build prerequisites only:

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build git libcurl4-openssl-dev python3-venv
```

For remote model discovery/download (optional):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
./benchmark.sh models --discover --family Qwen --context 16384 --slots 4
./benchmark.sh models --discover --family GLM --context 32768 --slots 1
```

Discovery lists real Hub filenames, revisions, sizes, licence where exposed, and a rough fit estimate; `--context` in `models` is **per slot**, multiplied by `--slots`. The `run` context is **total**. A conservative generic 128 KiB/token cache placeholder may overestimate or underestimate actual memory for MLA, hybrid and GQA architectures. Recommendations are candidates, not guarantees. Only one GPU selected with `--gpu INDEX`; no automatic CPU or multi-GPU offload. Apple capacity uses a conservative fraction of total unified memory, not live free GPU memory. The backend and model compatibility must be verified by startup logs. Download only artifacts whose licence and source you accept. `HF_TOKEN` may be provided through environment if needed; never commit it.

### Existing RTX 4090 — GLM

Stop your own manually started server first to free VRAM (the framework will not kill it). On the original 4090 the observed total allocation at 131072 context was about 22.6k MiB; the generic estimate can reject this known configuration, so use the explicit override only after checking free VRAM:

```bash
./benchmark.sh run --model /opt/models/glm/GLM-4.7-Flash-Q4_K_M.gguf \
  --suite quick --context 131072 --allow-uncertain
./benchmark.sh run --model /opt/models/glm/GLM-4.7-Flash-Q4_K_M.gguf \
  --suite concurrency --context 131072 --slots 1,4,8,16,32 \
  --output-tokens 2048 --repeats 3 --allow-uncertain
./benchmark.sh run --model /opt/models/glm/GLM-4.7-Flash-Q4_K_M.gguf \
  --suite long-context --context 131072 --allow-uncertain
```

On new hardware start with a smaller context and quick suite. `--allow-uncertain` acknowledges a memory risk, not an instruction to silently reduce context. `--profile glm-q4-reference` resolves the current Hub branch to a commit before download; for repeat comparisons reuse that exact commit and hash. To download a different model, choose the exact repo/file/revision from discovery:

```bash
./benchmark.sh run --repo OWNER/REPO --file FILE.gguf --revision COMMIT_SHA \
  --suite quick --context 8192 --install-revision LLAMA_COMMIT_SHA
```

Replace placeholders with actual values. Pinned build revision from historical RTX tests: `17cc84664` (check availability). Qwen reference must use the exact artifact from the Mac; the framework does not guess it. Split GGUF supported for download and local selection (select first shard). Model hashes can take time on large files.

### Rental budget

```bash
./benchmark.sh run --model /path/model.gguf --suite full --context 32768 \
  --max-minutes 45 --hourly-rate 1.50 --currency GBP --budget 2
```

Local deadline applies to child benchmark processes and request timeouts. Metadata retrieval, hashing, cleanup, and operator confirmation may add time. This is an advisory local guard, **not a billing cap**. Terminate the rented instance separately. Report cost is elapsed local run time only; provider billing can differ.

### Output

Each run has hardware.json, manifest.json, commands.log, summary.json, report.md, synthetic JSON/stdout/stderr, API responses, server logs and NVIDIA gpu.csv if available. Results are gitignored. API runs include a short warmup, then repeated non-streaming requests with deterministic sampling; actual completion count is measured rather than assumed. `PASS` indicates inference execution, not correctness or complete 2048-token output. Early EOS can make output lengths unequal. Compare only runs with matching model hashes, settings and workload; runtime/build differences are flagged. Historical tests used temperature 0.7 and different prompts for one slot, so are not identical to this suite.

```bash
./benchmark.sh report --run results/RUN_ID
./benchmark.sh compare --runs results/RUN_A results/RUN_B
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Status and limitations

Implemented: hardware discovery, live GGUF metadata discovery, approximate memory fit, local/remote model selection, pinned llama.cpp build if toolchain present, synthetic PP/TG/PG, concurrent API, raw telemetry, partial Markdown reports, basic comparison and rental elapsed-cost estimate. CUDA toolkit installation is manual; no OS package mutations. No claim of full feature parity with docs/SPEC.md. Not yet implemented: architecture-specific KV sizing, streaming TTFT, exact long-context API tokenization, validated effective slot context/offload parsing, integrated energy/time-series and tokens/J, median/p95 reporting, chart generation, CPU/RAM telemetry, MLX/vLLM, multi-GPU, true agentic tool workflows and quality suites. Do not interpret concurrent inference as autonomous-agent success.

Upstream references: https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench ; https://github.com/ggml-org/llama.cpp/tree/master/tools/server ; https://huggingface.co/docs/huggingface_hub/en/guides/cli
