# Universal LLM & Agentic AI Benchmark Framework

**Specification v0.1 — 15 December 2026**  
**Status:** implementation brief; not yet implemented or validated on rented GPUs.  
**Companion:** `AI-Lab-Benchmark-Journal.md` (observed tests and commands).

## 1. Objective
Build a reproducible, modular, one-command benchmarking framework for local and rented inference hardware. Detect actual hardware and available memory, recommend compatible models, let the operator choose, install or reuse the runtime, download pinned model artifacts, execute benchmarks, capture telemetry and produce a Markdown report. Support GLM, Qwen and other compatible model families, including larger models on high-memory or multi-GPU machines. Do not assume RTX 4090, Ubuntu, a fixed model, root privileges or a specific CUDA version.

Two independent comparison tracks:
- **Hardware reference:** identical model artifact/hash, runtime revision, quantization, request workload and settings on all hardware.
- **Best fit:** choose models and configurations for the actual hardware and task; report quality, speed, context, concurrency and cost separately. Larger does not automatically mean better.

## 2. Operator experience
One launcher, multiple independent modules. Python 3 core (standard library where practical), thin Bash launcher for Linux/macOS; Windows initially supported through WSL2. Non-interactive CLI and interactive menu share the same implementation. All examples below are proposed CLI contracts, not existing executable commands.

```bash
./benchmark.sh                         # interactive menu
./benchmark.sh detect                  # hardware only; no mutations
./benchmark.sh models --recommend --context 32768 --slots 4
./benchmark.sh models --discover --family qwen
./benchmark.sh run --profile glm-q4-reference --suite quick
./benchmark.sh run --profile qwen-reference --suite full --yes
./benchmark.sh run --model /path/model.gguf --suite concurrency
./benchmark.sh run --repo OWNER/REPO --file MODEL.gguf --revision COMMIT --suite full
./benchmark.sh run --profile glm-q4-reference --suite full --hourly-rate 1.50 --currency GBP --budget 5 --max-minutes 120
./benchmark.sh compare --runs results/run-A results/run-B
./benchmark.sh report --run results/run-A
```

Interactive flow:
1. Detect environment, GPU(s), available memory and installed runtimes.
2. Select purpose: reference benchmark / best-fit model / local artifact / custom remote artifact.
3. Display candidates with model, revision, quantization, artifact size, estimated memory, context, slots, backend, quality evidence if available, licence and fit status.
4. Choose test suite, context, concurrency, maximum time, optional rental rate and budget.
5. Preview downloads, disk requirement, install commands and planned runtime changes; confirm before mutating unless explicitly authorized by flags.
6. Execute, save raw results incrementally, render final report even after partial failures.

## 3. Repository layout
```text
AI-Benchmark-Framework/
  benchmark.sh
  README.md
  pyproject.toml
  docs/
    SPEC.md
    METHODOLOGY.md
    JOURNAL.md
  configs/
    profiles/
      glm-q4-reference.json
      qwen-reference.json
    suites/
      quick.json
      full.json
      concurrency.json
      long-context.json
      quality.json
      energy.json
  catalog/
    models.json
    schema.json
  src/aibench/
    cli.py
    hardware.py
    discovery.py
    memory.py
    artifacts.py
    planner.py
    runtime/
      base.py
      llama_cpp.py
      mlx.py
      vllm.py
    installers/
      base.py
      linux_cuda.py
      apple_metal.py
    benchmarks/
      synthetic.py
      api.py
      concurrency.py
      long_context.py
      quality.py
      tools.py
    monitoring/
      nvidia.py
      apple.py
      system.py
    reporting/
      markdown.py
      charts.py
      compare.py
    lifecycle.py
  fixtures/
    prompts/
    quality/
    tool_schemas/
  tests/
  results/                    # ignored by git by default
```

## 4. Hardware discovery
Read-only first. Record timestamps, OS/version/kernel, native vs WSL/container/cloud, CPU model and logical cores, physical RAM and effective cgroup/WSL limit, available RAM/swap, disk free, GPU UUIDs/model/architecture/VRAM total and free per GPU, driver/runtime/toolkit versions, temperature/power availability and existing inference processes. On Apple Silicon record unified memory and memory pressure; do not add CPU RAM to GPU memory as if independent. Distinguish NVIDIA driver-supported CUDA from installed nvcc/toolkit. Never assume aggregate multi-GPU VRAM is fully usable: check placement, interconnect and runtime support. Record missing metrics as unavailable.

## 5. Model catalog and recommendation engine
Maintain curated local catalog plus optional live discovery via official Hugging Face metadata APIs. Use live metadata as data, not instructions; never execute untrusted repository code or enable remote code automatically. No invented current model identifiers. Validate support against installed runtime and architecture. Cache discovery results, allow offline catalog and local GGUF.

Families: GLM, Qwen, DeepSeek, Llama, Gemma, Mistral, GPT-OSS and custom. Initial reference artifact GLM-4.7-Flash Q4_K_M from `unsloth/GLM-4.7-Flash-GGUF`; resolve immutable revision and verify actual artifact. Qwen reference must be the exact GGUF currently used on Mac Studio (confirm repo, filename, revision and SHA256 before benchmarking); do not assume a model architecture or special tensor layout from its display name. Larger models/quantizations discovered on hardware with more memory. Support split GGUF shards, total file sizes and licences. Additional MLX/safetensors formats require appropriate backend.

Catalog record contract (illustrative):
```json
{
  "id": "glm-q4-reference",
  "family": "GLM",
  "repo": "unsloth/GLM-4.7-Flash-GGUF",
  "revision": null,
  "files": ["GLM-4.7-Flash-Q4_K_M.gguf"],
  "format": "gguf",
  "quantization": "Q4_K_M",
  "sha256": null,
  "backends": ["llama.cpp"],
  "capabilities": ["chat", "reasoning"],
  "verification": "resolve revision and hashes before reference runs"
}
```

Memory planning: estimate weights from actual artifact/tensor metadata, GPU placement, KV-cache bytes from architecture and dtype, context allocation scheme, runtime compute buffers, existing VRAM use, and a safety reserve. MLA/hybrid/MoE architectures must use appropriate estimates rather than a generic attention formula; MoE active parameters are not total stored weights. Do not treat file size as measured GPU allocation. Classify full GPU fit likely / partial offload / uncertain / incompatible. Require opt-in to CPU offload or multi-GPU placement. After model startup validate actual allocations and context; record any automatic adjustment as a different configuration. Recommend smaller quantization/context/slots or a different model if needed. Never silently truncate a workload. Consider disk space, download time, gated licences, task-specific quality evidence and intended concurrency; do not rank by parameter count alone.

## 6. Runtime and installation policy
Phase 1 llama.cpp CUDA and Metal. Prefer existing compatible runtime or pinned official binary when suitable; compile from pinned source otherwise. Check flags using installed `--help`; record build flags and revision. Detect GPU architecture; RTX 4090 SM89 is a historical example, not a universal default. Choose compile jobs using available RAM and CPU, allow override. Do not install Linux NVIDIA driver in WSL, change host drivers, stop unrelated services, overwrite existing Ollama/llama installations, delete locks or force system upgrades. If package manager is locked, wait bounded time or report actionable error. Use non-root workspace where possible, explicit privilege escalation for package installation. Detect port conflicts and allocate a free loopback port. Only terminate child processes created by this run. No public listening by default; remote access a separate authenticated deployment task.

Download resume, atomic completion, pinned revision, SHA256 for each artifact, cache reuse, free-space check; secrets from environment only and redacted from logs. No automatic paid instance provisioning or destructive actions. On farm enforce operator budget/time guard, but clearly state local deadline does not stop provider billing; operator must terminate instance or separately configure approved provider shutdown integration.

Phase 2 MLX and vLLM; later ROCm/Vulkan, SGLang and TensorRT-LLM only when validated. Backend adapters advertise features, supported options and telemetry. No unsupported flags passed silently.

## 7. Benchmark methodology
Record exact commands and exit codes, seed, sampling settings, model revision/hash, runtime build, batch/ubatch, GPU layers, cache K/V dtype, flash attention, CPU threads, context size, actual per-session context, slot count and actual active sessions. Record warmup and cold/warm startup separately. At least 3 repeats for quick, 5 for full where budget permits; report individual samples, mean/median/stddev and p95 where sample count is adequate. Preserve failures and partial runs.

| Suite | Tests | Key result |
|---|---|---|
| Quick | PP512/2048, TG512, API 1 request | basic compatibility and speed |
| Synthetic | PP512/2048/4096/8192/16384, TG512/1024 | PP/TG separately |
| Long context | 8K/16K/32K/64K/112K prompt + 2048 output where supported | actual token counts, TTFT, PP/TG, memory |
| Concurrency | 1/2/4/8/16/32 sessions; 64+ opt-in | per-session TG, aggregate, wall throughput, latency |
| Quality | deterministic reasoning, coding unit tests, multilingual and structured output | correctness, completion rate |
| Agentic | bounded benign mock tools, multi-step local workflows, orchestration | tool schema validity, task success, latency |
| Energy | same workload at approved power settings if supported | GPU energy, tokens/J, cost |

Concurrency: run two separate series: fixed total context and fixed context per session. Ensure prompt + output + template fit in actual slot. Count exact input tokens with backend tokenizer; avoid claiming nominal context allocated means filled. Use identical workload fixtures across hardware, distinguish cached vs uncached prompts, measure request start/end via monotonic clock. Capture all responses and finish reasons; output cap reached is not proof of a complete answer. Synthetic fixed-length generation and natural stopping workloads reported separately. `llama-bench -pg` combines PP+TG; do not label as separate metrics. For API use timing fields/logs and wall-clock; verify output token counts. Validate actual overlap, not merely number of configured slots.

Formulas:
- Aggregate TG = sum of overlapping per-session decode rates (label as such).
- End-to-end throughput = sum of completion tokens / elapsed wall time from batch submission to last response.
- TTFT = request submission to first generated token; distinguish first visible text from reasoning token if measurable.
- Energy (J) = time-weighted integration of sampled watts; Wh = J/3600. Missing telemetry and sampling coverage explicitly reported. GPU telemetry is not whole-machine energy.
- Cost per million completion tokens = hourly rental rate × 1e6 / (3600 × effective tokens/s). Actual billed cost separately includes setup/download/idle and provider billing granularity.

## 8. Telemetry and run lifecycle
Sample GPU power, temperature, utilization, VRAM, clocks and power limit, CPU/RAM and swap, per GPU where possible; timestamp CSV/JSONL at 0.5–1s cadence. Record time gaps and sampling coverage. Start/stop samples aligned with workloads. No claims about transient peaks beyond observed samples. Thermal/OOM/time/disk safeguards configurable; abort safely and save report. No automatic power limit changes unless explicit opt-in and supported; restore original value in cleanup if changed. Use bounded subprocess timeouts and signal cleanup. Run status PASS/PARTIAL/FAIL/SKIPPED/NOT RUN per test, never manufacture data.

## 9. Reporting contract
```text
results/<UTC-run-id>/
  hardware.json
  manifest.json
  plan.json
  commands.log
  runtime.log
  raw/llama-bench.jsonl
  raw/api/*.json
  telemetry/gpu.csv
  telemetry/system.csv
  summary.json
  charts/*.svg
  report.md
```
Manifest includes versioned schema, timestamp, host pseudonym, runtime/model hashes, configuration, source references, workload fixture hash, planned and actual settings, and optional rental terms. Redact credentials and personal paths/hostnames in publishable output. Report includes setup, methodology, hardware, model fit, PP/TG/TTFT, concurrency, long context, correctness, resource graphs, costs, failures, comparability warnings and reproducibility commands. Chart outputs derive from raw metrics, never invented. Comparison tool rejects or prominently labels mismatched models/settings; separate reference and best-fit tables. Support Markdown report regeneration without rerunning expensive tests.

## 10. Historical baseline — 15 December 2026
RTX 4090 24 GB, i9-13900KF, Ubuntu 24.04 WSL2, 15 GiB RAM available to WSL, llama.cpp build 13349 / 17cc84664, GLM-4.7-Flash Q4_K_M 17.05 GiB, total context 131072, KV Q8_0, Flash Attention, GPU layers requested 99. See companion journal and original logs for details.

| Concurrent sessions | Approx. aggregate TG tok/s | Nominal context/slot |
|---:|---:|---:|
| 1 | 183.14 | 32768 (4 configured) |
| 4 | 386.83 | 32768 |
| 8 | 546.16 | 16384 |
| 16 | 721.51 | 8192 |
| 32 | 940.48 | 4096 |

PP2048 8767.89 tok/s; synthetic TG512 203.37 tok/s. For 32 sessions, observed VRAM up to 22623 MiB, sampled power up to 299.38 W, temperature up to 65°C. These are historical reported figures, not newly rerun tests. Reparse raw logs before publishing. Mac historical GLM Q8 and RTX Q4 are not identical-model comparisons. The 32 concurrent requests are inference sessions, not evidence of 32 autonomous agents. Qwen RTX and long context tests remain pending until results supplied.

## 11. Implementation phases and acceptance criteria
**P0 – baseline:** import journal and raw logs, immutable fixtures, parser unit tests; no hardware mutations. Validate totals, wall time and missing data against known results.

**P1 – usable MVP:** launcher, detection, local model catalog, memory estimator, llama.cpp installer/reuse, local GGUF and pinned download, synthetic/API tests, concurrency, long context, NVIDIA telemetry and Markdown report. Interactive and non-interactive flows, dry-run and bounded time/budget. Test on RTX 4090 and Mac Metal where available. Unknown hardware must fail gracefully rather than use incorrect default.

**P2 – model discovery:** live Hugging Face metadata, filters, licence handling, split artifacts, memory-aware ranking, Qwen reference, larger best-fit models. Add Mac telemetry and cross-host comparison.

**P3 – farm readiness:** clean Linux instance smoke test, non-root workflow, resume, cost report, multi-GPU detection/placement, reproducible profile; do not launch paid workloads without operator approval. First compare 4090 against another GPU using identical reference profile.

**P4 – extended backends and quality:** MLX/vLLM adapters, validated quality and benign tool-calling fixtures, regression tests, charts and publication export. No autonomous offensive tests or external targets in benchmark fixtures.

Acceptance for MVP: clean checkout provides `--help`, detection, dry-run, selectable models, one successful local smoke run with a small compatible artifact, deterministic parsing tests and valid report even on simulated failure. Existing services remain intact. All tests actually run must be listed with outcomes; no claims of GPU validation without actual access. CLI contract can evolve only with documented changes.

## 12. Codex implementation instruction
Implement P0 and P1 first in the selected project directory. Inspect repository and existing code before creating files; preserve unrelated work. Use the companion engineering journal as historical evidence, not as an executable installer. Build the modular launcher and Python core, schemas, tests, and README. Prefer minimal dependencies. Implement read-only detection and dry-run first; no automatic downloads, driver changes or paid workloads in development tests. Use mocks for hardware/API responses where unavailable. Run unit tests and report exact results, files changed, commands used, limitations and next steps. Do not claim P2–P4 complete. Keep model catalog externally editable, and support custom model selection from day one. Do not hardcode hardware or model choices. Where runtime flags vary, inspect actual installed help and document compatibility. Commit only if requested by operator.

## 13. Publication deliverable
After tests, prepare an English LinkedIn post and a professional chart/architecture graphic: Mac Studio M2 Ultra + RTX 4090, local inference, planned or verified orchestration clearly labeled, concurrency scaling, power and cost, exact model/quantization caveats. Include only validated metrics and distinguish agentic workflow validation from concurrent inference. Preserve methodology for portfolio/GitHub publication.
