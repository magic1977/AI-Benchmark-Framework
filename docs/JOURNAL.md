# Local Agentic AI Lab — engineering journal

**Data:** 15.12.2026 | **Status:** ongoing / v0.1

## 1. Cel
Powtarzalne benchmarki lokalnego inference i skalowania równoległych sesji na Mac Studio, PC z NVIDIA oraz wynajmowanych GPU. Docelowo jeden skrypt instalujący runtime, pobierający wskazane modele, uruchamiający testy, zapisujący surowe logi, telemetrię CSV i raport Markdown. Materiał do publikacji LinkedIn po zakończeniu testów.

## 2. Środowisko
| Parametr | PC NVIDIA | Mac Studio (historyczne pomiary) |
|---|---|---|
| GPU | RTX 4090, 24 563–24 564 MiB | M2 Ultra, 64 GB unified memory |
| CPU | i9-13900KF, 32 wątki logiczne | M2 Ultra |
| OS | Ubuntu 24.04.1 LTS / WSL2, kernel 6.6.87.2 | macOS |
| RAM | 15 GiB dostępne dla WSL2, swap 4 GiB | 64 GB współdzielone |
| Dysk | 920 GB wolne w systemie plików WSL | modele na zewnętrznym woluminie |
| Runtime | llama.cpp 1.1.1-dev, build 13349, commit 17cc84664, GNU 13.3.0 | llama.cpp Metal / MLX |
| CUDA | 13.4 (raport sterownika); KMD 617.42 | nie dotyczy |
| Model | GLM-4.7-Flash Q4_K_M, Unsloth, 17.05 GiB, 29.94B | GLM-4.7-Flash Q8_0 / MLX 8-bit; Qwen 35B UD-Q4_K_M |

## 3. Instalacja PC — komendy używane w sesji
Uruchamiane jako root w WSL2. Nie instalować sterownika Linux NVIDIA w WSL; używać sterownika hosta Windows. Poniższe komendy odtwarzają ścieżkę instalacji z sesji; nie są jeszcze zweryfikowanym przenośnym instalatorem dla każdej dystrybucji i wersji CUDA.

```bash
cat /etc/os-release
uname -r
nvidia-smi
nvcc --version
free -h
nproc
lscpu | grep 'Model name'
df -h /
apt update
apt install -y build-essential cmake git wget curl ninja-build libcurl4-openssl-dev
cd /tmp
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
apt update
apt install -y cuda-toolkit-13-4
export PATH=/usr/local/cuda-13.4/bin:$PATH
cd /opt
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --parallel 8
export PATH=/opt/llama.cpp/build/bin:$PATH
llama-server --version
llama-cli --list-devices
mkdir -p /opt/models/{glm,qwen,ocr}
cd /opt/models/glm
wget -c https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-Q4_K_M.gguf
```

**Potwierdzone:** wersja llama.cpp, urządzenie CUDA0 RTX 4090, udane benchmarki. Późniejsza detekcja frameworka potwierdziła nvcc 13.4.92; pełne logi instalacji nie zostały dostarczone. Liczba zadań kompilacji nie wpływa na wydajność inference. SM 89 dotyczy RTX 4090; dla innych GPU należy wykryć architekturę.

### Napotkane problemy
- APT lock: PID 1170 `unattended-upgrade --download-only`; cache rósł. Nie usuwać plików blokad.
- `llama-server: command not found`: przed instalacją brak repozytorium w /opt i nvcc.
- Port 8080 zajęty przez poprzedni serwer: sprawdzić `pgrep -af llama-server` oraz `ss -ltnp | grep ':8080'`, zakończyć tylko właściwy proces SIGTERM.
- API lokalne 127.0.0.1; przed dostępem sieciowym dodać uwierzytelnienie i ograniczenia dostępu.

## 4. Benchmark syntetyczny GLM
```bash
llama-bench -m /opt/models/glm/GLM-4.7-Flash-Q4_K_M.gguf \
  -ngl 99 -fa 1 -p 2048,4096 -n 512 -r 3
llama-bench -m /opt/models/glm/GLM-4.7-Flash-Q4_K_M.gguf \
  -ngl 99 -fa 1 -p 512,2048,4096,8192,16384 -n 512,1024 -r 5
```

| Test | Pierwsza seria tok/s | Druga seria tok/s | Odchylenie (druga) |
|---|---:|---:|---:|
| PP512 | — | 8104.31 | 1313.72 |
| PP2048 | 8289.07 | 8767.89 | 56.52 |
| PP4096 | 5914.82 | 7716.52 | 45.45 |
| PP8192 | — | 6379.74 | 14.48 |
| PP16384 | — | 4492.99 | 523.30 |
| TG512 | 205.89 | 203.37 | 0.76 |
| TG1024 | — | 194.71 | 16.88 |

Limit mocy w drugiej serii nie został jednoznacznie potwierdzony. Nie przypisywać jej do testu 300 W. Nazwa architektury w llama-bench: `deepseek2 30B.A3B Q4_K - Medium`.

## 5. Testy API i continuous batching
Serwer uruchamiany oddzielnie dla 4, 8, 16 i 32 slotów. Test jednego żądania wykonano na konfiguracji 4 slotów.
```bash
SLOTS=8 # 4 / 8 / 16 / 32
llama-server -m /opt/models/glm/GLM-4.7-Flash-Q4_K_M.gguf \
  --alias glm-4.7-flash --n-gpu-layers 99 --ctx-size 131072 \
  --parallel "$SLOTS" --flash-attn on --cache-type-k q8_0 \
  --cache-type-v q8_0 --threads 12 --host 127.0.0.1 --port 8080 --metrics
```
W drugim terminalu:
```bash
curl -s http://127.0.0.1:8080/health
N=8 # 4 / 8 / 16 / 32
mkdir -p /opt/benchmarks/glm/api-$N
for i in $(seq 1 "$N"); do
  curl -s http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"glm-4.7-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"Task $i: Write a comprehensive technical guide to deploying PostgreSQL in Docker with backups, monitoring and disaster recovery.\"}],\"max_tokens\":2048,\"temperature\":0.7,\"stream\":false}" \
    > /opt/benchmarks/glm/api-$N/agent-$i.json &
done
wait
```
Powyższa komenda ujednolica katalog wyników; oryginalne testy zapisywały `/tmp/agent-$i.json`. Test pojedynczy używał promptu o Proxmox HA/Ceph, 24 tokeny; testy wieloslotowe PostgreSQL, około 27 tokenów na slot.

| Aktywne sloty | Nominalny kontekst/slot | Tokeny wyjściowe | TG/slot średnio | Suma TG slotów | Czas od launch do release (s) | Efektywny TG (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32768 | 2048 | 183.14 | 183.14 | 11.58 | 176.8 |
| 4 | 32768 | 8192 | 96.71 | 386.83 | 22.60 | 362.5 |
| 8 | 16384 | 16384 | 68.27 | 546.16 | 31.6945 | 516.93 |
| 16 | 8192 | 32768 | 45.09 | 721.51 | 46.9913 | 697.32 |
| 32 | 4096 | 65536 | 29.39 | 940.48 | 72.5823 | 902.92 |

Suma TG to suma zaokrąglonych końcowych szybkości poszczególnych slotów, nie identyczna z przepustowością całej partii. Wynik 16 slotów skorygowano z 721.50 do 721.51 po odczycie pełnego logu. 8/16/32: liczba uruchomień i zakończeń oraz tokenów zweryfikowana z dostarczonych plików. 1/4: logi w rozmowie. Czasy nie obejmują cold start modelu ani rzeczywistego czasu klienta HTTP.

## 6. Telemetria GPU
```bash
nvidia-smi -q -d POWER
mkdir -p /opt/benchmarks/glm
nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks.sm \
  --format=csv -lms 500 | tee /opt/benchmarks/glm/gpu.csv
```
Test 32 slotów, próbki 13:47:17–13:48:32:
- Maks. zmierzona moc 299.38 W; limit fabryczny 450 W.
- Maks. temperatura 65°C; GPU utilization maks. 81%.
- VRAM 22621–22623 MiB / 24564 MiB; zapas 1941 MiB.
- Taktowanie pod obciążeniem 2790–2805 MHz.
- Po zakończeniu 25.67 W, model nadal w VRAM.
- Wcześniej użytkownik zaobserwował około 500 W; brak zapisu potwierdzającego ten pik.
- Nie wyliczać dokładnej energii całego zadania ani tokenów/J z samego piku. Potrzebna zsynchronizowana telemetria całego przebiegu i całkowanie mocy po czasie.

## 7. Mac Studio — wcześniejsze punkty odniesienia
| Test | Wynik |
|---|---:|
| GLM MLX 8-bit PP2048 | ~1155 tok/s |
| GLM MLX 8-bit TG512 | ~52 tok/s |
| GLM llama.cpp Q8_0 pojedynczy slot | ~45–60 tok/s |
| GLM llama.cpp Q8_0 4 aktywne sloty | ~68.59 tok/s łącznie |
| Qwen 35B UD-Q4_K_M PP | ~1115 tok/s |
| Qwen 35B UD-Q4_K_M TG | ~56–60 tok/s |

Nie jest to porównanie identycznych kwantyzacji, runtime, promptów i wersji. Nie wyciągać wniosków o jakości odpowiedzi ani uniwersalnej przewadze GPU. Integracja Mac + PC jest planowana, nie potwierdzona.

## 8. GLM długi kontekst (PASS — 15.12.2026)
Zatrzymać serwer, aby nie dublować alokacji GPU. Sprawdzić `llama-bench --help` dla konkretnego buildu. Test łączony PP+TG (komenda z planu testowego):
```bash
llama-bench -m /opt/models/glm/GLM-4.7-Flash-Q4_K_M.gguf \
  -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 0 \
  -pg 8192,2048 -pg 16384,2048 -pg 32768,2048 \
  -pg 65536,2048 -pg 114688,2048 -r 3
```
`-pg` daje łączną szybkość prompt+generation, nie oddzielne PP i TG. Dla osobnych pomiarów użyć API z kontrolowaną tokenizacją i logami timings. Testować rosnąco, rejestrować OOM zamiast ukrywać niepowodzenie. Planowane również testy 4 × 16K i 8 × 8K, jakość odpowiedzi, GLM Q5, Qwen, porównanie identycznych wag na Mac i NVIDIA.

### Wyniki rzeczywiste — RTX 4090

| Prompt tokens | Generation tokens | Combined PP+TG (tok/s) | Reported deviation |
|---:|---:|---:|---:|
| 8192 | 2048 | 711.37 | 42.38 |
| 16384 | 2048 | 955.16 | 42.31 |
| 32768 | 2048 | 1100.40 | 2.98 |
| 65536 | 2048 | 987.84 | 0.15 |
| 114688 | 2048 | 751.27 | 3.37 |

Model: GLM-4.7-Flash Q4_K_M, 17.05 GiB, 29.94B, CUDA, ngl=99, K/V=q8_0, FA=1. Wszystkie pięć wierszy wynikowych dostarczono 15.12.2026. Maksymalny przetestowany syntetyczny workload: 116736 tokenów łącznie. Brak zgłoszonego OOM w dostarczonym fragmencie; pełny log zakończenia, telemetria i osobne PP/TG dla tej serii nie zostały dostarczone. Nie jest to test jakości rozumienia długiego kontekstu.

## 9. Projekt automatu benchmarkowego (historyczny plan; MVP v0.1 dostępny)
Proponowana struktura:
```text
ai-benchmark/
  benchmark.sh
  configs/
    glm-q4.yaml
    qwen-q4.yaml
  scripts/
    detect-hardware.sh
    install-runtime.sh
    fetch-models.sh
    run-benchmarks.py
    monitor-gpu.py
    render-report.py
  results/<run-id>/
    hardware.json
    manifest.json
    commands.log
    llama-bench.jsonl
    server.log
    gpu.csv
    api/
    summary.json
    report.md
```
Docelowy interfejs (propozycja, nie istniejące polecenie): `./benchmark.sh --profile glm-q4 --suite full --output ./results`.

Wymagania:
- Wykrywać OS, CUDA, GPU, VRAM, compute capability, RAM, dysk, wersję runtime. Wariant Metal na Mac osobno.
- Przypinać commit runtime i rewizję modelu, zapisywać SHA256 GGUF i konfigurację. Nie aktualizować sterowników hosta automatycznie; nie zakładać root na farmie.
- Rozróżniać gotowy runtime, instalację z binariów oraz kompilację; wznawiać pobrania i nie nadpisywać cudzych usług.
- Powtarzalne prompty i ustawienia, warmup, minimum 3–5 prób; zapisywać rozrzut, osobno cold/warm, PP, TG, TTFT, wall time, liczbę faktycznie ukończonych żądań, błędy i obcięcie kontekstu.
- Testy 1/2/4/8/16/32 równoległych sesji w granicach VRAM; zarówno stały całkowity kontekst, jak i stały kontekst na slot (oddzielne serie).
- Długie konteksty, kontrola faktycznej liczby tokenów, jakość odpowiedzi i osobny test rzeczywistych workflow agentowych z narzędziami.
- Telemetria GPU/CPU/RAM, energia GPU w J/Wh, tokeny/J; oznaczać niedostępne metryki zamiast zgadywać. Koszt wynajmu za godzinę wprowadzany przez użytkownika, koszt na milion tokenów = stawka godzinowa × 1e6 / (3600 × efektywny TG), osobno koszt uruchomienia/pobrania.
- Limity czasu, dysku i pamięci; bezpieczne sprzątanie tylko własnych procesów. API domyślnie localhost. Bez sekretów w raportach. Nie uruchamiać automatycznie płatnych instancji.
- Raport Markdown + surowe dane maszynowe do późniejszej analizy, wykresów i publikacji.

## 10. Porównania przyszłych GPU
Kandydaci (nie testowani): RTX 3090, 4090, 5090, A100, H100, H200, L40S, RTX 6000 Ada / PRO. Porównywać identyczny model i kwantyzację, build, długość promptu, liczby slotów i cache, odnotowując wersję sterownika, zegary, power limit, środowisko współdzielone i cenę wynajmu. Nie utożsamiać sumarycznego TG z prędkością pojedynczej sesji.

## 11. Publikacja LinkedIn
Po zakończeniu testów: profesjonalna anglojęzyczna publikacja i grafika z architekturą Mac Studio + RTX 4090, skalowaniem, PP/TG, pamięcią i energią. Podkreślić lokalny inference jako fundament agentic AI, bez twierdzenia, że test równoległych requestów dowodzi autonomicznej pracy 32 agentów. Integracja oraz testy workflow muszą być potwierdzone oddzielnie.

## 12. Źródła / ślad audytu
- Rozmowa 15.12.2026: komendy, konfiguracje, PP/TG, logi 1/4 slotów, NVSMI i telemetria 32 slotów.
- `Pasted text(20261215-134337).txt` — 8 slotów.
- `Pasted text(20261215-134557).txt` — 16 slotów.
- `Pasted text(20261215-134849).txt` — 32 sloty.
- Historyczne wyniki Mac Studio z wcześniejszych testów użytkownika.

## 13. Aktualizacja frameworka — 15.12.2026
- Publiczne repozytorium: https://github.com/magic1977/AI-Benchmark-Framework ; tag początkowy v0.1.0.
- Hardware detection PASS: Linux WSL2, RTX 4090, SM 8.9, 24564 MiB VRAM (23122 MiB wolne przed testem), 15878 MiB RAM (15141 MiB dostępne), CUDA toolkit 13.4.92, driver 617.42, 32 wątki CPU.
- macOS: launcher i podstawowa detekcja PASS; GPU i dostępna pamięć niepełne. Priorytet dalszego rozwoju: Linux NVIDIA CUDA i AMD ROCm; Apple jako punkt odniesienia.
- Automatyczny benchmark end-to-end, Qwen RTX, AMD i farmy GPU: NOT RUN.

## 14. LinkedIn — English working draft (not published)

**Building a reproducible GPU benchmark framework for local and cloud LLM inference**

On a single RTX 4090 (24 GB), running GLM-4.7-Flash Q4_K_M with llama.cpp and CUDA, our preliminary manual benchmarks reached:

- 8,767.89 tokens/s prompt processing (PP2048).
- 203.37 tokens/s synthetic generation (TG512).
- 940.48 tokens/s summed decode rates across 32 concurrent inference sessions; approximately 902.9 completion tokens/s over the server-log batch interval.
- 114,688 input tokens + 2,048 generated tokens in a synthetic long-context benchmark (751.27 combined tokens/s).
- 299.38 W maximum sampled GPU power and 65°C maximum sampled temperature during the 32-session test.

The next step is reproducible testing across NVIDIA and AMD GPUs, including rented cloud instances, with hardware-aware model selection, Qwen and other models, and performance/cost reporting. Apple M2 Ultra is a historical reference, not an apples-to-apples comparison: model quantization and runtime differ. Concurrent inference is not equivalent to autonomous agent execution. The open-source-ready framework is currently an MVP; automated GPU runs and agentic quality tests remain to be validated. Repository: https://github.com/magic1977/AI-Benchmark-Framework

### LinkedIn draft extension — real-world agentic engineering

**A faster LLM does not necessarily make a faster AI agent.**

On the same RTX 4090, I tested GLM-4.7-Flash and Qwen4-35B-A3B on an embedded Linux firmware engineering workflow: inspect documentation, extract a filesystem, inspect its contents, repackage the archive and validate integrity.

GLM's recorded server session lasted approximately 6.5 minutes and reached 80.6K observed context occupancy. Qwen's observed workflow lasted approximately 40 minutes and reached 194.2K context occupancy. In the final stages Qwen generated around 122 tokens/s versus GLM's last UI reading of 58.6 tokens/s, yet spent substantially more time on diagnostics, custom extraction scripts and repeated validation. Qwen required an additional instruction to constrain further debugging.

Qwen reported zero differences across 17,955 archive entries after stream-based repacking, while its extracted working tree retained discrepancies. Neither model's final artifacts have been independently validated. Both initialized with 202,752 context tokens, but GLM used Q8_0 KV cache and Qwen required Q4_0 after an out-of-memory failure with Q8_0. The runs were not controlled repetitions: histories, cache settings and timing boundaries differ. Qwen's supplied server log is only a late-session excerpt, and GPU energy telemetry is unavailable for these agentic runs.

The practical lesson is to benchmark task completion, tool-call efficiency, context management, error recovery, repeated work, human intervention, artifact correctness and end-to-end time alongside raw token throughput. Energy and cost per completed task, independent validation and automatic loop detection are planned extensions of the framework.


## 15. Real-world agentic benchmark — H11 firmware workflow (2026-12-15)

Remote GLM-4.7-Flash Q4_K_M inference on RTX 4090, Open WebUI and execution tools on the Mac-hosted environment. LAN API connectivity verified. Initial attempt at 32768 context per slot failed on a 32908-token request. Subsequent server configuration: total context 202752, parallel 1, ngl 99, flash attention on, K/V q8_0, 12 CPU threads. Server startup confirmed n_ctx_slot=202752 and model loaded. No claim of full GPU residency at this context without allocation telemetry.

Parsed entire supplied server log (64 completed inference requests, including auxiliary requests):

| Metric | Observed |
|---|---:|
| Prompt tokens actually evaluated (sum of prompt eval counters) | 81261 |
| Generated tokens (sum of eval counters) | 20268 |
| Prompt eval time | 64.3982 s |
| Generation eval time | 256.02497 s |
| Weighted PP | 1261.85 tok/s |
| Weighted TG | 79.16 tok/s |
| First launch to last release | 394.155422 s |
| Max slot token count at release | 80569 |
| Releases marked truncated | 0 of 64 |
| LCP-based slot selections | 61 |

Open WebUI reported millions of cumulative logical tokens; these are not equivalent to freshly evaluated prompt tokens because the server reused context prefixes. Do not use the UI totals as physical inference throughput. Reported agent workflow included archive extraction, filesystem inspection, repacking, handling command errors, comparing checksums and writing a Markdown report. Agent-reported rootfs checksum match and artifact persistence remain independently unverified; final workflow status PARTIAL, not PASS. UI temporarily switched to an empty report tab; conversation later recovered. The reported 78-second duration is not verified end-to-end wall time. No GPU power or memory telemetry was supplied for this run. No private LAN addresses, machine identifiers, raw firmware or project files are included in this public journal.

Publication candidate: a real multi-step engineering workflow with 64 completed server inference requests, prefix reuse and approximately 80.6K observed context occupancy. Distinguish workflow execution from independently verified artifact correctness.
