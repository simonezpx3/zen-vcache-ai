# zen-vcache-ai: Practical 3D V-Cache Acceleration for Local AI

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CPU: AMD Ryzen 7 7800X3D](https://img.shields.io/badge/CPU-Ryzen%207%207800X3D%20(96MB%20L3)-orange.svg)](#architecture--memory-split)
[![GPU: RTX 3070 8GB](https://img.shields.io/badge/GPU-RTX%203070%208GB-green.svg)](#real-world-results)
[![llama.cpp: b13068 / b13729](https://img.shields.io/badge/llama.cpp-b13068%20%2F%20b13729-informational.svg)](#quickstart)
[![35B MoE: 89.5 tok/s](https://img.shields.io/badge/35B%20MoE-89.5%20tok%2Fs-38bdf8.svg)](#real-world-results)
[![Qwen4 zen-b13729: 66.1 tok/s](https://img.shields.io/badge/Qwen4%20zen--b13729-66.1%20tok%2Fs-f59e0b.svg)](#real-world-results)
[![1M / 10M RAG: 163 / 296 µs](https://img.shields.io/badge/1M%20%2F%2010M%20RAG-163%20%2F%20296%20%C2%B5s-a78bfa.svg)](#real-world-results)

## TL;DR

If you run local LLMs on an **8 GB VRAM GPU** paired with an **AMD Ryzen X3D CPU (96 MiB L3)**, large models spill into system RAM and feel sluggish. **zen-vcache-ai** is a collection of reproducible benchmarks, CPU/memory wrappers (`vcache-run`), AVX-512 kernels, and `llama.cpp` tuning recipes that push **35B MoE models to 89.5 tok/s** (`--moe-cache-cpu-share 0.8`), accelerate **GPU code editing by 1.2x–10.8x** with zero extra VRAM, run **1M-vector RAG inside L3 in 163 µs**, and scale **10M-vector RAG (`512-d`) to 296 µs** (`3,313 QPS`) via two-tier L3 RaBitQ + THP `VPDPBUSD`.

> [!IMPORTANT]
> **Do not throw all 8 cores at DDR5-spilling MoE experts.** On a single-CCD 7800X3D, dual-channel DDR5-6000 saturates before 8 cores. Pinning inference to **6 cores (`2-7`)** via `vcache-run` leaves cores `0-1` for your desktop/OS and beats 8-core runs in both throughput (`+6.2%` to `+9.3%` over 4C) and tail jitter.

> [!TIP]
> **Core pinning alone does not partition the 96 MiB L3.** Consumer Ryzen CPUs have no hardware PQoS/CAT cache partitioning, so in a 4+4 split (`contention_benchmark.py`), background streaming writes on cores `4-7` still evict L3 lines used by cores `0-3`. Non-temporal hints (`_MM_HINT_NTA` / `_mm_stream_si64`, `GGML_MOE_NTA=1`) prevent L3 pollution under contention (e.g., `+22.2%` on `Qwen3.8-35B-A3B` prompt processing), but on older historical `b13068-zen v2 (86da440)` runs you should A/B test `0/0` vs `1/5` per model (`qwen4-heretic`, archived `moe36-mtp`, and archived `inkling2-mini` ran faster with `0/0`).

## Architecture & Memory Split

```mermaid
flowchart LR
    GPU["8 GB GPU VRAM<br/>Attention + KV (q8_0)<br/>Hot MoE Experts"]
    CPU["Ryzen 7 7800X3D (Cores 2-7)<br/>AVX-512 / MoE Compute"]
    L3["96 MiB 3D V-Cache (11 ns)<br/>Speculative N-Gram Table (&lt;12 MiB)<br/>Vector RAG Index (&lt;=61 MiB)"]
    DDR5["Dual-Channel DDR5-6000<br/>Cold MoE Experts<br/>Non-Temporal Prefetch (NTA)"]

    GPU <-->|"PCIe 4.0 x16"| DDR5
    GPU <-->|"Zero-VRAM Drafting"| CPU
    CPU <-->|"11 ns Hot Cache"| L3
    DDR5 -.->|"Per-model NTA (0/0 vs 1/5)"| CPU
```

## Real-World Results

Measured on **AMD Ryzen 7 7800X3D (96 MiB L3, `SMT=Off`, `THP=always` baseline / `madvise` on `7.3.8-omarchy` & `7.3.10-6-omarchy`) + NVIDIA RTX 3070 8 GB** on Arch Linux:

| Workload | Setup | Result | What It Means in Practice |
| :--- | :--- | :--- | :--- |
| **35B MoE (`Qwen3.8-35B-A3B`)** | `vcache-run -c 2-7` + `--moe-cache-mib 4096` + `--moe-cache-cpu-share 0.8` | **`89.5 tok/s`** (`+17.3%` vs `share=0.0`, `679.5 tok/s` `pp713`) | Smooth 35B MoE on 8 GB VRAM while desktop stays responsive |
| **35B MoE (`Qwen4-35B-A3B` `IQ4_XS`)** | `zen-b13729` `-cmoe --moe-cache-mib 4096` (`NTA=1/T=5`) vs `b13068` lazy NVMe | **`66.12 tok/s`** (**`+38.1%`** vs `b13068` `-ncmoe 30`) · `48.02 tok/s` lazy NVMe | `31.27 GiB` model runs in `7.20 GiB` VRAM (`zen-b13729`) or `2.85 GiB` VRAM + `3.69 GiB` RSS (lazy NVMe) |
| **26B MoE (`Gemma 4 26B.A4B`)** | `6C (2-7)` + `--moe-cache-mib 3072` + `q8_0 KV` | **`40.5 tok/s`**, **50% less KV VRAM** | Fits `c=8192` context with ~0% speed penalty vs FP16 KV |
| **Code Editing (`Qwen3.5-9B`)** | `--spec-type ngram-map-k4v,ngram-mod` (`0 MiB` extra VRAM, `llamAmpere v0.9.6.5`) | **`128.5–134.6 tok/s`** live refactor (up to `231.5` warm; `80.9–701.9` earlier baseline) | Faster code generation and refactoring for free |
| **Local Vector RAG (1M vectors)** | `vcache-vector-bench` (`libl3_vector.so`, 8T AVX-512 `VPOPCNTDQ`, `61 MiB` in L3) | **`162.8 µs`** (**`6,144 QPS`**, `366 GB/s`) | Sub-millisecond retrieval with zero GPU usage; PQ64 FastScan (`VPERMB+VPDPBUSD`, `l3_pq64_fastscan_1m_run.txt`) reaches **`173.99 µs`** / **`367.84 GB/s`** (`8T`; `157.23 µs` / `407.04 GB/s` at `4T`) |
| **10M-Vector RAG (`512-d`)** | Two-tier L3 RaBitQ (`36.5 MiB`) + THP `VPDPBUSD` (`4.84 GiB` DDR5-NTA) | **`296.4 µs`** P50 / **`358.0 µs`** P99 (**`3,313 QPS`**, `0.938` Recall@10) | Scales 10× past L3 capacity with `0` GPU VRAM |
| **Contention Isolation (`NTA`)** | `_mm_stream_si64` background thrashers vs L3 index (`2,883` docs, `7.3.10-6-omarchy`) | **`3,922.7 µs` P99** (`96.4 µs` std vs `4,750.9 µs` / `254.6 µs` std temporal) | Prevents background tasks from spiking RAG/draft latency (`-828.2 µs` P99) |

### Why These Numbers Matter

- **Why `89.5 tok/s` on a 35B MoE (`8 GB` VRAM) is unusual:** A `35B Q4` model is ~`20 GB`, so over `12 GB` spills into system RAM. Dual-channel DDR5-6000 typically yields ~`65–75 GB/s` under load, and naive `llama.cpp` CPU+GPU spillover usually sits around `30–50 tok/s` with desktop stutter. Keeping attention, KV cache, and hot experts in `8 GB` VRAM (`--moe-cache-mib 4096`) while computing 80% of cold cache misses directly on the 3D V-Cache CPU (`--moe-cache-cpu-share 0.8` + `vcache-run -c 2-7` + `GGML_MOE_NTA=1` / `GGML_MOE_THREADS=5`) avoids PCIe DMA stalls and L3 thrashing.
- **Why `162.8 µs` (`6,144 QPS`, `366 GB/s`) for 1M-vector RAG is 10–50× faster than RAM search:** Standard RAM-bound vector search (FAISS/HNSW over DDR5) takes **1–10 ms**. Packing 1M binary vectors into `61 MiB` fits the entire index inside the `96 MiB` 3D V-Cache, where 8-thread AVX-512 `VPOPCNTDQ` computes Hamming distances at `366 GB/s` L3 bandwidth with **0% GPU usage**—ideal as an instant stage-1 retriever before reranking.

### When 3D V-Cache Helps vs. When It Does Not

- **Huge win (2x–5x):** Working sets between **32 MiB and 96 MiB** (HNSW/PQ64 vector RAG, small classifiers) and keeping `< 12 MiB` speculative n-gram tables hot under desktop load. *(Note: `SQLite` mmap on a small `17.52 MB` page-cache-hot DB measured **12.7% slower** than standard I/O in `results/sqlite_mmap_run.txt`.)*
- **No magic bullet:** Dense or MoE model weights **> 96 MiB** streaming from system RAM (e.g., even a `463 MiB` `0.5B Q4_K_M` model on CPU) are bottlenecked by **DDR5 bandwidth**, not L3 size. Fully VRAM-resident GPU models do not touch CPU L3 during forward passes.

### Single-CCD vs. Dual-CCD X3D & Non-X3D CPUs

- **Single-CCD X3D (`7800X3D`, `9800X3D`):** All 8 cores share the single `96 MiB` L3. Pinning inference to `6` cores (`vcache-run -c 2-7`) reserves cores `0-1` for the desktop/compositor while still saturating dual-channel DDR5. On `b13068-zen v2 (86da440)`, A/B test `GGML_MOE_NTA`/`GGML_MOE_THREADS` per model (`0/0` vs `1/5`).
- **Dual-CCD X3D (`7900X3D`, `7950X3D`, `9900X3D`, `9950X3D` — untested on hardware):** Only **CCD0** has the `96 MiB` 3D V-Cache (CCD1 has `32 MiB` L3). Pinning inference strictly to CCD0 (`vcache-run -c 0-5` on 6-core CCD0 chips like `7900X3D`/`9900X3D`, or `-c 0-7` / `-c 2-7` on 8-core CCD0 chips like `7950X3D`/`9950X3D`, while leaving OS/background tasks on CCD1) avoids cross-CCD Infinity Fabric penalties. Do not span cold MoE spillover across both CCDs—desktop Ryzen still shares a single dual-channel DDR5 controller.
- **Non-X3D CPUs (`32 MiB` L3):** A `61 MiB` 1M-vector index will not fit in L3 and falls back to DDR5 speeds, though channel-aware thread pinning and non-temporal hints still help prevent L3 thrashing and DDR5 saturation.

## Quickstart

```bash
# 1. Build AVX-512 + Zen 4 PMU shared libraries
make -C kernels

# 2. Run unit tests & inspect your CPU L3/AVX-512 topology
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m vcache.topology

# 3. (Optional) Apply GGML_MOE_NTA=1 & MADV_HUGEPAGE patches to your llama.cpp checkout
#    Use patches/v1.0.0/ for upstream llama.cpp >= v1.0.0
git -C /path/to/llama.cpp apply "$(pwd)/patches/v1.0.0/ggml-moe-nta.patch"
git -C /path/to/llama.cpp apply "$(pwd)/patches/v1.0.0/ggml-mmap-thp.patch"

# 4. Run hybrid MoE or 10M RAG pinned to 6 cores (2-7) with jemalloc + THP (zen-b13729 default: 1/5; A/B 0/0 vs 1/5 on older b13068)
GGML_MOE_NTA=1 GGML_MOE_THREADS=5 ./bin/vcache-run --profile rag -- llama-server -m model.gguf -ngl 99 -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0.8 -t 6
./bin/vcache-run --profile rag -- python3 benchmarks/bench_l3_rabitq_10m.py --full-10m --json-out results/l3_rabitq_10m.json

# 5. Reproduce the full C/Python benchmark suite (with pre-flight, Zen 4 PMU, and E2E)
./reproduce.sh --perf --full
```

## Detailed Benchmarks & Methodology

<details>
<summary><strong>1. Hybrid MoE Core Scaling, VRAM Expert Cache &amp; KV Quantization</strong></summary>

Measured via `llama-bench -ngl 99 -ot "\.ffn_.*_exps\.=CPU" -p 128 -n 64 -r 3` under `vcache-run`:

| Model | `4C (4-7)` `tg64` | `6C (2-7)` `tg64` | `7C (1-7)` `tg64` | `8C (0-7)` `tg64` | Optimal (`6C` vs `4C`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gemma 4 26B.A4B MXFP4 MoE** (`15.40 GiB`) | `38.18 ± 0.23 t/s` | **`40.54 ± 0.21 t/s`** | `38.69 ± 1.26 t/s` | `37.11 ± 1.33 t/s` | **+6.2%** (`pp128`: **+9.2%**) |
| **Qwen 3.8 35B.A3B Q3_K_M** (`16.44 GiB`) | `59.45 ± 0.73 t/s` | **`64.97 ± 0.76 t/s`** | `63.14 ± 1.80 t/s` | `62.77 ± 2.92 t/s` | **+9.3%** (`pp128`: **+4.5%**) |

**Lazy NVMe `mmap` + `GGML_MOE_NTA=1` (`Qwen4-35B-A3B-Heretic-IQ4_XS`, `31.27 GiB`, `b13068`, `6C 2-7`):**
- `pp128`: `226.33` → **`257.10 tok/s`** (**`+13.6%`**) | `tg64`: `40.34` → **`48.02 tok/s`** (**`+19.0%`**)
- Memory footprint with `--load-mode auto` (`lazy_ranges` excluded from `MADV_HUGEPAGE`): **`2.85 GiB` VRAM**, **`3.69 GiB` RSS** (zero swap thrashing on 30 GiB RAM).

**Historical `b13068-zen v2 (86da440)` Per-Model A/B (archived baseline; `GGML_MOE_NTA`/`GGML_MOE_THREADS` `1/5` vs `0/0`, no `ngram-mod`, median of 3 runs, `linux-omarchy 7.3.8-1`):**

| Model | Class | `1/5` decode | `0/0` decode | Delta (`0/0` vs `1/5`) | `FilePmdMapped` | Best |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-heretic`** | MoE | `46.37 t/s` | **`47.75 t/s`** | **`+2.98%`** *(+8.2% vs v1 `44.13`)* | `0 kB` | **`0/0`** |
| **`moe36-mtp`** | MoE+MTP | `72.01 t/s` | **`75.44 t/s`** | **`+4.76%`** | `0 kB` | **`0/0`** |
| **`inkling2-mini`** | MoE partial | `19.34 t/s` | **`20.36 t/s`** | **`+5.27%`** | `0 kB` | **`0/0`** |
| `moe35` | MoE | **`64.32 t/s`** | `64.23 t/s` | `-0.14%` | `0 kB` | `1/5` |
| `qwen4-ud` | MoE | **`32.95 t/s`** | `32.64 t/s` | `-0.94%` | `0 kB` | `1/5` |
| `thinkingcap` | MoE | **`39.99 t/s`** | `39.87 t/s` | `-0.30%` | `0 kB` | `1/5` |
| `qwen3.5-uncensored` | Dense | **`41.53 t/s`** | `41.30 t/s` | `-0.55%` | `0 kB` | `1/5` |
| `heretic-v4` | Dense | `70.49 t/s` | `70.49 t/s` | `0.00%` | `0 kB` | `tie` |
| `qwen4b` | Dense | **`118.76 t/s`** | `118.75 t/s` | `-0.01%` | `0 kB` | `1/5` |
| `dr-tulu4b` *(retired)* | Dense | **`112.42 t/s`** | `112.39 t/s` | `-0.03%` | `0 kB` | `1/5` |

> **THP nuance (`AnonHugePages` vs `FilePmdMapped`):** On `btrfs` without `CONFIG_READ_ONLY_THP_FOR_FS=y`, file-backed GGUF `mmap` weights report `FilePmdMapped: 0 kB` regardless of `MADV_HUGEPAGE` (it acts as a harmless no-op hint). Transparent HugePages still back **anonymous** allocations (`AnonHugePages`: ~500–630 MiB for heap/compute buffers and `l3_vector_kernel` indexes).

**`b13729` (`a730967`) + `patches/v1.0.0/*` + In-Graph `--moe-cache-mib` (`-c 49152 -ctk/-ctv q8_0 -fa on`, no `ngram-mod`, `6C 2-7`):**

Both `patches/v1.0.0/ggml-moe-nta.patch` and `patches/v1.0.0/ggml-mmap-thp.patch` apply **cleanly** onto upstream `b13729` (`2 files changed, 53 insertions(+), 4 deletions(-)`). Combining dynamic GPU LRU MoE caching (`-cmoe --moe-cache-mib`) with `GGML_MOE_NTA=1` / `GGML_MOE_THREADS=5` beats static `-ncmoe` (`b13068-zen 86da440`) and wins **8/8 metrics** over clean `b13729`:

| Model | `b13068-zen` (`-ncmoe`) | Clean `b13729` (`-cmoe`) | **`zen-b13729` (`NTA=1, T=5`)** | 25k Prompt / Gen (`zen-b13729` vs clean) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-heretic`** (`IQ4_XS`, `4096 MiB`) | `47.87 t/s` *(ncmoe 30)* | `63.60 t/s` | **`66.12 t/s`** *(+38.1% vs b13068, +4.0% vs clean)* | **`1146.77` / `57.14 t/s`** *(+1.8% / +2.2%)* | `7375 MiB` |
| **`qwen4-ud`** (`UD-Q4_K_M`, `3584 MiB`) | `28.33 t/s` *(ncmoe 34)* | `33.62 t/s` | **`34.99 t/s`** *(+23.5% vs b13068, +4.1% vs clean)* | **`830.20` / `33.60 t/s`** *(+5.9% / +1.1%)* | `7343 MiB` |

*(Unpatched `b13729` `qwen4-heretic` `-cmoe --moe-cache-mib 4096` reached `67.20 t/s` on a separate 262-token sweep vs `47.87 t/s` baseline, `+40.4%`. `--moe-cache-fit` aborts when `-ot per_layer_token_embd=CPU` or `-ngl 99` is set; `--moe-cache-cpu-share 0.2` was slower than `0.0` on both models. Historical note: `qwen4-ud`, `dr-tulu4b`, `moe35`, `moe36-mtp`, and `inkling2-mini` in the tables above/below remain as measured archive benchmarks and are retired/archived from our active local stack as of `2026-12-31`.)*

**Additional MoE-4 `zen-b13729` vs `b13068-zen` A/B (pure decode, no `ngram-mod`/`draft-mtp`, `n_predict=160`, `2` runs, `vcache-run -c 2-7 -t 6`, `2026-12-27`):**

| Model | `b13068-zen` | **`zen-b13729` (`-cmoe`)** | Prompt `pp` (`b13068` -> `zen-b13729`) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **`moe35`** (`24k`, `Q3_K_M`, `4608 MiB`) | `OOM (7511+1145 MiB)` | **`87.11 t/s`** *(+35.4% vs v2 `64.32`)* | `—` -> `372.85 t/s` | `6691 MiB` |
| **`moe36-mtp`** (`24k`, `Q3_K_M`, `4096 MiB`, `1/5`) | `57.30 t/s` | **`89.25 t/s`** *(+55.8%)* | `260.63` -> `373.96 t/s` *(+43.5%)* | `6227 MiB` |
| **`thinkingcap`** (`24k`, `MXFP4_MOE`, `3072 MiB`, `0/0`) | `38.89 t/s` | **`41.59 t/s`** *(+6.9%)* | `232.95` -> `293.72 t/s` *(+26.1%)* | `7017 MiB` |
| **`inkling2-mini`** (`48k`, `UD-Q4_K_M+mmproj+LoRA`, `2560 MiB`, `1/5`) | `19.53 t/s` | **`20.04 t/s`** *(+2.6%)* | `42.02` -> `40.41 t/s` | `6223 MiB` *(-606 MiB)* |

**2026-12-31 Production Follow-Up (`zen-b13729` `thinkingcap` CPU Miss-Share + `llamAmpere v0.9.6.5` `ngram-map-k4v`):**

- **`thinkingcap` (`zen-b13729`, `NTA=1/T=5` + `--moe-cache-cpu-share 0.8`):** `63.0 t/s` short (`+37.9%` vs same-run `0/0` short baseline `~45.7 t/s`; `+51.5%` vs `2026-12-27` `41.59 t/s` above), `61.4 t/s` long (`+22.7%`), `929.9 t/s` long `pp` (`+10.3%`), `1221 MiB` free VRAM (`15/15` full-matrix pass, `62.8 t/s` avg, `575 ms` avg TTFT).
- **9B `llamAmpere v0.9.6.5` (`--spec-type ngram-map-k4v,ngram-mod`, `sm_86`, CUDA 13.5):** live refactor jumped to **`128.5 t/s`** (`qwen3.5-uncensored`, `15/15`), **`129.3 t/s`** (`heretic-v4`, `13/15`), and **`134.6 t/s`** (`ornith-1.5-9b`, `15/15`, warm refactor up to `231.5 t/s`). `inkling2-amp` (`v0.9.6.5`) reached `45.3 t/s` (`6203 MiB`, `-447 MiB` VRAM, `14/15`).
- **Full 10-slot SSE `stream=True` matrix (`180 W` thermal test cap, `0` Xid):** max category TTFT `1522.2 ms` across all 10 slots; `qwen3.5-uncensored` `15/15` (`73.6 t/s`, `86 ms`), `ornith-1.5-9b` `15/15` (`70.4 t/s`, `86 ms`), `thinkingcap` `15/15` (`62.8 t/s`, `575 ms`), `qwen4-heretic` `14/15` (`61.6 t/s`, `386 ms`), `swift-qwen4-{std,cyber,heretic}` `14/15` (`49.7–51.8 t/s`, `398–417 ms`), `qwen4b` `13/15` (`109.1 t/s`, `36 ms`). *(Earlier `DFlash2` draft tests on 8 GB `-cmoe` were `-44%` to `-59.5%` slower due to `5.8–15%` acceptance and were dropped.)*

**VRAM Hot-Expert Cache (`--moe-cache-mib`) on 8 GB RTX 3070 (`6C 2-7`):**

| Model | `-ot` (All Experts CPU) | `--moe-cache-mib 2048` | `--moe-cache-mib 3072` | `--moe-cache-mib 4096` | `--moe-cache-mib 4608` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gemma 4 26B.A4B** (`c=8192, q8_0`) | `35.5 t/s` | `31.4 t/s` | **`40.1 t/s`** (+13.0%) | OOM | OOM |
| **Qwen 3.8 35B.A3B** (`c=4096`) | `60.8 t/s` | `55.5 t/s` | `63.1 t/s` | **`72.4 t/s`** (+19.1%) | **`76.3 t/s`** (+25.5%) |

**`llama.cpp v1.0.0` CPU Miss-Share Sweep (`--moe-cache-mib 4096`, `c=4096`, `pp713`, `tg128`, `r=3`):**

| `--moe-cache-cpu-share` | `pp713` (`tok/s`) | `tg128` (`tok/s`) | Delta (`tg128` vs `0.0`) |
| :---: | :---: | :---: | :---: |
| `0.0` (all misses via PCIe) | `647.61 ± 3.56` | `76.24 ± 0.41` | baseline |
| `0.5` | `665.23 ± 0.69` | `83.11 ± 0.53` | `+9.0%` |
| **`0.8` (optimal)** | `679.48 ± 5.03` | **`89.45 ± 3.03`** | **`+17.3%`** |
| `1.0` (no GPU LRU refresh) | **`682.75 ± 2.70`** | `79.15 ± 0.80` | `+3.8%` |

**Long-Context (`pp4096`) KV Cache Quantization (`Gemma 4 26B.A4B`, `6C`):**

| KV Cache (`K / V`) | `pp4096` | `tg64` | Notes |
| :--- | :---: | :---: | :--- |
| `f16 / f16` | `825.89 t/s` | `40.51 t/s` | Baseline precision |
| **`q8_0 / q8_0`** | **`822.81 t/s`** | **`40.43 t/s`** | **~0% speed penalty, 50% KV VRAM** |
| `q4_0 / q4_0` | `798.59 t/s` | `40.21 t/s` | -3.3% prefill dequant overhead |

</details>

<details>
<summary><strong>2. Zen 4 PMU Verification, Cache Cliff &amp; NTA Contention Guard</strong></summary>

- **Cache Cliff (`cache_cliff`, random pointer chasing, 2MB THP):** Latency stays flat at **10.45–11.25 ns** (`8–64 MiB`), rises to **`20.42 ± 0.59 ns`** at `96 MiB`, and spills to DDR5 at **`31.62–56.52 ns`** (`112–256 MiB`). *(By contrast, sequential 4KB-stride reads in `results/hugepages_run.txt` show `-1.6%` noise: `8.96 ms` 4KB vs `9.11 ms` 2MB THP, verified `0 kB` vs `65536 kB` `AnonHugePages`.)*
- **Zen 4 Hardware PMU (`perf stat`, 0% multiplexing):** `ls_dmnd_fills_from_sys.local_ccx = 2,312,927,028` (L3 CCX hits) vs `ls_dmnd_fills_from_sys.dram_io_near = 697,828,326` (DDR5 fills).
- **L3 Thrasher Sensitivity (Cores `0-1`, 64 MiB thrasher):**
  - `16 MiB` buffer (`LsDmndFillsFromSys`): `0.05%` → `57.05%` miss rate (`1,141x` jump)
  - `500k` vector scan (`30.52 MiB`, 8T AVX-512): `80.86 µs` → `4,010.78 µs` (`49.6x` slower)
  - GPU N-Gram Speculative (`MiMo 9B`): `80.7` → `78.4 tok/s` (`-2.8%`)
- **Non-Temporal Guard (`contention_benchmark.py`, 2,883-doc L3 index, `7.3.10-6-omarchy`):**
  - Quiet (`0-3`): `P50 = 3,636.6 µs`, `P99 = 3,963.0 µs`, `STD = 121.0 µs`
  - Unpinned (`0-7`) under 4x 128 MB temporal thrashing: `P99 = 4,358.6 µs`, `STD = 171.7 µs`
  - Pinned (`0-3`) vs Temporal thrashers (`4-7`): `P99 = 4,750.9 µs`, `STD = 254.6 µs`
  - Pinned (`0-3`) vs NTA (`_mm_stream_si64`) thrashers (`4-7`): `P99 = 3,922.7 µs` (`-828.2 µs` vs temporal), `STD = 96.4 µs`

</details>

<details>
<summary><strong>3. Speculative Decoding &amp; On-Policy SpecOPD Micro-Drafts (d64 / d128 / d192)</strong></summary>

**N-Gram Speculative Attribution (`Qwen3-4B Q4_K_M`, `--reasoning-budget 0`):**
- Code Refactoring: `121.8 tok/s` → **`127.3 tok/s`** (`ngram-mod`, 0 MiB VRAM) vs `43.4 tok/s` (untrained `12M` CPU draft).
- Greenfield Rust: `119.7 tok/s` → **`120.6 tok/s`**.

**Standalone Micro-Draft Roofline (`llama-bench`, `vcache-run -c 2-7 -n 128 -r 3`):**

| Micro-Draft | Params / File (`L3` Payload) | CPU 6C (`-ngl 0`) `tg128` | GPU RTX 3070 (`-ngl 99`) `tg128` | Winner |
| :--- | :---: | :---: | :---: | :--- |
| **`d64` (`L=4, d=64`)** | `10.02 M` / `15.81 MiB` | **`5,042.37 ± 29.03 tok/s`** (`0.20 ms/tok`) | `3,234.52 ± 94.03 tok/s` | **CPU 3D V-Cache (+55.9%)** |
| **`d128` (`L=4, d=128`)** | `20.63 M` / `26.56 MiB` | **`4,140.33 ± 85.54 tok/s`** (`0.24 ms/tok`) | `3,466.42 ± 44.81 tok/s` | **CPU 3D V-Cache (+19.4%)** |
| **`d192` (`L=4, d=192`)** | `31.53 M` / `37.61 MiB` (`31.96 MiB` tensors) | **`3,217.65 ± 44.41 tok/s`** (`0.31 ms/tok`) | `3,102.41 ± 67.06 tok/s` | **CPU 3D V-Cache (+3.7%)** |

**On-Policy SpecOPD Out-of-Sample `llama-speculative` (`n_max=4`, `n=96`):**

| Model / Mode | Stage 1 `top1_acc` | Stage 2 `prefix_accept` | Refactor (`accept` / `tok/s`) | Chat Rust (`accept` / `tok/s`) | Greenfield (`accept` / `tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline `Qwen3-4B Q4_K_M` (GPU)** | — | — | `—` / **`120.2–122.0 tok/s`** | `—` / **`120.2–121.8 tok/s`** | `—` / **`120.2–121.4 tok/s`** |
| **Trained `d128` -> `Qwen3-4B` (`ngld=99`)** | `96.53%` | `89.32%` | `13.10%` / `101.2 tok/s` | `5.77%` / `80.3 tok/s` | `3.57%` / `76.4 tok/s` |
| **Trained `d192` -> `Qwen3-4B` (`ngld=0`)** | `96.34%` | `94.01%` | **`18.64%`** / **`110.8 tok/s`** | **`13.10%`** / **`96.6 tok/s`** | **`3.92%`** / `73.7 tok/s` |
| **Baseline `DeepSeek-R1-0528-Qwen3-8B` (GPU)** | — | — | `—` / **`76.0 tok/s`** | `—` / **`76.0 tok/s`** | `—` / **`76.0 tok/s`** |
| **Trained `d192` -> `DeepSeek-R1-8B` (`ngld=99`)** | `92.32%` | `85.42%` | **`13.10%`** / `62.8 tok/s` | `9.03%` / `55.9 tok/s` | **`4.57%`** / `48.9 tok/s` |

*Note: Micro-drafts fit in L3 and run faster on CPU than GPU, but `59k–79k` rollout tokens remain below the ~45–60% acceptance breakeven needed to beat a fast GPU baseline without multi-million-token distillation or EAGLE-style hidden-state reuse. Top-16K `lm_head` shortlist pruning (`benchmarks/bench_shortlist_16k.py`, `results/shortlist_16k_r1_8b.json`) shrinks `d192` `lm_head` from `29.56 MiB` to `3.19 MiB` and accelerates CPU drafting `4.97×` (`142.3 -> 707.3 tok/s`) with negligible acceptance loss (`0.1105 -> 0.1087`), confirming `prefix_accept` remains the primary bottleneck.*

</details>

<details>
<summary><strong>4. Repository Layout</strong></summary>

```text
zen-vcache-ai/
├── bin/               # vcache-run, vcache-spec-bench, vcache-distill-specopd, vcache-train-specopd
├── src/vcache/        # topology, AVX-512 vector ctypes, SpecOPD & Qwen3 draft loader, GGUF exporter
├── kernels/           # OpenMP AVX-512 VPOPCNTDQ/VPDPBUSD/INT8 & Zen 4 PMU C kernels
├── benchmarks/        # Standalone C/Python L3, 10M RaBitQ+VNNI, MCT1 CRF/Cast sims & DDR5 microbenchmarks
├── docs/              # GitHub Pages landing page, robots.txt & sitemap.xml
├── patches/           # ggml-moe-nta.patch (_MM_HINT_NTA), ggml-mmap-thp.patch (MADV_HUGEPAGE)
├── examples/          # Lockless /dev/shm IPC & Zstd L2/L3 stream examples
├── results/           # Saved raw outputs & Zen 4 PMU stats
├── tests/             # Unit tests (topology, vector, specopd, benchmark)
└── reproduce.sh       # Automated reproduction script (--perf, --full)
```

</details>

---

## Acknowledgments

This project builds on the work of the following open-source projects and maintainers:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** & **[ggml](https://github.com/ggml-org/ggml)** (Georgi Gerganov & contributors) — Local LLM inference engine, MoE `mul_mat_id`, and `q8_0` KV cache support.
- **[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)** (Iwan Kawrakow) — Hybrid CPU/GPU MoE optimization techniques and benchmark documentation structure.
- **[Qwen](https://github.com/QwenLM)** (Alibaba Cloud) & **[DeepSeek](https://github.com/deepseek-ai)** — Open-weight MoE and reasoning models (`Qwen3` / `Qwen3.5` / `Qwen3.8`, `DeepSeek-R1`) evaluated in throughput and SpecOPD distillation benchmarks.
- **[jemalloc](https://github.com/jemalloc/jemalloc)** & **[numactl](https://github.com/numactl/numactl)** — Memory allocator and CPU/NUMA pinning primitives used by `vcache-run`.
- **[zstd](https://github.com/facebook/zstd)** & **[SQLite](https://www.sqlite.org/)** — Dictionary compression and memory-mapped database engines benchmarked in L2/L3 studies.

---

## Support / Hardware Fund

If these L3 3D V-Cache benchmarks, Zen 4 PMU measurements, or `llama.cpp` `_MM_HINT_NTA` patches saved you time, you can support future hardware-level research (**target: RTX 3090 24 GB & Zen 5 X3D benchmarks**):

- **Ko-fi (0% platform fee):** [`ko-fi.com/simonezpx3`](https://ko-fi.com/simonezpx3)
- **Bitcoin Lightning:** `arcicml@coinos.io` ([tip page](https://coinos.io/arcicml))
- **Bitcoin (On-chain SegWit):** `bc1qzt3djcdudxx93vjuusph4r5v9w08uca6zqkf85`
- **BIP-21 URI:** [`bitcoin:bc1qzt3djcdudxx93vjuusph4r5v9w08uca6zqkf85?message=Hardware%20Fund`](bitcoin:bc1qzt3djcdudxx93vjuusph4r5v9w08uca6zqkf85?message=Hardware%20Fund)
