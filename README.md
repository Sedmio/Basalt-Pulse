# Basalt-Pulse

Ada Lovelace (`sm_89`) performance fork of [Yash456k/Basalt-Ada](https://github.com/Yash456k/Basalt-Ada) ([KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), upstream [Basalt v0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0)) focused on maximizing **Muse Glimmer 1.5 30B EXL3** prefill and decode efficiency on **8 GB RTX 40-series GPUs** without extra weight quantization or extra VRAM allocation.

## Benchmarks (RTX 4060 Laptop 8 GB, 125 W, Linux)

![Basalt-Pulse 8 GB RTX 4060 Benchmarks](docs/img/basalt-pulse-8gb-benchmark.png)

All rows below were measured on the same machine (Ryzen 7 8745H, 32 GB RAM, RTX 4060 Laptop 8 GB at 125 W, GDDR6 8901 MHz, CUDA 13) using the unmodified [Muse-Ora-1.9-Compact.basalt](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-Ora-1.9bpw-Basalt) (`9.200 GiB`) pack, `--kv int8 --kv-resident host --vram-reserve-mib 64 --max-context 131072 --spec 16` (`0 MiB` PCIe weight spill), and `basalt-bench --seed 42`.

| Build and mode | `pp16384` (tok/s) | `pp32768` (tok/s) | `tg conv` | `tg struct` | `tg prose` |
|---|---:|---:|---:|---:|---:|
| Stock Basalt-Ada v1.0.0 (FP16 prefill) | 660 | 641 | 91 | 426 | 70 |
| Stock Basalt-Ada v1.0.0 (`--prompt-int8`) | 1,050 | 1,010 | 90 | 420 | 68 |
| **Basalt-Pulse (`--prompt-int8`)** | **1,309** *(+24.7% vs stock i8, 1.98x vs FP16)* | **1,229** *(+21.7% vs stock i8, 1.92x vs FP16)* | **91** *(99 cold)* | **422** *(430 cold)* | **69** |

*Note: `Basalt-Pulse` row above ran thermally warm (`~84 C`) at the end of a back-to-back 6-minute sweep; cold `pp16384` reaches `1,357 tok/s` and short `7K` prompt chunks reach `1,415 tok/s`.*

Long-context retrieval and multi-tier cache checks (`Muse-Ora-1.9-Compact.basalt`, `128K` context, `--prompt-int8 --spec 16 --ablate`):

| Workload | Prefill | Decode | Verification |
|---|---:|---:|---|
| 37K needle-in-a-haystack (cold) | **1,244–1,294 tok/s** (`27.8–30.5 s`) | **160 tok/s** | Exact match |
| 118K needle-in-a-haystack (cold) | **938 tok/s** (`125.7 s`) | **80 tok/s** | Exact match |
| 36K cached multi-turn follow-up (RAM+NVMe cache) | **0.1 s TTFT** (`35,893` cached tok) | 54–70 tok/s | Exact match |
| 36K new single-turn same prefix (`--prompt-cache-every 8192`) | **9.6 s TTFT** (`24,576` cached tok) | 71 tok/s | Exact match |
| 5-task executable coding suite (Python / Rust / C11 ASan+UBSan) | 1,150–1,354 tok/s | **110–219 tok/s** (peak `290`) | **4/5 PASS** (matches stock) |

## What Basalt-Pulse Adds Over Basalt-Ada v1.0.0

All changes are contained in 11 files (`include/basalt/models/museglimmer/` and `src/models/museglimmer/`), verified with `cuobjdump` for **0 register spills** in `exl3.cu`:

- **L2-resident striped EXL3 -> INT8 `cublasLt` prefill (`exl3.cu`, `prompt.cpp`, `model.hpp`):** replaces the custom `prompt_i8_dense` GEMM on full prompt chunks (`prompt_chunk = 512`) with a bank-conflict-free XOR-swizzled `dequant_exl3_i8` kernel feeding zero-workspace `cublasLtMatmul` (`CUBLAS_COMPUTE_32I`). Strip heights (`1536` for `gate/up`, `384` for `down`, `3072` for `Q/O`) align to 24-SM wave counts while keeping `W_strip + X_i8 + Y_strip` inside Ada's 32 MiB L2 cache (108–120 TOPS measured, 95–97% of RTX 4060 Laptop dense INT8 peak), reusing idle `PromptPath` buffers (`0` bytes extra VRAM).
- **L2-interleaved FP32 SwiGLU strip fusion (`exl3_prompt_mlp_i8`):** consumes `gate` and `up` INT32 strips directly from L2 into exact FP32 Hadamard-rotated hidden states with explicit `[-127, 127]` INT8 clamping (`6.5e-5` RMS relative diff vs stock `prompt_int8`, no sign-flip overflow).
- **Decode tail-wave & launch-overhead reductions (`exl3.cu`, `attn.cu`, `glue.cu`, `session_forward.cpp`):**
  - Deterministic Split-K (`SK=3` on `mlp_down`, `SK=2` on `o_proj`) to eliminate 16-CTA tail waves on 24 SMs.
  - Deeper `cp.async` pipelining (`Tiles=8` at 1.5 bpw, `Tiles=4` at 2–3 bpw), LPTF heavy-bitrate-first scheduling in `group_dense_mixed` (`K/V` before `Q/Gate`), and single-launch dual-rate `group_dense_pair` for MLP `gate+up`.
  - Direct epilogue fusions: `attn_merge_kernel` -> EXL3 Hadamard+frag pack (skips 52 `input_rows(w.o)` launches), `group_swiglu_pack_down` -> packed `down` input (skips 52 `input_rows(w.down)` launches), and single-pass `exl3_post_sublayer_6656` combining Split-K/INT32 scaling, register FWHT, optional `--ablate`, post-norm residual add, and next RMSNorm.
- **DFlash-2 drafter optimizations (`drafter.hpp`, `batch_draft.cpp`, `exl3.cu`):** paired single-launch K+V projection (`exl3_draft_pair`) and INT8 Tensor Core draft head (`exl3_draft_head` for `202048x6656`).

## Build and Run (Linux, `sm_89`)

Requires an NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series), R580+ driver, CUDA 13 toolkit/cuBLAS, CMake 3.30+, Ninja, and GCC 13+.

```sh
git clone https://github.com/Sedmio/Basalt-Pulse && cd Basalt-Pulse
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=museglimmer
cmake --build build -j --target basalt basalt-bench
```

*(Pass `-DBASALT_MODELS=all` to build all upstream Basalt models.)*

Serve `Muse-Ora-1.9-Compact.basalt` at 128K context with INT8 host KV, L2-striped INT8 prefill, DFlash-2, and multi-tier RAM + NVMe conversation caching:

```sh
bin/basalt serve \
  --model models/Muse-Ora-1.9-Compact.basalt \
  --max-context 131072 \
  --kv int8 --kv-resident host \
  --prompt-int8 --vram-reserve-mib 64 --spec 16 \
  --prompt-cache 8 --prompt-cache-every 8192 \
  --conversation-cache-mib 4096 --conversation-cache-slots 8 \
  --conversation-cache-disk-mib 32768 --conversation-cache-dir ./cache/muse
```

*(On Linux systemd services, set `LimitMEMLOCK=infinity` so the RAM conversation cache can page-lock without hitting the default 8 MiB `mlock` cap.)*

Reproduce the 128K `basalt-bench` table:

```sh
bin/basalt-bench --model models/Muse-Ora-1.9-Compact.basalt \
  -t conv,struct,prose -p 16384,32768 --seed 42 -- \
  --kv int8 --kv-resident host --vram-reserve-mib 64 --max-context 131072 --spec 16 --prompt-int8
```

## Scope and Limitations

- L2 strip heights (`choose_l2_strip_rows`) and Split-K shapes (`6656`, `19968`) are tuned for 24-SM / 32 MiB L2 Ada GPUs (RTX 4060 / 4060 Laptop) running Muse Glimmer 1.5 EXL3; other shapes and GPUs automatically fall back to the existing EXL3 kernels.
- `--prompt-int8` is an approximate prefill mode (same flag and precision envelope as upstream Basalt-Ada); omit `--prompt-int8` if you want exact FP16 prompt prefill.
- Tested on Linux x86-64 (Debian 13, RTX 4060 Laptop 8 GB, CUDA 13); Windows builds are inherited from upstream Basalt-Ada and have not been separately benchmarked on this fork.

---

## Inherited from Basalt-Ada (`muse-exl3-ada`)

Fork lineage: [Basalt v0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0) -> [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) -> [Yash456k/Basalt-Ada](https://github.com/Yash456k/Basalt-Ada) (`v1.0.0`) -> **Basalt-Pulse**.

**[Basalt-Ada v1.0.0](https://github.com/Yash456k/Basalt-Ada/releases/tag/v1.0.0)** pairs dense EXL3 weights, mixed-bitrate QGKV + SwiGLU CUDA fusion, and a 5-layer `439 MiB` DFlash-2 speculative drafter so the recommended single-file pack runs on an RTX 4060 Laptop (8 GB, 90 W, 16 GB RAM) with **0 MiB PCIe weight spill** at 4K, 5K, and 16K (`--kv int8`).

![Basalt-Ada v1.0.0 8 GB Benchmarks](docs/img/muse-8gb-v1-benchmark-card.png)

| Release and single-file pack | Size | Python (tok/s) | Chat (tok/s) | HumanEval base | HumanEval+ strict |
|---|---:|---:|---:|---:|---:|
| **v1.0.0 · [Ora 1.9 bpw](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-Ora-1.9bpw-Basalt) (recommended)** | 9.200 GiB | **112.96** | **44.78** | **162/164** | **153/164** |
| v0.10.0 · [SC-QAD 1.93 bpw](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-Basalt) | 9.661 GiB | 98.94 | 39.31 | 159/164 | 151/164 |

**9.200 GiB on disk, 8 GB VRAM, 0 MiB spill.** Basalt memory-maps the pack’s 2.69 GiB BF16 `token_embd.weight` from disk (0 VRAM, ~804 MiB peak process RSS). At 4K the GPU holds 6.47 GiB of EXL3 weights (target + 5-layer 439 MiB DFlash-2 assistant) and a 0.21 GiB INT8 KV pool.

The full suites above report weighted 4K decode across 12 Python and 12 chat prompts, each run twice with exact greedy decoding. The engine comparison below uses smaller sets on the same RTX 4060 Laptop GPU at 90 W.

| Engine · Ora 1.9 bpw, 4K greedy decode | Python (tok/s) | Chat (tok/s) | Load | PCIe weight spill |
|---|---:|---:|---:|---:|
| Stock ExLlamaV3 1.7.6 (TabbyAPI backend, no drafter) | 14.67 | 13.93 | 47.6 s warm (16K) / 131.9 s cold (4K) | — |
| Basalt-Ada v1.0.0 · `--spec 0`, no drafter | **21.24 (1.45x)** | **20.01 (1.44x)** | **4.6 s** | **0 MiB** |
| Basalt-Ada v1.0.0 · `--spec 16`, 439 MiB DFlash-2 + fused mixed-bitrate CUDA | **117.81 (8.03x)** | **46.77 (3.36x)** | **6.3 s** | **0 MiB** |

All three rows ran the **exact same 6 held-out Python tasks** (`session`, `median`, `path`, `groups`, `rle`, `merge`; `2,257` tokens) and **4 chat prompts** (`social0` through `social3`; `770` tokens) on the same RTX 4060 Laptop and Ora weights. `--spec 0` (`1.45x` Python, `1.44x` chat) is the raw single-token kernel speedup; `--spec 16` (`8.03x` Python, `3.36x` chat, peak **168.5 tok/s** on `path`) adds exact greedy DFlash-2 speculative verification with **10/10 bit-exact token parity** against `--spec 0` (`3,027/3,027` tokens identical). Stock ExLlamaV3 1.7.6 does not ship native Muse Glimmer DFlash-2 cross-attention tree drafting; our earlier Python DFlash-2 prototype on top of ExLlamaV3 (`exl3_8gb_turbo` below) reached `30.6 tok/s` HumanEval decode at `7.9 GiB` VRAM.

### All measured 8 GB RTX 4060 Laptop competitors

Every row below was measured on the same HP OMEN 16 laptop (RTX 4060 Laptop 8 GB, 90 W, 16 GB system RAM).

| Stack & model | Coding (tok/s) | Edits / JSONL | Chat (tok/s) | HumanEval / HE+ strict | RAM / spill / reads |
|---|---:|---:|---:|---:|---|
| **Basalt-Ada v1.0.0 · Ora 1.9 bpw + DFlash-2 + Fused** | **113.0** (4K) · **168.5 peak** | **203.3** (16K JSONL) | **44.8** (4K) · **61.9 peak** | **162/164 / 153/164** | **804 MiB** RAM · **0 MiB** spill · **0 GB** SSD |
| Basalt-Ada v0.10.0 (`55bcc17`) · SC-QAD 1.93 bpw + DFlash-2 | 98.9 (4K) · 81.1 (16K) | 196.9 / 140.2 (16K) | 39.3 (4K) · 32.1 (16K) | 159/164 / 151/164 | 1.33 to 1.46 GiB RAM · 429 to 543 MiB PCIe spill |
| Qwen4-35B-A3B MoE · STQ 2.0 + MTP (16K paired) | 21.4 (16K, 6/12 pass) | 32.3 / 42.2 (16K) | **54.6** (16K casual) | 162/164 / 150/164 @ 44.7 | 4.46 GiB RAM · 120.6 GiB reads (2.5 bpw OOM) |
| Original Basalt-Ada EXL3 port (`48d8950`) · 1.93 bpw | 46.9 (4K) | — | 13.3 (4K) | — | ~430+ MiB PCIe spill |
| ExLlamaV3 + Python DFlash-2 Turbo (`exl3_8gb_turbo`) | 29 to 38 (short) | 60 to 65 (short) | 8 to 10 (prose) | 30.6 tok/s HE decode | 7,897 MiB peak VRAM · 94 °C |
| Basalt-Ada v1.0.0 · `--spec 0` (no drafter, Ora 1.9) | 21.2 (4K shootout) | — | 20.0 (4K shootout) | bit-exact to `--spec 16` | **0 MiB** spill · 4.6 s load |
| Stock ExLlamaV3 1.7.6 (TabbyAPI, Ora 1.9) | 14.7 (4K & 16K) | — | 13.9 (4K) · 14.3 (16K) | same Ora weights | 272 MiB VRAM free · 47.6 s warm load |

*Quality note on alternative 2-bit Muse 30B quants (Ora Computing's 10-benchmark suite): Loyal Puli 1.5 (2.0 bpw, 6.95 GB) retains **65.2%** of BF16 accuracy (47.9 LiveCodeBench, 60.0 AIME26), compared to Ora 1.9 bpw's **97.3%** retention (87.6 LiveCodeBench, 97.1 AIME26).*

[Reproduce the benchmarks](bench/muse_8gb/) · [Download, verify and serve Muse-Ora-1.9-Compact.basalt](docs/models/museglimmer-exl3.md#quick-start) · [Full benchmarks and engine comparison](docs/models/museglimmer-exl3.md#benchmarks) · [v1.0.0 Release](https://github.com/Yash456k/Basalt-Ada/releases/tag/v1.0.0)

## What This Fork Adds (Muse Glimmer 1.5 EXL3 on 8 GB)

Everything below was built on this `muse-exl3-ada` fork on top of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada):

- **Dense EXL3 `sm_89` CUDA kernels (`src/models/museglimmer/kernels/exl3.cu`):** 4-warp tiled EXL3 decode (`1.5` to `4.0` bpw, `cp.async` pipelining), **mixed-bitrate QGKV (48/48 attention blocks) and Gate/Up + SwiGLU (48/48 MLP blocks) fusion** (`4 KiB` shared-memory union, `0` register spills, `100%` bit-exact parity), optional `--prompt-int8` prefill, and signed INT8 `m16n8k32` Tensor Core draft projections.
- **8 GB VRAM memory planner & async PCIe staging (`load_plan.cpp`, `exl3_placement.hpp`):** mmap'd disk BF16 `token_embd.weight` (`0` VRAM), bounded in-place tile reordering, double-buffered async DMA prefix streaming when weights exceed VRAM (e.g. 6 GB RTX 4050 or `1.93bpw`), and 0-spill fit on 8 GB with `Ora 1.9bpw`.
- **5-layer `439 MiB` DFlash-2 speculative verification (`drafter.hpp`, `proposal.cu`, `batch_draft.cpp`):** exact greedy adaptive `T = 8 / 16` verification + GPU parity test suite (`tests/models/museglimmer/exl3_test.cu`).
- **Single-file EXL3 converter (`tools/convert/checkpoint_museglimmer_exl3.py`):** converts multi-shard or single-file `model.safetensors` EXL3 checkpoints + EXL3 ring `embed_tokens` (`trellis` + `signs`) + EXL3 DFlash-2 assistant into one checksummed `.basalt` pack with `--verify`.
- **Reproducible 8 GB shootout suite (`bench/muse_8gb/`):** frozen prompt suites and standalone runners for both `Basalt-Ada` and stock `ExLlamaV3`.

## Inherited from KurrynDev13/Basalt-Ada

Upstream fork ([KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), based on [Basalt v0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0) / [basaltllm.com](https://basaltllm.com)) provides the multi-model server, OpenAI/Anthropic APIs, and Ada MoE/GGUF features:

- **Native `sm_89` CUDA kernels:** `hc_fused` `cp.async` fast paths, NVFP4/MXFP8/MMQ prefill, wide `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` decode, `Q6_K` AVX2 CPU offload, and `Q4_1`/`Q4_0` PLE table decode.
- **Hybrid `k8v4` paged KV streaming:** `--kv k8v4 --kv-resident` to fit long context on 8 GB to 16 GB cards.
- **MTP expert LRU cache:** RAM-backed MTP experts with a hot VRAM LRU cache on `<= 16 GiB` GPUs.
- **Memory trim (`POST /v1/trim` & `TRIM`):** Working-set and conversation trim command plus trim-before-stop grace window at RAM critical on Windows.
- **Legacy pack backfill (`--legacy-pack`) & converter guards:** `tools/convert/convert.py --legacy-pack`, `--compat-bf16` Q8_0 projections, `--ignore-meta`, and `dflash2/data` compatibility.

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series) ([platforms](docs/platforms.md)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

**Prebuilt Linux/WSL2 x64 (`sm_89`).** Download the verified release archive from [v1.0.0](https://github.com/Yash456k/Basalt-Ada/releases/tag/v1.0.0) (requires glibc 2.39+ / Ubuntu 24.04+, [uv](https://docs.astral.sh/uv/getting-started/installation/), R580+ driver, and CUDA 13 cuBLAS).

```sh
curl -fLO https://github.com/Yash456k/Basalt-Ada/releases/download/v1.0.0/basalt-ada-v1.0.0-linux-x64-sm89.tar.gz
mkdir basalt-ada && tar -xzf basalt-ada-v1.0.0-linux-x64-sm89.tar.gz -C basalt-ada --strip-components=1
cd basalt-ada && uv sync && bin/basalt doctor
```

For Muse, [download and verify the pack](docs/models/museglimmer-exl3.md#download-and-verify-the-pack), then follow the local serving example.

**Build from source.** CMake creates `.venv` and fetches uv if needed.

```sh
git clone https://github.com/Yash456k/Basalt-Ada && cd Basalt-Ada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-vision
```

Optional, to build only some models (or add `-DPEER_AMPERE=ON` for `sm_86` peer expert tiers):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp
cmake --build build
```

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`, or `windows-arm64/` on Arm64)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

If you serve from a config file, run `bin/basalt doctor --config basalt_config.json` with the same file.
This checks the configured host, port and model paths. A bare `doctor` checks the default port 8080.

This example uses one Ada Lovelace card. From the Basalt-Ada folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Muse EXL3 8 GB fork:** [Yash456k/Basalt-Ada](https://github.com/Yash456k/Basalt-Ada) (`muse-exl3-ada` / `v1.0.0`), on which Basalt-Pulse is directly built.
- **Basalt-Ada contributors:** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **LPTune:** [LatentPort/latentport](https://github.com/LatentPort/latentport) (Apache-2.0),
  adapters [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient)
  and [LPTune-Qwen3.8-27b-Efficient](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
