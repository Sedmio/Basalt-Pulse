# Basalt-Pulse

Ada Lovelace (`sm_89`) inference fork focused on running **Muse Glimmer 1.5 30B EXL3** at full **128K context** on **8 GB RTX 40-series GPUs** with zero weight spill and no extra weight quantization. Built directly on [Yash456k/Basalt-Ada](https://github.com/Yash456k/Basalt-Ada) ([KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), upstream [Basalt v0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0)).

![Basalt-Pulse 8 GB RTX 4060 Benchmarks](docs/img/basalt-pulse-8gb-benchmark.png)

## Benchmarks

Measured on one machine (Ryzen 7 8745H, 32 GB RAM, RTX 4060 Laptop 8 GB at 125 W, GDDR6 8901 MHz, Debian 13, CUDA 13) using the unmodified [Muse-Ora-1.9-Compact.basalt](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-Ora-1.9bpw-Basalt) (`9.200 GiB`) pack, `--kv int8 --kv-resident host --vram-reserve-mib 64 --max-context 131072 --spec 16` (`0 MiB` PCIe weight spill), and `basalt-bench --seed 42`:

| Build and mode | `pp16384` (tok/s) | `pp32768` (tok/s) | `tg conv` | `tg struct` | `tg prose` |
|---|---:|---:|---:|---:|---:|
| Stock Basalt-Ada v1.0.0 (FP16 prefill) | 660 | 641 | 91 | 426 | 70 |
| Stock Basalt-Ada v1.0.0 (`--prompt-int8`) | 1,050 | 1,010 | 90 | 420 | 68 |
| **Basalt-Pulse (`--prompt-int8`)** | **1,309** *(+24.7% vs i8, 1.98x vs FP16)* | **1,229** *(+21.7% vs i8, 1.92x vs FP16)* | **91** *(99 cold)* | **422** *(430 cold)* | **69** |

*The `Basalt-Pulse` row ran thermally warm (`~84 C`) at the end of a back-to-back sweep; cold `pp16384` reaches `1,357 tok/s` and `7K` prompt chunks reach `1,415 tok/s`.*

Long-context retrieval, multi-tier conversation cache, and coding checks (`128K` context, `--prompt-int8 --spec 16`):

| Workload | Prefill | Decode | Verification |
|---|---:|---:|---|
| 37K needle-in-a-haystack (cold) | **1,244–1,294 tok/s** (`27.8–30.5 s`) | **160 tok/s** | Exact match |
| 118K needle-in-a-haystack (cold) | **938 tok/s** (`125.7 s`) | **80 tok/s** | Exact match |
| 36K cached multi-turn follow-up (RAM + NVMe cache) | **0.1 s TTFT** (`35,893` cached tok) | 54–70 tok/s | Exact match |
| 36K new single-turn same prefix (`--prompt-cache-every 8192`) | **9.6 s TTFT** (`24,576` cached tok) | 71 tok/s | Exact match |
| 5-task executable coding suite (Python / Rust / C11 ASan+UBSan) | 1,150–1,354 tok/s | **110–219 tok/s** (`290` peak) | **4/5 PASS** (matches stock) |

## What Basalt-Pulse Changes

All changes live in 11 files under `include/basalt/models/museglimmer/` and `src/models/museglimmer/`, verified with `cuobjdump` for **0 register spills** in `exl3.cu`:

- **L2-resident striped EXL3 -> INT8 `cublasLt` prefill (`exl3.cu`, `prompt.cpp`, `model.hpp`):** replaces `prompt_i8_dense` on full `512`-token chunks with an XOR-swizzled `dequant_exl3_i8` kernel feeding zero-workspace `cublasLtMatmul` (`CUBLAS_COMPUTE_32I`). Strip heights (`1536` gate/up, `384` down, `3072` Q/O) align to 24-SM wave counts while keeping `W_strip + X_i8 + Y_strip` inside Ada's 32 MiB L2 cache (108–120 TOPS measured, 95–97% of RTX 4060 Laptop dense INT8 peak), reusing idle `PromptPath` buffers (`0` bytes extra VRAM).
- **L2-interleaved FP32 SwiGLU strip fusion (`exl3_prompt_mlp_i8`):** consumes `gate` and `up` INT32 strips directly from L2 into exact FP32 Hadamard-rotated hidden states with explicit `[-127, 127]` INT8 clamping (`6.5e-5` RMS relative diff vs stock `prompt_int8`).
- **Decode scheduling and epilogue fusions (`exl3.cu`, `attn.cu`, `glue.cu`, `session_forward.cpp`):** deterministic Split-K (`SK=3` down, `SK=2` o_proj), deeper `cp.async` pipelining (`Tiles=8` at 1.5 bpw, `Tiles=4` at 2–3 bpw), LPTF heavy-bitrate-first scheduling in `group_dense_mixed` and `group_dense_pair`, plus fused `attn_merge -> EXL3 pack`, `SwiGLU -> down pack`, and single-pass `exl3_post_sublayer_6656` (Split-K/INT32 scaling, register FWHT, optional `--ablate`, post-norm residual add, and next RMSNorm).
- **DFlash-2 drafter (`drafter.hpp`, `batch_draft.cpp`, `exl3.cu`):** paired single-launch K+V (`exl3_draft_pair`) and INT8 Tensor Core draft head (`exl3_draft_head` for `202048x6656`).

## Requirements

- NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series), 8 GB+ VRAM.
- Linux x86-64 (AVX2), NVIDIA driver R580+, CUDA 13 toolkit (or cuBLAS 13).
- Build tools: CMake 3.30+, Ninja, GCC 13+.
- System RAM: 16 GB minimum for 128K host KV; 32 GB recommended when enabling the RAM conversation cache.

## Quick Start

### 1. Build from source

```sh
git clone https://github.com/Sedmio/Basalt-Pulse && cd Basalt-Pulse
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=museglimmer
cmake --build build -j --target basalt basalt-bench
```

Pass `-DBASALT_MODELS=all` to build every model supported by upstream Basalt-Ada. Run `bin/basalt doctor` to verify GPU, driver, and cuBLAS detection.

### 2. Download the model pack

Download `Muse-Ora-1.9-Compact.basalt` (`9.200 GiB`, SHA-256 verification steps in [docs/models/museglimmer-exl3.md](docs/models/museglimmer-exl3.md)):

```sh
uv tool run --from huggingface-hub hf download \
  yash456k/Muse-Glimmer-1.5-30B-Ora-1.9bpw-Basalt \
  Muse-Ora-1.9-Compact.basalt --local-dir models
```

### 3. Serve at 128K context

```sh
bin/basalt serve \
  --model models/Muse-Ora-1.9-Compact.basalt \
  --alias muse-glimmer-1.5 \
  --host 127.0.0.1 --port 8080 \
  --max-context 131072 \
  --kv int8 --kv-resident host \
  --prompt-int8 --vram-reserve-mib 64 --spec 16 \
  --prompt-cache 8 --prompt-cache-every 8192 \
  --conversation-cache-mib 4096 --conversation-cache-slots 8 \
  --conversation-cache-disk-mib 32768 --conversation-cache-dir ./cache/muse
```

On Linux systemd services, set `LimitMEMLOCK=infinity` so the RAM conversation cache can page-lock without hitting the default 8 MiB `mlock` limit.

Send a test request (OpenAI and Anthropic APIs are served on the same port):

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

### 4. Reproduce the benchmark

```sh
bin/basalt-bench --model models/Muse-Ora-1.9-Compact.basalt \
  -t conv,struct,prose -p 16384,32768 --seed 42 -- \
  --kv int8 --kv-resident host --vram-reserve-mib 64 --max-context 131072 --spec 16 --prompt-int8
```

## Scope and Limitations

- L2 strip heights (`choose_l2_strip_rows`) and Split-K shapes (`6656`, `19968`) are tuned first for 24-SM / 32 MiB L2 Ada GPUs (RTX 4060 / 4060 Laptop) running Muse Glimmer 1.5 EXL3; other shapes and GPUs fall back to the existing EXL3 kernels.
- `--prompt-int8` is an approximate prefill mode (same flag and precision envelope as upstream Basalt-Ada); omit `--prompt-int8` for exact FP16 prompt prefill.
- Verified on Linux x86-64 (Debian 13, RTX 4060 Laptop 8 GB, CUDA 13); Windows build support is inherited from upstream Basalt-Ada and has not been benchmarked separately here.

## Documentation

Upstream Basalt documentation is kept in `docs/`: [models](docs/models/index.md), [Muse EXL3 guide](docs/models/museglimmer-exl3.md), [running](docs/running.md), [configuration](docs/configuration/index.md), [API](docs/api.md), and [building](docs/building.md).

## Credits and License

- **Upstream engine:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and contributors.
- **Ada & Muse EXL3 forks:** [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and [Yash456k/Basalt-Ada](https://github.com/Yash456k/Basalt-Ada) (`muse-exl3-ada` / `v1.0.0`), on which Basalt-Pulse is directly built.
- **Third-party code & licenses:** see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

Licensed under MIT — see [LICENSE](LICENSE).
