# Muse Glimmer 1.5 30B EXL3 on 8 GB VRAM · Basalt-Ada v1.0.0

![Basalt-Ada v1.0.0 8 GB Benchmarks](../img/muse-8gb-v1-benchmark-card.png)

**[Muse-Ora-1.9-Compact.basalt](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-Ora-1.9bpw-Basalt)** is the recommended single-file pack for [Basalt-Ada v1.0.0](https://github.com/Yash456k/Basalt-Ada/releases/tag/v1.0.0). It includes Ora Computing’s EXL3 target and a 5-layer DFlash-2 assistant. On an 8 GB RTX 4060 Laptop GPU at 90 W, weighted 4K decode reached **112.96 tok/s on fresh Python** and **44.78 tok/s on plain chat**.

## Quick start

**Prebuilt Linux/WSL2 x64 (`sm_89`).** Use the [v1.0.0 release](https://github.com/Yash456k/Basalt-Ada/releases/tag/v1.0.0) with [uv](https://docs.astral.sh/uv/getting-started/installation/) and CUDA 13 cuBLAS. If the archive is missing from the release assets, build from source below.

```sh
curl -fLO https://github.com/Yash456k/Basalt-Ada/releases/download/v1.0.0/basalt-ada-v1.0.0-linux-x64-sm89.tar.gz
mkdir basalt-ada && tar -xzf basalt-ada-v1.0.0-linux-x64-sm89.tar.gz -C basalt-ada --strip-components=1
cd basalt-ada && uv sync && bin/basalt doctor
```

Continue at [Download and verify the pack](#download-and-verify-the-pack) with the Hugging Face CLI (`hf`). On WSL2, keep the pack on the Linux filesystem.

### Build from source

See the [build prerequisites](https://github.com/Yash456k/Basalt-Ada/blob/v1.0.0/docs/building.md) to build the Muse engine locally.

```sh
git clone --branch v1.0.0 https://github.com/Yash456k/Basalt-Ada.git
cd Basalt-Ada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=museglimmer
cmake --build build
```

### Download and verify the pack

| File | Bytes | Size | Converter verification |
|---|---:|---:|---|
| `Muse-Ora-1.9-Compact.basalt` | 9,878,766,679 | 9.200 GiB | 712 tensors and 7 section checksums verified with `tools/convert/convert.py --verify` |

**9.200 GiB on disk, 8 GB VRAM, 0 MiB spill.** Basalt memory-maps the pack’s 2.69 GiB BF16 `token_embd.weight` from disk (0 VRAM, ~804 MiB peak process RSS). At 4K the GPU holds 6.47 GiB of EXL3 weights (target + 5-layer 439 MiB DFlash-2 assistant) and a 0.21 GiB INT8 KV pool.

```sh
hf download yash456k/Muse-Glimmer-1.5-30B-Ora-1.9bpw-Basalt \
  Muse-Ora-1.9-Compact.basalt --local-dir models
```

Check the SHA-256 before serving. Continue only if `sha256sum` reports `OK`.

```sh
echo 'e711b03db34eef96cd878e15e55aab11198a3b5e22d7fdc76f07c64c0cc5d352  models/Muse-Ora-1.9-Compact.basalt' | sha256sum --check
```

### Serve locally

```sh
bin/basalt serve models/Muse-Ora-1.9-Compact.basalt \
  --host 127.0.0.1 --port 8874 --max-context 4096 --kv int8 \
  --spec 16 --max-running 1 --prompt-cache 0 --vram-reserve-mib 64
```

Send chat requests to `http://127.0.0.1:8874/v1/chat/completions` with `"temperature": 0` for exact greedy decoding. Use `--max-context 16384` for 16K or `--spec 0` to disable the assistant. The EXL3 loader in `load_plan.cpp` enforces one active text session (`--max-running 1`).

## Weights and license

| Component | Source | Format |
|---|---|---|
| Target | [oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR) · `exllamav3/` | 2-bit EXL3 `lm_head`, mixed 1.5 to 4.0 bpw EXL3 decoder, 4-bit EXL3 ring `embed_tokens` decoded to BF16 |
| Embedded drafter | [yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB) | 5-layer EXL3 DFlash-2 assistant, 439 MiB of GPU weights |

The Ora target and packaged model use the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Ora Computing reports **97.3% average accuracy retention** relative to BF16 across 10 reasoning, coding and agent benchmarks for its target checkpoint. The EvalPlus scores below were measured separately with Basalt-Ada.

## Benchmarks

| Testbed | Configuration |
|---|---|
| System | HP OMEN 16 laptop, 16 GB system RAM, Windows 11 + WSL2 Ubuntu |
| GPU | NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM, AD107 `sm_89`, ~247 GB/s GDDR6, 90 W |
| Basalt-Ada settings | Exact greedy (`temperature=0`), `--kv int8 --spec 16 --vram-reserve-mib 64 --max-running 1` unless noted |
| Timing | Unslewed `CLOCK_MONOTONIC_RAW`. Weighted decode is total generated tokens divided by total decode time. End-to-end includes prompt processing. |

### Full suites · v1.0.0 vs v0.10.0

Each 4K suite used 12 prompts × 2 passes = 24 runs. These results compare both the engine and the pack. The engine comparison below holds the target weights fixed.

| Metric | v1.0.0 · Ora 1.9 | v0.10.0 · Muse-1.93 (SC-QAD) | Change |
|---|---:|---:|---:|
| Fresh Python, weighted decode (4K) | **112.96 tok/s** | 98.94 tok/s | +14.2% |
| Plain chat, weighted decode (4K) | **44.78 tok/s** | 39.31 tok/s | +13.9% |
| EvalPlus · HumanEval base | **162/164 (98.8%)** | 159/164 | — |
| EvalPlus · HumanEval+ strict | **153/164 (93.3%)** | 151/164 | — |
| Peak WSL process RAM (`VmHWM`) | **804 MiB** | 1,460 MiB | -45% |

The v1.0.0 EvalPlus run used `--ctx 5120 --kv int8 --prompt-int8` on all 164 tasks. The optional INT8 prompt path can change outputs. The parity checks below apply to the tested greedy runs.

#### 4K decode by pass · v1.0.0

| Workload (tok/s) | Weighted | Pass 1 | Pass 2 | Mean | Median | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Held-out fresh Python | **112.96** | 117.47 | 108.79 | 114.4 | 111.8 | 168.5 |
| Plain chat | **44.78** | 46.00 | 43.62 | 45.6 | 43.9 | 61.9 |

**19/24** Python runs reached at least **100 tok/s**. Both 24-task passes completed with **0 thermal cooldown pauses**.

#### 16K context and memory · v1.0.0

| Workload (`--ctx 16384 --kv int8 --spec 16`) | Decode | Draft acceptance | Tokens per pass |
|---|---:|---:|---:|
| Structured JSONL | **203.3 tok/s** | 96.5% | 32.8 |
| Conversation | 51.1 tok/s | — | — |
| Prose | 35.8 tok/s | — | — |

PCIe weight spill was **0 MiB at 4K, 5K and 16K** with `--kv int8`. At 16K the engine reported **6.47 GiB** of weights on device and **0 B** of spill.

### Live 8 GB engine comparison · ExLlamaV3 1.7.6 vs Basalt-Ada v1.0.0

[Reproduce the comparison with the prompt files and runners](../../bench/muse_8gb/). The tables use the same RTX 4060 Laptop GPU at 90 W, Ora target weights and 4K 8-bit KV.

| Engine · Ora 1.9 bpw, 4K greedy decode | Python (tok/s) | Chat (tok/s) | Load | PCIe weight spill |
|---|---:|---:|---:|---:|
| Stock ExLlamaV3 1.7.6 (TabbyAPI backend, no drafter) | 14.67 | 13.93 | 47.6 s warm (16K) / 131.9 s cold (4K) | — |
| Basalt-Ada v1.0.0 · `--spec 0`, no drafter | **21.24 (1.45x)** | **20.01 (1.44x)** | **4.6 s** | **0 MiB** |
| Basalt-Ada v1.0.0 · `--spec 16`, 439 MiB DFlash-2 + fused mixed-bitrate CUDA | **117.81 (8.03x)** | **46.77 (3.36x)** | **6.3 s** | **0 MiB** |

### Full 8 GB competitor landscape (same HP OMEN 16 RTX 4060 Laptop, 16 GB RAM)

All rows below are direct measurements on the same 8 GB RTX 4060 Laptop (90 W). Context and prompt sets differ across historical runs as noted in each row.

| Stack & model | Coding (tok/s) | Edits / JSONL | Chat (tok/s) | HumanEval / HE+ strict | RAM / spill / reads |
|---|---:|---:|---:|---:|---|
| **Basalt-Ada v1.0.0 · Ora 1.9 bpw + 439 MiB DFlash-2 + Fused** | **113.0** (4K 12x2) · **117.8** (shootout) · **168.5 peak** | **203.3** (16K JSONL) | **44.8** (4K 12x2) · **61.9 peak** | **162/164 (98.8%) / 153/164 (93.3%)** @ 75.7 | **804 MiB** RAM · **0 MiB** spill (4K & 16K) · **0 GB** SSD |
| Basalt-Ada v0.10.0 (`55bcc17`) · SC-QAD 1.93 bpw + DFlash-2 | 98.9 (4K) · 81.1 (16K paired) | 196.9 / 140.2 (16K) | 39.3 (4K) · 32.1 (16K) | 159/164 (97.0%) / 151/164 (92.1%) @ 74.8 | 1.33 to 1.46 GiB RAM · 429 to 543 MiB PCIe spill · 0.7 GiB reads |
| Qwen4-35B-A3B MoE · STQ 2.0 + MTP (16K paired) | 21.4 (16K, 6/12 pass vs Muse 9/12) | 32.3 / 42.2 (16K) | **54.6** (16K casual) | 162/164 / 150/164 @ 44.7 (26 m 18 s) | 4.46 GiB RAM (901 MiB Win free) · 120.6 GiB reads (2.5 bpw OOM) |
| Original Basalt-Ada EXL3 port (`48d8950`) · SC-QAD 1.93 bpw | 46.9 (4K 12x2) | — | 13.3 (4K 12x2) | — | ~430+ MiB PCIe spill |
| ExLlamaV3 + Python DFlash-2 Turbo (`exl3_8gb_turbo`) | 29 to 38 (short bench) | 60 to 65 (short bench) | 8 to 10 (prose) | 30.6 tok/s HE decode (38 m 25 s) | 7,897 MiB peak VRAM · 94 °C |
| Basalt-Ada v1.0.0 · `--spec 0` (no drafter, Ora 1.9 bpw) | 21.2 (4K shootout) | — | 20.0 (4K shootout) | bit-exact to `--spec 16` | **0 MiB** spill · 4.6 s load |
| Stock ExLlamaV3 1.7.6 (TabbyAPI backend, Ora 1.9 bpw) | 14.7 (4K & 16K) | — | 13.9 (4K) · 14.3 (16K) | same Ora weights | 272 MiB VRAM free · 47.6 s warm / 131.9 s cold load |

*Quality note on alternative 2-bit Muse 30B quants (Ora Computing's 10-benchmark suite): Loyal Puli 1.5 (2.0 bpw, 6.95 GB) retains **65.2%** of BF16 accuracy (47.9 LiveCodeBench, 60.0 AIME26), compared to Ora 1.9 bpw's **97.3%** retention (87.6 LiveCodeBench, 97.1 AIME26).*

**Raw single-token kernel speedup** (1.34x Python, 1.43x chat) is approximate. The `--spec 0` run used four Python `dev` tasks and `social0`–`social1`, so the prompts differ from the stock baseline.

**Full system speedup** (8.03x Python, 3.36x chat) includes exact greedy DFlash-2 verification. Both engines ran the same six held-out Python tasks and four chat prompts. Basalt-Ada’s rates combine two passes by total tokens and decode time, with a Python peak of **168.5 tok/s** on `path`.

| Matched prompts | Stock end-to-end (tok/s) | Basalt-Ada `--spec 16` end-to-end (tok/s) | Basalt-Ada pass 1 decode (tok/s) |
|---|---:|---:|---:|
| Python · `session`, `median`, `path`, `groups`, `rle`, `merge` | 13.66 | 101.78 | 125.41 |
| Chat · `social0` through `social3` | 13.63 | 42.58 | 47.78 |

At 16K Q8 KV, ExLlamaV3 1.7.6 measured **14.72 tok/s** on `session` and **14.29 tok/s** on `social0`.

### What changed in v1.0.0

- **Mixed-bitrate CUDA fusion.** `exl3.cu`, `session_forward.cpp` and `native.cpp` fuse Q/Gate/K/V (QGKV) in 48/48 attention blocks and Gate/Up + SwiGLU in 48/48 MLP blocks even when projection bitrates differ. The kernels use 4 KiB of shared memory, have 0 register spills and match the uniform-rate register counts.
- **GPU parity.** The fused path was 100% bit-exact against unfused `55bcc17` on 24/24 tasks, matching 17,188/17,188 tokens across 2 passes. With and without the drafter (`--spec 16` and `--spec 0`), output also matched on the tested prompts.
- **Conversion.** With `--exl3`, `tools/convert/checkpoint_museglimmer_exl3.py` auto-detects single-file `model.safetensors` checkpoints and stream-decodes EXL3 ring `embed_tokens` from `trellis` and `signs` to BF16.

## SC-QAD pack · v0.10.0

The [Muse-1.93 SC-QAD pack](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-Basalt) remains unchanged. It pairs the [SC-QAD 1.93 bpw target](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw) with the same DFlash-2 assistant. On this pack, v1.0.0 mixed-bitrate fusion raised Python `dev` decode from **115.5 to 128.4 tok/s (+11.2%)**.

| File | Bytes | Size |
|---|---:|---:|
| `Muse-Glimmer-1.5-30B-EXL3-1.93bpw-DFlash2-8GB.basalt` | 10,373,695,100 | 9.661 GiB |

```sh
hf download yash456k/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-Basalt \
  Muse-Glimmer-1.5-30B-EXL3-1.93bpw-DFlash2-8GB.basalt --local-dir models
echo '2cd40fa98d4e590777890b01b0bb3be058caee25cb76f5ce27d973e4c2723ffd  models/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-DFlash2-8GB.basalt' | sha256sum --check
```

After the SHA-256 check passes, stop any running server on the same port and start the SC-QAD pack.

```sh
bin/basalt serve models/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-DFlash2-8GB.basalt \
  --host 127.0.0.1 --port 8874 --max-context 4096 --kv int8 \
  --spec 16 --max-running 1 --prompt-cache 0 --vram-reserve-mib 64
```

## Convert from EXL3 checkpoints

For Ora, set `TARGET` to the checkpoint’s `exllamav3/` directory and `DRAFT` to the matching assistant directory. The converter needs the EXL3 safetensors, model configuration and quantization metadata. The target directory also needs the tokenizer and template. Use a separate output file when rebuilding locally.

```sh
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --out muse.basalt --dry-run
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --out muse.basalt
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --verify muse.basalt
```

Omit the drafter on all three commands to produce a target-only pack. Verification reads the entire file and compares the sections and tensors with the input checkpoints.

## Serving notes

With `--spec 16`, the assistant drafts a tree. The target adjusts the verification window based on how much the remaining branches are likely to contribute. The default verifier preserves the target distribution. An exact greedy prompt match can supply additional rows. A request to rewrite an existing file can therefore run much faster than a new function or a chat reply.

`--spec 0` disables the assistant. The standalone token CLI has a separate generation loop. Measure the server if that is how the model is used. Use `--prompt-cache 0` for independent cold prompts.

### Measuring a reply

Report the GPU, enforced power limit, context, KV format, prompt caching and sampling settings. Divide total generated tokens by total generation time. For end-to-end throughput, use the time from submitting the request to receiving the last chunk. A chat template can generate reasoning tokens before the first visible text. Count the visible text separately when measuring the experience in a chat client.

The raw completions endpoint accepts fully formatted Glimmer prompts. Opening the answer message directly changes the task compared with a regular chat request. Keep the two measurements separate. Treat text sent to a raw endpoint as trusted input because it can contain role and control tokens.

### Optional faster prompt reads

`--prompt-int8` is off by default. It runs eligible projections in complete, non-final prompt chunks using signed INT8 operands with INT32 accumulation. The last chunk and incomplete chunks stay at the usual precision. A short prompt can therefore see no benefit. The option operates on an EXL3 pack and requires no weight changes.

The integer products can change the stored attention keys and values. Later words can differ even with a fixed seed and exact verification. This setting accelerates reading an input. It does not accelerate the token verification kernel. The server reports it as lossy, and a reproducible comparison should specify the prompt cache and chunk boundaries. Enable it only if its output tradeoff fits the task.

### Sampling and optional approximate prose

On an unseeded single-session request with positive temperature, the drafter samples siblings without replacement. The verifier accepts a proposal with probability `min(1, p/q)`. A rejected proposal leaves the positive part of `p - q` for the next sibling. The final choice has the target distribution. Explicit seeds keep the usual reproducible target draws. Greedy generation stays exact by default.

`--draft-accept-ratio 1` is the default. Lowering it can change output. The policy applies only to unconstrained greedy text. It preserves any matching winner and leaves sampled draws, control tokens, grammar, logit bias, scoring and logprob requests alone. On the Glimmer tokenizer the verifier checks the message recipient and protects code fences. Plain text can still contain code or structured data, so keep the default when exact output matters.

## Longer conversations

Use `--max-context 16384 --kv int8` for the 16K serving configuration. The experimental `--kv nvfp4-int8` option stores global layers in NVFP4 and sliding-window layers in scaled INT8. This changes rounding and can change answers. The existing `--kv nvfp4` setting retains FP16 rings.

To try the mixed cache with the global layers in host memory, use `--kv nvfp4-int8 --kv-resident host`. Check the startup log for global layers in host NUMA VMM. This requires host virtual memory support in the CUDA driver. The global cells are backed as the conversation grows. Weights, the assistant, temporary buffers, prompts and other applications need additional space.

The first decode bucket borrows idle prompt buffers for KV transfers. For longer prefixes the model borrows the output buffer until the final layer. If the prefix is too large for that buffer, the attention kernel reads it in groups of complete chunks. Long prompts read their global keys in tiles and carry the unnormalized attention result between tiles. Both the transfers and the attention computation grow with the number of tokens actually in use. A large configured capacity alone says little about latency with a full conversation.

## Data path

The pack preserves the decoder’s checkpoint trellises and scales. The loader rearranges input tiles into contiguous output pairs. It permutes large matrices in independent stripes to bound peak scratch use. Each matrix keeps its own input transform, including grouped attention and feed-forward products. The target uses FP16 tensor-core operands and FP32 accumulation. Every lookup and draft runs through the complete target output projection.

By default, only the five-layer assistant uses signed INT8 tensor-core products for eligible block projections. Each rotated input row has its own scale. The matrix product accumulates in INT32, then the engine applies the scales and output transform. This changes which tokens the assistant proposes. The target still verifies them with its original arithmetic. The assistant’s context projections, KV rings and output scoring keep their existing precision. The weight files need no conversion for this change.

The BF16 input table stays in a read-only mapping. Only the required rows are gathered into pinned staging buffers. When the weights exceed available device memory, the loader can split each selected feed-forward down projection on a row boundary. A prefix then streams over PCIe while its suffix and scales stay on the GPU. Two buffers let the next copy overlap work on an earlier layer. If the driver reduces the available memory while the loader prepares those buffers, the loader can restore whole host matrices and give the optional storage back to the KV pool. The host placement option above controls global attention caches independently.

This build uses one active text session. Its numerical behavior differs from the original ExLlamaV3 runner, so evaluate it independently before quoting a quality score. Vision, adapters and multi-GPU inference are outside the tested EXL3 configuration.

## Build and run the Muse tests

See [building](../building.md) for the toolkit and Python setup.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=museglimmer -DBASALT_BUILD_BENCH=ON -DBUILD_TESTING=ON
cmake --build build --target basalt basalt-bench museglimmer_exl3_test museglimmer_draft_ring_test museglimmer_kv_nvfp4_parity museglimmer_proposal_test sampler_parity sampler_rows_wide_parity spec_tests
build/museglimmer_exl3_test
build/museglimmer_draft_ring_test
build/museglimmer_kv_nvfp4_parity
ctest --test-dir build -R '^(museglimmer_proposals|sampler_parity|sampler_drawn_parity|sampler_rows_wide_parity)$' --output-on-failure
build/spec_tests
```
