# Muse Glimmer 1.5 EXL3 on Ada

This experimental build runs the text side of Muse Glimmer 1.5 30B on a single Ada GPU with one active sequence. It needs the converter and engine from this branch. See [building](../building.md) for the toolkit and Python setup. Use the Muse-only build to shorten compilation.

~~~sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=museglimmer -DBASALT_BUILD_BENCH=ON -DBUILD_TESTING=ON
cmake --build build --target basalt basalt-bench museglimmer_exl3_test museglimmer_draft_ring_test museglimmer_kv_nvfp4_parity museglimmer_proposal_test sampler_parity sampler_rows_wide_parity spec_tests
build/museglimmer_exl3_test
build/museglimmer_draft_ring_test
build/museglimmer_kv_nvfp4_parity
ctest --test-dir build -R '^(museglimmer_proposals|sampler_parity|sampler_drawn_parity|sampler_rows_wide_parity)$' --output-on-failure
build/spec_tests
~~~

## Quick start with the pre-converted pack

Download the verified single-file `.basalt` pack from [yash456k/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-Basalt](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-Basalt) (built from [yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw) and [yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-assistant-exl3-Win8GB-439MiB)):

~~~sh
hf download yash456k/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-Basalt Muse-Glimmer-1.5-30B-EXL3-1.93bpw-DFlash2-8GB.basalt --local-dir models
bin/basalt serve models/Muse-Glimmer-1.5-30B-EXL3-1.93bpw-DFlash2-8GB.basalt --host 127.0.0.1 --port 8874 --kv int8 --max-context 4096 --max-running 1 --spec 16 --prompt-cache 1 --vram-reserve-mib 64
~~~

## Verified benchmarks on 8 GB RTX 4060 Laptop + 16 GB RAM

Built for single-user local coding and chat: `load_plan.cpp` enforces `1` active text session on EXL3 packs, so extra VRAM cuts PCIe staging and increases on-card context rather than adding concurrent slots.

All decode numbers below were measured on an HP OMEN 16 laptop (RTX 4060 Laptop 8 GB VRAM, AD107 `sm_89`, ~247 GB/s GDDR6, 16 GB system RAM, Windows 11 + WSL2 Ubuntu) with exact greedy verification (`--kv int8`, `--spec 16`, `--vram-reserve-mib 64`, unslewed Linux `CLOCK_MONOTONIC_RAW`) on commit `55bcc17`. Output matched the original port `48d8950` bit-for-bit across `8,782` tokens per pass (`17,564` total across two passes) on the 24 greedy 4K INT8 prompts.

| Workload | Original port `48d8950` | Release `55bcc17` | Notes |
|---|---:|---:|---|
| Held-out fresh Python (12 tasks x 2, 4K) | 46.9 tok/s | **98.9 tok/s** | 104.0 mean, 101.1 median, 12/24 >= 100, peak 149.8 (1.96x net: 52.1 to 102.0 excl. cooling pauses) |
| Dev fresh Python (4 tasks, 4K) | | **115.5 tok/s** | 4/4 >= 100 tok/s, range 106.5 to 124.7 |
| Guided file edit / JSONL (4K) | | **191.6 / 172.0 tok/s** | 196.9 / 140.2 tok/s in the 16K paired run |
| Plain chat, exact greedy (12 x 2, 4K) | 13.3 tok/s | **39.3 tok/s** | 40.3 median (2.17x net: 19.0 to 41.1 excl. cooling pauses); 44.4 tok/s on 4 dev chats |
| HumanEval+ (164 tasks, 16K) | | **151/164 strict** | 159/164 base at 74.8 tok/s (`--kv int8`); 160/164 base at 81.0 (`--kv nvfp4`) |
| 16K prefill (16,128 tokens, `c1c545c`, `--prompt-int8` off vs on) | | **51.4 s -> 26.2 s** | ~314 to ~616 tok/s net (1.96x excl. cooling pauses; 65.3 s vs 30.0 s incl. pauses); same needle key (765/768 top-1, KL 0.00017) |
| 256K Needle-in-a-Haystack (`ec2fcd1`, `--kv nvfp4-int8 --kv-resident host`) | | **Exact** | 261,888 input tokens (retrieval only; timing retracted due to old WSL clock and pauses) |

### Memory, PCIe staging, and disk overflow profile

| Metric | Measured |
|---|---|
| PCIe weight staging (4K INT8) | **429.6 MiB** (25 down-projection prefixes across 2 async DMA slots; 3.11 ms exposed wait coding, 5.14 ms chat) |
| PCIe weight staging (16K INT8) | **543 to 555 MiB** (other 16K runs staged 515 to 562 MiB) |
| Peak engine process RSS | **1,359 MiB (~1.33 GiB)** in the 16K paired run under a 4.5/5 GiB WSL process limit (3,611 MiB / ~3.53 GiB min free Windows RAM); standalone 4K runs peaked around ~1,460 MiB RSS |
| SSD / disk expert streaming | **0 GB** weight streaming during requests (0.70 GiB total Linux process read bytes across 191 timed requests, mmap'd embedding lookups only) |

## Convert

The input directories hold the original EXL3 safetensors, model configuration and quantization metadata. The target directory also needs the tokenizer and template. Use the matching five-layer EXL3 assistant. The pack includes the token table on disk, so the file size exceeds the required VRAM.

~~~sh
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --out muse.basalt --dry-run
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --out muse.basalt
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --verify muse.basalt
~~~

Omit the drafter on all three commands to produce a target-only pack. Verification reads the entire file and compares the sections and tensors with the input checkpoints.

## Serve

Start the local server with the standard Basalt CLI. Select a context size that leaves room for generation and a small runtime margin.

~~~sh
bin/basalt serve muse.basalt --host 127.0.0.1 --port 8874 --kv int8 --max-context 4096 --max-running 1 --spec 16 --prompt-cache 1 --vram-reserve-mib 64
~~~

On a Windows laptop using WSL2, keep the pack on the Linux filesystem if space allows. The server reads embedding rows from that file during generation. Increase the VRAM reservation if the driver reports too little headroom.

With `--spec 16`, the assistant drafts a tree. The target checks either eight or sixteen rows, depending on how much the remaining branches are likely to contribute. The default verifier preserves the target distribution. An exact greedy prompt match can supply up to 64 rows. A request to rewrite an existing file can therefore run much faster than a new function or a chat reply.

`--spec 8` limits both the assistant block and target window. `--spec 0` disables the assistant. The standalone token CLI has a separate generation loop. Measure the server if that is how the model is used. Use `--prompt-cache 0` for independent cold prompts.

### Measuring a reply

Report the GPU, enforced power limit, context, KV format, prompt caching and sampling settings. Divide total generated tokens by total generation time. For end-to-end throughput, use the time from submitting the request to receiving the last chunk. A chat template can generate private reasoning before the first visible text. Count the visible text separately when measuring the experience in a chat client.

The raw completions endpoint accepts fully formatted Glimmer prompts. Opening the answer message directly changes the task compared with a regular chat request. Keep the two measurements separate. Treat text sent to a raw endpoint as trusted input because it can contain role and control tokens.

### Optional faster prompt reads

`--prompt-int8` is off by default. It runs eligible projections in complete, non-final 256-token prompt chunks using signed INT8 operands with INT32 accumulation. The last chunk and incomplete chunks stay at the usual precision. A short prompt can therefore see no benefit. The option operates on an EXL3 pack and requires no weight changes.

The integer products can change the stored attention keys and values. Later words can differ even with a fixed seed and exact verification. This setting accelerates reading an input. It does not accelerate the token verification kernel. The server reports it as lossy, and a reproducible comparison should specify the prompt cache and chunk boundaries. Enable it only if its output tradeoff fits the task.

### Sampling and optional approximate prose

On an unseeded single-session request with positive temperature, the drafter samples siblings without replacement. The verifier accepts a proposal with probability `min(1, p/q)`. A rejected proposal leaves the positive part of `p - q` for the next sibling. The final choice has the target distribution. Explicit seeds keep the usual reproducible target draws. Greedy generation stays exact by default.

`--draft-accept-ratio 1` is the default. Lowering it can change output. For example, `--draft-accept-ratio 0.8` allows a verified alternative with at least 80% of the target winner’s probability under a unit-temperature softmax. The policy applies only to unconstrained greedy text. It preserves any matching winner and leaves sampled draws, control tokens, grammar, logit bias, scoring and logprob requests alone. On the Glimmer tokenizer the verifier checks the message recipient and protects code fences. Plain text can still contain code or structured data, so keep the default when exact output matters.

## Longer conversations

Keep `--kv int8` when comparing against earlier runs of this port. The experimental `--kv nvfp4-int8` option stores each of the 13 global layers in NVFP4 and the 39 sliding-window layers in scaled INT8. This changes rounding and can change answers. The existing `--kv nvfp4` setting retains FP16 rings.

To try the mixed cache with the global layers in host memory, run one server at a time.

~~~sh
bin/basalt serve muse.basalt --host 127.0.0.1 --port 8874 --kv nvfp4-int8 --kv-resident host --max-context 131072 --max-running 1 --spec 16 --prompt-cache 0 --vram-reserve-mib 64
~~~

Check the startup log for all 13 global layers in host NUMA VMM. This requires host virtual memory support in the CUDA driver. The global cells are backed as the conversation grows. At 3,744 bytes per occupied position their payload alone reaches 468 MiB at 128K, 936 MiB at 256K and 1,872 MiB at 512K. The INT8 rings on this build use about 48.6 MiB before allocator rounding. Weights, the assistant, temporary buffers, prompts and other applications need additional space.

The first decode bucket borrows idle prompt buffers for KV transfers. For longer prefixes the model borrows the output buffer until the final layer. If the prefix is too large for that buffer, the attention kernel reads it in groups of complete chunks. Long prompts read their global keys in tiles and carry the unnormalized attention result between tiles. Both the transfers and the attention computation grow with the number of tokens actually in use. A large configured capacity alone says little about latency with a full conversation.

## Data path

The pack preserves the checkpoint trellises and scales. The loader rearranges input tiles into contiguous output pairs for four warps. It permutes large matrices in independent stripes to bound peak scratch use. Each matrix keeps its own input transform, including grouped attention and feed-forward products. The target uses FP16 tensor-core operands and FP32 accumulation. Every lookup and draft runs through the complete target output projection.

By default, only the five-layer assistant uses signed INT8 tensor-core products for eligible block projections. Each rotated input row has its own scale. The matrix product accumulates in INT32, then the engine applies the scales and output transform. This changes which tokens the assistant proposes. The target still verifies them with its original arithmetic. The assistant’s context projections, KV rings and output scoring keep their existing precision. The weight files need no conversion for this change.

The BF16 input table stays in a read-only mapping. Only the required rows are gathered into pinned staging buffers. When the weights exceed available device memory, the loader can split each selected feed-forward down projection on a 32-row boundary. A prefix then streams over PCIe while its suffix and scales stay on the GPU. Two buffers let the next copy overlap work on an earlier layer. If the driver reduces the available memory while the loader prepares those buffers, the loader can restore whole host matrices and give the optional storage back to the KV pool. The host placement option above controls global attention caches independently.

This build uses one active text session. Its numerical behavior differs from the original ExLlamaV3 runner, so evaluate it independently before quoting a quality score. Vision, adapters and multi-GPU inference are outside the tested EXL3 configuration.
