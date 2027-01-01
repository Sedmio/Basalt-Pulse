# Muse Glimmer 1.5 30B on 8 GB

From the repository root on Linux or WSL2, use Python 3.9+, [Basalt-Ada v1.0.0 and the verified Ora pack](../../docs/models/museglimmer-exl3.md#quick-start). Stop other GPU jobs first. The reference GPU was an 8 GB RTX 4060 Laptop at 90 W.

## Reproduce both Basalt-Ada tables in one run

```sh
python3 bench/muse_8gb/run_basalt.py --model models/Muse-Ora-1.9-Compact.basalt --suite all24 --passes 2 --pause 8 --json-out basalt.json
```

Each pass starts a fresh engine. Read `python` and `chat` for the full suites and `shootout_python` and `shootout_chat` for the stock comparison. Check the startup log for PCIe spill and KV allocation. Use `--engine /path/to/bin/basalt` for a separate installation. The runner uses only the standard library.

For the matched 10-prompt no-drafter comparison (`21.24 tok/s` Python / `20.01 tok/s` chat, `1.45x`/`1.44x` raw over ExLlamaV3 `1.7.6`), run:

```sh
python3 bench/muse_8gb/run_basalt.py --model models/Muse-Ora-1.9-Compact.basalt --spec 0 --suite shootout --pause 4
```

## Stock ExLlamaV3

Use a CUDA PyTorch environment with `packaging` and ExLlamaV3 >= 1.5.4. The comparison used ExLlamaV3 1.7.6 and PyTorch 2.9.0+cu128. Point `-m` at the original [Ora checkpoint directory](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR/tree/main/exllamav3).

```sh
python3 bench/muse_8gb/run_exllamav3.py -m models/exllamav3 -cs 4096 -cq 8 --json-out stock.json
```

Both runners default to `shootout`, greedy generation, 4K context, 8-bit KV and a 1,536-token cap. They pass the stored IDs directly to one active session. Use `--suite shootout` on both engines with Basalt `--spec 0` for a matched no-drafter comparison. The published `raw` ratios use different prompts.

- **Weighted throughput** divides total tokens by total seconds within each group. End-to-end includes prefill and excludes model load and pauses.
- **Basalt-Ada** uses the engine’s decode time and token count from `DONE`. `adv` is tokens per window and `step_ms` is milliseconds per window. `wall_s` uses `CLOCK_MONOTONIC_RAW`. `output_hash` is SHA-256 of the UTF-8 bytes of Python’s `json.dumps(token_ids)`.
- **ExLlamaV3** counts streamed tokens after the first batch for decode and all streamed tokens for end-to-end. The first request includes any remaining startup work.

## Prompts

| Suite | Tasks in execution order |
|---|---|
| `shootout` | `session median path groups rle merge social0 social1 social2 social3` |
| `dev` | `lru interval toposort window` |
| `raw` | `dev` followed by `social0 social1` |
| `python12` | All 12 held-out Python tasks in file order |
| `chat12` | `social0` through `social11` (the six `talk` prompts are unused) |
| `all24` | `python12` followed by `chat12` |

| File | SHA-256 of file bytes |
|---|---|
| [dev.json](prompts/dev.json) | `9e03755678e9d7f61c773b923a5b97efcbe36bb281391feea7bf876508c81edf` |
| [test.json](prompts/test.json) | `853dcaf7da6ef04c98d716923ecf2b52ddf6248e9f88efd0fe231563c01cdfea` |
| [conversation.json](prompts/conversation.json) | `37ec96115f04f455bf2741fbf3ddfe9536a4a45c7d6e90887b3ee950b97e8546` |

## Reproducing HumanEval / HumanEval+ (EvalPlus)

The `162/164` base (`98.8%`) and `153/164` strict (`93.3%`) HumanEval+ scores for `v1.0.0` were generated across all 164 tasks from `HumanEvalPlus.jsonl` with:

```sh
bin/basalt serve models/Muse-Ora-1.9-Compact.basalt \
  --host 127.0.0.1 --port 8874 \
  --kv int8 --spec 16 --max-context 5120 --max-running 1 \
  --prompt-cache 0 --vram-reserve-mib 64 --prompt-int8
```

- Decoding: exact greedy (`temperature=0`), `max_tokens=4096`, stop on EOS (`200001`, `200008`), low reasoning effort.
- Grading: extracted Python solutions graded offline with [EvalPlus](https://github.com/evalplus/evalplus) (`evalplus.evaluate --dataset humaneval --samples completions.jsonl`) inside an isolated sandbox.
- Note on ExLlamaV3 `1.7.6` baseline: stock ExLlamaV3 `1.7.6` does not ship native Muse Glimmer DFlash-2 cross-attention tree drafting (running our Python DFlash-2 prototype `exl3_8gb_turbo` on top of ExLlamaV3 `1.7.6` reached `30.6 tok/s` HumanEval decode at `7,897 MiB` peak VRAM / `94 °C`, compared to `75.7 tok/s` at `0 MiB` spill in `Basalt-Ada v1.0.0`).
