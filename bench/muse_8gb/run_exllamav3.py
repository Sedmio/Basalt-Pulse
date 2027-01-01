#!/usr/bin/env python3
"""Measure stock ExLlamaV3 greedy decode on the same Muse input IDs."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import time

from suites import SUITES, load_suite, summarize


def generate(generator, job, name, prompt_len):
    first_at = None
    n = first = 0
    start = time.perf_counter()
    generator.enqueue(job)
    while generator.num_remaining_jobs():
        for result in generator.iterate():
            ids = result.get("token_ids")
            if ids is None or not ids.numel():
                continue
            n += ids.numel()
            if first_at is None:
                first_at = time.perf_counter()
                first = n
    end = time.perf_counter()
    if first_at is None or n == first:
        raise RuntimeError(f"{name}: no tokens after the first batch")

    # The first batch belongs to time-to-first-token, including prefill.
    decode_s, wall_s = end - first_at, end - start
    decode_tps, e2e_tps = (n - first) / decode_s, n / wall_s
    print(f"{name} n={n} decode_tps={decode_tps:.2f} e2e_tps={e2e_tps:.2f}", flush=True)
    return {
        "name": name, "prompt_len": prompt_len, "n": n, "first": first,
        "decode_tokens": n - first, "ttft_s": first_at - start, "decode_s": decode_s,
        "wall_s": wall_s, "decode_tps": decode_tps, "e2e_tps": e2e_tps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True, help="Ora exllamav3/ checkpoint directory")
    parser.add_argument("-cs", "--ctx", type=int, default=4096)
    parser.add_argument("-cq", "--kv-bits", type=int, default=8)
    parser.add_argument("--suite", choices=SUITES, default="shootout")
    parser.add_argument("--cap", type=int, default=1536)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    tasks, hashes = load_suite(args.suite)
    if args.cap < 2 or args.ctx <= max(map(len, tasks.values())) + 129:
        parser.error("allow at least two generated tokens and 128 reserved positions")

    import torch
    from exllamav3 import Generator, GreedySampler, Job, model_init
    from packaging.version import Version

    installed = version("exllamav3")
    if Version(installed) < Version("1.5.4"):
        parser.error("ExLlamaV3 >= 1.5.4 is required")
    print(f"ExLlamaV3 {installed} torch {torch.__version__} ctx={args.ctx} kv_bits={args.kv_bits}")
    loader = argparse.ArgumentParser()
    model_init.add_args(loader)
    options = loader.parse_args(["-m", args.model, "-cs", str(args.ctx), "-cq", str(args.kv_bits)])
    start = time.perf_counter()
    model, _, cache, tokenizer = model_init.init(options)
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer, max_batch_size=1)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    devices = Counter(str(module.device) for module in model.modules)
    allocated = torch.cuda.memory_allocated() / 2**20
    free = torch.cuda.mem_get_info()[0] / 2**20
    print(f"load_s={load_s:.3f} module_devices={dict(devices)} "
          f"vram_alloc_mib={allocated:.1f} vram_free_mib={free:.1f}", flush=True)

    results = []
    for name, ids in tasks.items():
        job = Job(
            input_ids=torch.tensor([ids], dtype=torch.long),
            max_new_tokens=min(args.cap, args.ctx - len(ids) - 128),
            sampler=GreedySampler(),
            stop_conditions=[200001, 200008],
        )
        results.append(generate(generator, job, name, len(ids)))
    summary = summarize(results, "decode_tps")
    if args.json_out:
        report = {
            "exllamav3": installed, "torch": torch.__version__, "ctx": args.ctx,
            "kv_bits": args.kv_bits, "cap": args.cap, "suite": args.suite, "suites": hashes,
            "load_s": load_s, "module_devices": devices, "vram_alloc_mib": allocated,
            "vram_free_mib": free, "results": results, "summary": summary,
        }
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
