#!/usr/bin/env python3
"""Measure greedy Muse decode through the Basalt stdin protocol on Linux or WSL2."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from suites import SUITES, load_suite, summarize


def now():
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def show_load_log(stream):
    for line in stream:
        if any(key in line for key in ("EXL3 text:", "KV pool:", "EXL3:", "weights:", "error:", "warning:")):
            print(line, end="", file=sys.stderr, flush=True)


def read_line(process):
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Engine closed stdout unexpectedly")
    if line.startswith("ERR"):
        raise RuntimeError(line.strip())
    return line.split()


def generate(process, name, ids, cap):
    request = f"GEN {cap} temperature=0 " + ",".join(map(str, ids))
    tokens = []
    start = now()
    print(request, file=process.stdin, flush=True)
    while True:
        fields = read_line(process)
        if fields[:1] == ["T"]:
            tokens.extend(map(int, fields[1:]))
        elif fields[:1] == ["DONE"]:
            break
    wall_s = now() - start

    # DONE reports output length, prompt length, prefill/decode ms, then counters.
    if len(fields) < 17 or int(fields[1]) != len(tokens) or int(fields[2]) != len(ids):
        raise RuntimeError(f"{name}: got {len(tokens)} tokens for {len(ids)} input IDs, {' '.join(fields)}")
    if int(fields[8]) != 0:
        raise RuntimeError(f"{name}: unexpected prompt cache hit")
    decode_ms, windows = float(fields[4]), int(fields[16])
    if not tokens or decode_ms <= 0 or windows <= 0:
        raise RuntimeError(f"{name}: no measurable decode, {' '.join(fields)}")

    n = len(tokens)
    digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    tps, adv, step_ms = n * 1000 / decode_ms, n / windows, decode_ms / windows
    print(f"{name} n={n} engine_tps={tps:.2f} adv={adv:.2f} step_ms={step_ms:.2f} "
          f"wall_s={wall_s:.3f} output_hash={digest}", flush=True)
    return {
        "name": name, "prompt_len": len(ids), "cap": cap, "stop": fields[5],
        "n": n, "decode_tokens": n, "decode_s": decode_ms / 1000, "wall_s": wall_s,
        "engine_tps": tps, "windows": windows, "adv": adv, "step_ms": step_ms,
        "output_hash": digest,
    }


def run_pass(command, tasks, args):
    start = now()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, bufsize=1) as process:
        log = threading.Thread(target=show_load_log, args=(process.stderr,))
        log.start()
        try:
            while read_line(process)[:1] != ["READY"]:
                pass
            load_s = now() - start
            print(f"load_s={load_s:.3f}", flush=True)
            rows = []
            for name, ids in tasks.items():
                if rows and args.pause:
                    time.sleep(args.pause)
                cap = min(args.cap, args.ctx - len(ids) - 128)
                rows.append(generate(process, name, ids, cap))
        finally:
            if process.poll() is None:
                try:
                    print("QUIT", file=process.stdin, flush=True)
                    process.wait(timeout=12)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    process.kill()
            log.join()
        if process.wait():
            raise RuntimeError(f"Engine exited with status {process.returncode}")
    return load_s, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="bin/basalt")
    parser.add_argument("--model", required=True, help="Path to the .basalt pack")
    parser.add_argument("--suite", choices=SUITES, default="shootout")
    parser.add_argument("--spec", type=int, default=16)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--cap", type=int, default=1536)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--pause", type=float, default=0, help="Seconds between requests")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    tasks, hashes = load_suite(args.suite)
    if args.passes < 1 or args.cap < 1 or args.pause < 0 or args.spec < 0:
        parser.error("passes and cap must be positive, pause and spec must be nonnegative")
    if args.ctx <= max(map(len, tasks.values())) + 128:
        parser.error("context too short for the prompts and 128 reserved positions")

    command = [
        args.engine, "--model", args.model, "--serve", "--kv", "int8", "--spec", str(args.spec),
        "--max-context", str(args.ctx), "--vram-reserve-mib", "64", "--prompt-cache", "0",
        "--stop-eos", "--max-running", "1",
    ]
    loads, results = [], []
    for index in range(1, args.passes + 1):
        print(f"pass {index}/{args.passes}", flush=True)
        load_s, rows = run_pass(command, tasks, args)
        loads.append(load_s)
        for row in rows:
            row["pass"] = index
        results.extend(rows)
    summary = summarize(results, "engine_tps")
    if args.json_out:
        report = {"args": command, "suite": args.suite, "suites": hashes, "pause_s": args.pause,
                  "load_s": loads, "results": results, "summary": summary}
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
