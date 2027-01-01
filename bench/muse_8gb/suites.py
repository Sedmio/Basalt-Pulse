"""Prompt selection and token-weighted rates shared by both engines."""

import hashlib
import json
from pathlib import Path


SHOOTOUT = "session median path groups rle merge social0 social1 social2 social3".split()
SUITES = ("shootout", "dev", "python12", "chat12", "all24", "raw")


def load_suite(suite):
    prompts = {}
    hashes = {}
    for stem in ("dev", "test", "conversation"):
        data = (Path(__file__).parent / "prompts" / f"{stem}.json").read_bytes()
        hashes[stem] = hashlib.sha256(data).hexdigest()
        prompts.update(json.loads(data))

    dev = [k for k, v in prompts.items() if v["split"] == "dev"]
    python = [k for k, v in prompts.items() if v["split"] == "test"]
    chat = [k for k, v in prompts.items() if v["split"] == "social"]
    names = {
        "shootout": SHOOTOUT,
        "dev": dev,
        "python12": python,
        "chat12": chat,
        "all24": python + chat,
        "raw": dev + ["social0", "social1"],
    }[suite]
    return {name: prompts[name]["ids"] for name in names}, hashes


def summarize(results, rate_key):
    groups = {"python": [], "chat": [], "total": results}
    for row in results:
        kind = "chat" if row["name"].startswith("social") else "python"
        groups[kind].append(row)
    if len({r["name"] for r in results}) == 24:
        for kind in ("python", "chat"):
            groups[f"shootout_{kind}"] = [r for r in groups[kind] if r["name"] in SHOOTOUT]

    summary = {}
    for group, rows in groups.items():
        if not rows:
            continue
        tokens = sum(r["n"] for r in rows)
        decoded = sum(r["decode_tokens"] for r in rows)
        decode = decoded / sum(r["decode_s"] for r in rows)
        e2e = tokens / sum(r["wall_s"] for r in rows)
        summary[group] = {"n": tokens, "decode_tokens": decoded, rate_key: decode, "e2e_tps": e2e}
        print(f"weighted {group} n={tokens} {rate_key}={decode:.2f} e2e_tps={e2e:.2f}")
    return summary
