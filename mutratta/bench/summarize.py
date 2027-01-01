#!/usr/bin/env python3
"""Markdown summary from bench.py JSONL files: python3 summarize.py NAME=file.jsonl ..."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def load(paths):
    rows = []
    for p in paths:
        p = Path(p)
        rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return rows


def fmt(vals):
    if not vals:
        return "-"
    return f"{statistics.mean(vals):.1f} / {statistics.median(vals):.1f}"


def main() -> None:
    arms = []
    kinds = []
    for spec in sys.argv[1:]:
        name, paths = spec.split("=", 1)
        rows = load(paths.split(","))
        arm = {"name": name, "rows": rows, "decode": {}, "prefill": {}}
        for r in rows:
            k = r["name"]
            if k not in kinds:
                kinds.append(k)
            if r.get("decode_tps") is not None:
                arm["decode"].setdefault(k, []).append(r["decode_tps"])
            if r.get("prefill_tps") is not None:
                arm["prefill"].setdefault(k, []).append(r["prefill_tps"])
        arms.append(arm)

    header = "| engine | " + " | ".join(kinds) + " | all |"
    print("Decode tok/s (mean / median)\n")
    print(header)
    print("|---|" + "---:|" * (len(kinds) + 1))
    for arm in arms:
        cells = [fmt(arm["decode"].get(k, [])) for k in kinds]
        allv = [v for k in kinds for v in arm["decode"].get(k, [])]
        print(f"| **{arm['name']}** | " + " | ".join(cells) + f" | {fmt(allv)} |")

    print("\nPrefill tok/s (mean / median)\n")
    print(header)
    print("|---|" + "---:|" * (len(kinds) + 1))
    for arm in arms:
        cells = [fmt(arm["prefill"].get(k, [])) for k in kinds]
        allv = [v for k in kinds for v in arm["prefill"].get(k, [])]
        print(f"| **{arm['name']}** | " + " | ".join(cells) + f" | {fmt(allv)} |")


if __name__ == "__main__":
    main()
