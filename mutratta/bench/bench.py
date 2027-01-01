#!/usr/bin/env python3
"""Decode and prefill speed of one session on an OpenAI-compatible server.

    python3 mutratta/bench/bench.py URL --label MUTRATTA --model muse-glimmer-1.5-30b-ora-25bpw \
        --reps 2 --max 256 --out results/mutratta.jsonl

Requests are the same JSON for every server: one user message, streamed, thinking at the model's default
(config reasoning_effort=xhigh), temperature 1.0, top_p 0.95, top_k 64, min_p 0. Reasoning tokens count as
decoded tokens.  Decode tps is measured on the client: (completion tokens - 1) / (last token time - first token time).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "presence_penalty": 0.0}


def chat(url: str, model: str, text: str, max_tokens: int, seed: int, reasoning_effort: str | None = None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
        **SAMPLING,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = t_last = None
    usage, timings, pieces = {}, {}, 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            usage = j.get("usage") or usage
            timings = j.get("timings") or timings
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    pieces += 1
    wall = time.perf_counter() - t0
    p_tok = usage.get("prompt_tokens") or timings.get("prompt_n")
    c_tok = usage.get("completion_tokens") or timings.get("predicted_n")
    row = {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "pieces": pieces,
        "wall_s": round(wall, 3),
        "ttft_s": round(t_first - t0, 3) if t_first else None,
        "srv_decode_tps": timings.get("predicted_per_second"),
        "srv_prefill_tps": timings.get("prompt_per_second"),
        "cache_n": timings.get("cache_n"),
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
    }
    if t_first and t_last and c_tok and t_last > t_first:
        row["decode_tps"] = round((c_tok - 1) / (t_last - t_first), 2)
    if t_first and p_tok:
        row["prefill_tps"] = round(p_tok / (t_first - t0), 1)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="muse-glimmer-1.5-30b-ora-25bpw")
    ap.add_argument("--prompts", default=str(HERE / "prompts.json"))
    ap.add_argument("--kinds", default="code,code_debug,prose_explain,prose_essay")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--max", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P = json.load(open(a.prompts))
    rows = []

    def emit(kind: str, name: str, rep: int, row: dict) -> None:
        row = {"label": a.label, "kind": kind, "name": name, "rep": rep, **row}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")

    for rep in range(a.rep_start, a.rep_start + a.reps):
        for name in [n for n in a.kinds.split(",") if n]:
            emit(
                "short",
                name,
                rep,
                chat(a.url, a.model, P["short"][name], a.max, 1000 + rep, a.reasoning_effort or None),
            )
    by = {}
    for r in rows:
        if r.get("decode_tps"):
            by.setdefault(r["name"], []).append(r["decode_tps"])
    if by:
        allv = [v for vs in by.values() for v in vs]
        print(
            f"{a.label} decode mean per kind: "
            + ", ".join(f"{k} {statistics.mean(v):.1f}" for k, v in by.items())
            + f"; all {statistics.mean(allv):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
