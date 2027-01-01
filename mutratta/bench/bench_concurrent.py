#!/usr/bin/env python3
"""Concurrent-session decode benchmark (default 4 sessions) for an OpenAI-compatible server.

    python3 mutratta/bench/bench_concurrent.py URL --label MUTRATTA --model ID \
        --sessions 4 --reps 1 --max 256 --out results/mutratta_4s.jsonl

For each prompt kind, launches `--sessions` requests at the same instant (one per slot).  Reports the mean
per-slot decode tok/s and the aggregate tok/s over the concurrent decode window:
    aggregate = sum(completion_tokens - 1) / (latest last-token time - earliest first-token time)
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "presence_penalty": 0.0}


def chat(url: str, model: str, text: str, max_tokens: int, seed: int, barrier: threading.Barrier | None, out: list, idx: int):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
        **SAMPLING,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    if barrier is not None:
        barrier.wait()
    t0 = time.perf_counter()
    t_first = t_last = None
    usage, timings, pieces, err = {}, {}, 0, None
    try:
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
                if j.get("error"):
                    err = str(j["error"])
                for ch in j.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                        now = time.perf_counter()
                        t_first = t_first or now
                        t_last = now
                        pieces += 1
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    wall = time.perf_counter() - t0
    row = {
        "session": idx,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "pieces": pieces,
        "wall_s": round(wall, 3),
        "ttft_s": round(t_first - t0, 3) if t_first else None,
        "decode_first": t_first,
        "decode_last": t_last,
        "wall_start": t0,
        "wall_end": time.perf_counter(),
        "error": err,
    }
    c_tok = usage.get("completion_tokens")
    if t_first and t_last and c_tok and t_last > t_first:
        row["decode_tps"] = round((c_tok - 1) / (t_last - t_first), 2)
    out[idx] = row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="muse-glimmer-1.5-30b-ora-25bpw")
    ap.add_argument("--prompts", default=str(HERE / "prompts.json"))
    ap.add_argument("--kinds", default="code,code_debug,prose_explain,prose_essay")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--max", type=int, default=256)
    ap.add_argument("--out", default="")
    ap.add_argument("--warmup", action="store_true")
    a = ap.parse_args()
    P = json.load(open(a.prompts))
    rows = []

    if a.warmup:
        tmp = [None]
        chat(a.url, a.model, P["short"]["code"], 8, 1, None, tmp, 0)
        print("warmup:", {k: tmp[0].get(k) for k in ("prompt_tokens", "completion_tokens", "decode_tps", "error")}, flush=True)

    for rep in range(a.rep_start, a.rep_start + a.reps):
        for kind in [k for k in a.kinds.split(",") if k]:
            barrier = threading.Barrier(a.sessions)
            out = [None] * a.sessions
            threads = [
                threading.Thread(target=chat, args=(a.url, a.model, P["short"][kind], a.max, 1000 + rep, barrier, out, i))
                for i in range(a.sessions)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            firsts = [r["decode_first"] for r in out if r and r.get("decode_first")]
            lasts = [r["decode_last"] for r in out if r and r.get("decode_last")]
            c_toks = [r["completion_tokens"] for r in out if r and r.get("completion_tokens")]
            per_slot = [r["decode_tps"] for r in out if r and r.get("decode_tps") is not None]
            agg = None
            if firsts and lasts and c_toks and max(lasts) > min(firsts):
                agg = round(sum(max(0, c - 1) for c in c_toks) / (max(lasts) - min(firsts)), 2)
            row = {
                "label": a.label,
                "kind": "short-concurrent",
                "name": kind,
                "rep": rep,
                "sessions": a.sessions,
                "mean_slot_tps": round(statistics.mean(per_slot), 2) if per_slot else None,
                "agg_tps": agg,
                "errors": [r.get("error") for r in out if r and r.get("error")],
                "slots": [
                    {k: (round(v, 3) if k in ("decode_first", "decode_last", "wall_start", "wall_end") and isinstance(v, float) else v)
                     for k, v in r.items() if k not in ("decode_first", "decode_last", "wall_start", "wall_end")}
                    for r in out if r
                ],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            if a.out:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")

    per_slot = [r["mean_slot_tps"] for r in rows if r.get("mean_slot_tps") is not None]
    aggs = [r["agg_tps"] for r in rows if r.get("agg_tps") is not None]
    if per_slot:
        print(f"{a.label} {a.sessions}s mean slot {statistics.mean(per_slot):.1f} tok/s; "
              f"aggregate {statistics.mean(aggs):.1f} tok/s" if aggs else "", flush=True)


if __name__ == "__main__":
    main()
