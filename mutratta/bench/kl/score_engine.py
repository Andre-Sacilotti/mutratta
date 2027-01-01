#!/usr/bin/env python3
"""Run one engine config in --jobs teacher-forcing mode over the KLD set.

    python3 mutratta/bench/kl/score_engine.py --config CONFIG.json --set set.json --out-dir out --name name
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="")
    a = ap.parse_args()

    import json
    cfg = json.loads(Path(a.config).read_text())
    items = json.loads(Path(a.set).read_text())["items"]
    outdir = Path(a.out_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = outdir / "jobs.jsonl"
    with jobs.open("w") as f:
        for it in items:
            f.write(json.dumps({
                "id": it["id"],
                "prompt_ids": it["prompt_ids"],
                "cont_ids": it["cont_ids"],
                "tf": len(it["cont_ids"]),
                "gen": 0,
            }) + "\n")

    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GLIMMER_"):
            env.pop(k)
    env.update(cfg.get("env") or {})
    libs = cfg.get("lib_dirs") or []
    if libs:
        env["LD_LIBRARY_PATH"] = ":".join(libs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))

    cmd = [cfg["exe"], *cfg["args"], "--jobs", str(jobs), "--jobs-out", str(outdir)]
    log = outdir / (a.name + ".log" if a.name else "score.log")
    print("+", " ".join(cmd), flush=True)
    with log.open("w") as lf:
        rc = subprocess.run(cmd, cwd=cfg.get("cwd") or None, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    print(f"{a.name or 'engine'}: rc={rc}, log={log}")
    if rc != 0:
        tail = log.read_text(errors="replace").splitlines()[-20:]
        raise SystemExit("\n".join(tail))


if __name__ == "__main__":
    main()
