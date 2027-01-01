#!/usr/bin/env python3
"""Write the run config for MUTRATTA (default) or the stock Strata baseline.

Examples:
    python3 mutratta/make_config.py --models /path/to/Muse-Glimmer-1.5-30B-Ora-GGUF \
        --out muse-glimmer-ora-25bpw-512k.json
    python3 mutratta/make_config.py --mode stock --out mutratta/bench/stock-strata.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = Path("/home/andre/strata/models/Muse-Glimmer-1.5-30B-Ora-GGUF")
DEFAULT_STOCK_EXE = Path("/home/andre/strata/wt/mutratta-stock/build-glimmer/strata-glimmer")

# Best measured config on 2x RTX 3060 (sm_86): TP=2, 4 paged slots, lazy VMM q4_1 global KV,
# batched DFlash-2 M=4, exact rejection sampling calibrated at QT=1.2 / DOT=0, sparse attention >=24576.
MUTRATTA_ENV = {
    "GLIMMER_SPEC_MODE": "reject",
    "GLIMMER_BATCH_DFLASH": "1",
    "GLIMMER_DF_M": "4",
    "GLIMMER_AR_FP16": "1",
    "GLIMMER_SUFFIX": "0",
    "GLIMMER_SPARSE_MIN_TOKENS": "24576",
    "GLIMMER_DRAFT_Q_TEMP": "1.2",
    "GLIMMER_DRAFT_DOT_SCALE": "0",
}

CUDA_LIB_DIRS = [
    "/usr/local/cuda-12.2/lib64",
    "/usr/local/cuda-12.2/targets/x86_64-linux/lib",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["mutratta", "stock"], default="mutratta")
    ap.add_argument("--models", default=str(DEFAULT_MODELS))
    ap.add_argument("--out", default=str(REPO / "muse-glimmer-ora-25bpw-512k.json"))
    ap.add_argument("--exe", default="")
    ap.add_argument("--port", type=int, default=18125)
    ap.add_argument("--context", type=int, default=512000)
    ap.add_argument("--kv", default="q4_1")
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--log", default="")
    a = ap.parse_args()

    models = Path(a.models).resolve()
    target = models / "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"
    draft = models / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    tokenizer = models / "tokenizer"

    if a.mode == "mutratta":
        exe = Path(a.exe) if a.exe else REPO / "build-glimmer" / "strata-glimmer"
        args = [
            "--model", str(target),
            "--draft", str(draft),
            "--ctx", str(a.context),
            "--parallel", "4",
            "--gpus", "2",
            "--tp", "1",
            "--kv", a.kv,
            "--prefill-chunk", str(a.prefill_chunk),
            "--draft-k", str(a.draft_k),
        ]
        env = dict(MUTRATTA_ENV)
        name = "muse-glimmer-1.5-30b-ora-25bpw"
        port = a.port
        log = a.log or "/home/andre/.local/state/orquestrator/logs/mutratta-muse-glimmer.log"
        cwd = str(REPO)
    else:
        exe = Path(a.exe) if a.exe else DEFAULT_STOCK_EXE
        # Stock upstream Strata (parent of the MUTRATTA branch) runs its native single-slot TP2 path.
        args = [
            "--model", str(target),
            "--draft", str(draft),
            "--ctx", str(a.context),
            "--parallel", "1",
            "--gpus", "2",
            "--tp", "1",
            "--kv", a.kv,
            "--prefill-chunk", str(a.prefill_chunk),
            "--draft-k", str(a.draft_k),
        ]
        env = {}
        name = "muse-glimmer-1.5-30b-ora-25bpw-stock"
        port = a.port + 1
        log = a.log or "/home/andre/.local/state/orquestrator/logs/mutratta-stock.log"
        cwd = "/home/andre/strata/wt/mutratta-stock"

    cfg = {
        "exe": str(exe),
        "args": args,
        "cwd": cwd,
        "tokenizer": str(tokenizer),
        "model_name": name,
        "arch": "muse-glimmer",
        "family": "glimmer",
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        "reasoning_effort": "xhigh",
        "gpu": [0, 1],
        "port": port,
        "lib_dirs": CUDA_LIB_DIRS,
        "log": log,
    }
    if env:
        cfg["env"] = env

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
