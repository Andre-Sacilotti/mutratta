#!/usr/bin/env python3
"""KL divergence / top-1 agreement from engine --jobs teacher-forced top-K files.

    python3 mutratta/bench/kl/kl_table.py --set set.json --ref DIR --ref-name Strata \
        --arm DIR --arm-name MUTRATTA [--top 20]

Each DIR holds <item-id>.tf.bin written by glimmer_main.cpp write_tf_bin:
    int32 P, int32 K, int32 ids[P*K], float logits[P*K], float lse[P]
(logits are raw model logits, lse is the full-vocabulary log-sum-exp).
KL(ref || arm) = sum over the reference's top-`top` tokens of p_ref * (log p_ref - log p_arm),
with downstream tokens missing from the arm's top-K floored at the arm's K-th log-probability.
"""
from __future__ import annotations

import argparse
import array
import json
import math
import statistics
import struct
from pathlib import Path

HEADER = struct.Struct("<ii")


def read_tf(path: Path):
    b = path.read_bytes()
    P, K = HEADER.unpack_from(b, 0)
    off = HEADER.size
    ids = array.array("i")
    ids.frombytes(b[off:off + 4 * P * K])
    off += 4 * P * K
    logits = array.array("f")
    logits.frombytes(b[off:off + 4 * P * K])
    off += 4 * P * K
    lse = array.array("f")
    lse.frombytes(b[off:off + 4 * P])
    if len(lse) != P:
        raise ValueError(f"{path}: truncated lse")
    rows = []
    for p in range(P):
        l = lse[p]
        rows.append({ids[p * K + k]: float(logits[p * K + k]) - l for k in range(K)})
    return rows


def compare(ref_rows, arm_rows, top: int):
    tot = n = agree = positions = 0
    per_prompt = []
    for dr, da in zip(ref_rows, arm_rows):
        psum = 0.0
        pn = 0
        top_r = sorted(dr.items(), key=lambda kv: -kv[1])[:top]
        top_a = sorted(da.items(), key=lambda kv: -kv[1])[:top]
        floor = min(da.values())
        for tid, lp_r in top_r:
            lp_a = da.get(tid, floor)
            psum += math.exp(lp_r) * (lp_r - lp_a)
            pn += 1
        tot += psum
        n += pn
        positions += 1
        agree += (top_r[0][0] == top_a[0][0])
        if pn:
            per_prompt.append(psum / pn)
    return tot / max(n, 1), (statistics.median(per_prompt) if per_prompt else float("nan")), positions, agree


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-name", default="ref")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--arm-name", default="arm")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    items = json.loads(Path(a.set).read_text())["items"]
    ref_dir, arm_dir = Path(a.ref), Path(a.arm)

    kind_vals = {}
    item_means = []
    all_tot = all_n = all_agree = all_pos = 0
    for it in items:
        iid = it["id"]
        kind = it.get("kind", "")
        rr = read_tf(ref_dir / f"{iid}.tf.bin")
        aa = read_tf(arm_dir / f"{iid}.tf.bin")
        if len(rr) != len(aa):
            raise SystemExit(f"{iid}: position count differs {len(rr)} vs {len(aa)}")
        # check forced-token ordering assumptions? eval_teacher_forced writes one row per position
        m, _, np, ag = compare(rr, aa, a.top)
        n = np * a.top
        item_means.append(m)
        all_tot += m * n
        all_n += n
        all_agree += ag
        all_pos += np
        kv = kind_vals.setdefault(kind, [0.0, 0, 0, 0])
        kv[0] += m * n
        kv[1] += n
        kv[2] += ag
        kv[3] += np
        print(f"{iid:14s} ({kind:5s}): KL {m:.5f}  top-1 {100.0 * ag / max(np, 1):.1f}%  positions={np}")
    mean = all_tot / max(all_n, 1)
    med = statistics.median(item_means) if item_means else float("nan")
    print(f"{a.arm_name} vs {a.ref_name}: KL mean {mean:.5f}, median of prompts {med:.5f}, "
          f"top-1 {100.0 * all_agree / max(all_pos, 1):.1f}% over {all_pos} positions")
    for k, v in sorted(kind_vals.items()):
        print(f"  {k:5s}: KL {v[0] / max(v[1], 1):.5f}  top-1 {100.0 * v[2] / max(v[3], 1):.1f}%")


if __name__ == "__main__":
    main()
