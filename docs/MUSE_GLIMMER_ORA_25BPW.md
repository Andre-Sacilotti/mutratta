# Muse-Glimmer 1.5 30B Ora 2.5bpw + DFlash-2 — 2x RTX 3060 12 GB

Config: `muse-glimmer-ora-25bpw-512k.json` (TP=2, ctx 512000, 4 paged slots, KV global q4_1 lazy VMM, DFlash Q4_K).

## Engine changes (branch `glimmer-ora-25bpw`)

- Lazy VMM paged global KV (`pages=32000`, only 52 MiB mapped initially, grows on demand and evicts R4 shadow tiles when needed).
- Batched DFlash-2 proposal/verify per step (`GLIMMER_BATCH_DFLASH=1`, `GLIMMER_DF_M=4`):
  - batched draft forward across active slots; M=4 block (3 drafts + anchor per slot), host rank-256 chain selector;
  - per-slot draft KV cache (ring 2080), batched tap ingest over committed rows (`ingest_draft_taps_batch`);
  - greedy + ZE speculative paths, exact target verification (commit shifts to next draft token as in solo DFlash).
- GPU-only TP allreduce over mapped host ring (`GLIMMER_AR_FP16=1`, `k_tp_ar_gpu_f16`, 104 calls/step):
  half partials exchanged symmetrically through mapped pinned host memory, paired block flags, no host sync/CPU sum.
- R4 coverage 700/700:
  - Pass 0 repacks shared target/draft LM head to R4 TC tiles (701.4 MiB);
  - Pass 3 reclaims raw IQ* copies of shadowed matrices into host RAM (`raw-weight reclaim: 4.43 GiB`, restorable on
    shadow eviction for lazy KV growth) and repacks the remaining 74 matrices on GPU0 (`pass3 repacked 74 matrices`).
- NTILES=4 single-pass kernels correctly restricted to T=17..32 (T<=16 stays NTILES=2).
- Draft proposal uses fused tiled QKV/FFN paths; tap ingest batched across slots.

## Build

```
cd /home/andre/strata/wt/strata-glimmer-ora
ninja -C build-glimmer -j 2 strata-glimmer
```

## Direct engine benchmarks (no 1500 MHz cap, prompt 34 tokens, ctx 512k)

| config | tok/s/slot | agg tok/s | p95 step |
|---|---:|---:|---:|
| AR baseline (before optimizations, temp 0) | 25.66 | 102.64 | 40.47 ms |
| batch DFlash M=4, temp 0, C=4, 128 tok | 44.04 | 176.17 | 51.81 ms |
| batch DFlash M=4, temp 1 (ZE top_k=64/top_p=0.95), C=4, 128 tok | 56.50 | 226.02 | 50.96 ms |
| batch DFlash M=4, temp 1, C=3, 128 tok | 57.18 | 171.55 | 49.86 ms |
| batch DFlash M=4, temp 1, C=4, 64 tok (short) | 67.34 | 269.37 | 50.15 ms |
| batch DFlash M=4, temp 0, C=1, 16 tok | 57.44 | 57.44 | 47.11 ms |

Per-step profile (C=4 M=4, temp 0): avg draft 9.7 ms, target 39.4 ms, ingest 0.8 ms, ~2.4 tokens/step/slot.
Acceptance with ZE temp 1 is higher (~2.9 tokens/step/slot).

## Orchestrator benchmark (port 8080, clock cap 1500 MHz, prompt 175 tokens, temp 1, 128 tokens)

4 concurrent SSE sessions (`/tmp/opencode/bench_orq.py`):

| session | tok/s |
|---|---:|
| 1 | 43.88 |
| 2 | 45.19 |
| 3 | 42.33 |
| 4 | 43.07 |
| mean | 43.62 |
| aggregate | 174.47 |

Load time ~25.6 s; all 4 sessions completed with 128 generated tokens.

## Long-context sparse attention + grouped M=8 DFlash (2027-01-01)

Engine additions on top of commit `adbd751c1`:

- Paged FlashAttention-2 prefill for TP=2 single-slot chunks (`launch_flash_prefill_paged_gqa16_tc`), plus env
  `GLIMMER_NO_FLASH_PREFILL=1` fallback to the paged split-K kernel. Greedy output at 2k with flash prefill is
  32/32 identical to the split-K prefill.
- Adaptive sparse attention on the 13 global layers during paged decode:
  - q4_1 per-page (64 tokens) per-dim `(lo, hi)` bounds (`203 MiB/GPU` at 4x512k pool), written only for completed
    committed pages;
  - top-K prefill-free page scoring against the current query, fallback dense full-page list when context fits in the
    budget;
  - default budget 384 pages = 24,576 tokens (sink 4,096 + recent 8,192 + 192 historical pages); envs
    `GLIMMER_SPARSE`, `GLIMMER_SPARSE_TOKENS`, `GLIMMER_SPARSE_SINK_TOKENS`, `GLIMMER_SPARSE_RECENT_TOKENS`,
    `GLIMMER_SPARSE_ALPHA`, `GLIMMER_SPARSE_RAW`, `GLIMMER_SPARSE_MIN_TOKENS`;
  - selected-page multi-row TC split-K kernel reusing KV across speculative rows; model JSON sets
    `GLIMMER_SPARSE_MIN_TOKENS=24576`.
- Grouped multi-row attention for `M<=8` (`GLIMMER_DF_M=8`, `--draft-k 7`, two 4-row CTA groups per slot) and
  split K/V loaders across 128 threads in the paged/sparse kernels.
- Experimental lossless sampled speculation path `GLIMMER_SPEC_MODE=reject` (proposal sampling over DFlash candidates +
  rejection sampling on target top-k normalized probabilities, optional `GLIMMER_DRAFT_Q_TEMP`,
  `GLIMMER_DRAFT_Q_TOPK`, `GLIMMER_DRAFT_DOT_SCALE`). It is not the default; on 2k unique text M4 reject was
  172-187 tok/s direct (vs 162 ZE) and depends strongly on candidate score calibration.


### Sparse prefill (2027-01-01)

Global prefill chunks above `GLIMMER_SPARSE_MIN_TOKENS` now select pages with the same bounds/query selector
(query = last row of the 256-token chunk) and run the paged FlashAttention-2 prefill kernel over only the selected
64-token pages (`launch_flash_prefill_paged_sparse_gqa16_tc`, BN=64 = one page per tile). SWA layers stay dense.
Selection geometry is passed as scalars for prefill (no per-block scan of 256 rows).

| test | dense prefill | sparse prefill | output |
|---|---:|---:|---|
| 32k natural M4 temp0 64 tok | 64.14 s | 61.58 s | 64/64 greedy ids identical to dense-prefill baseline |
| 32k retrieval M4 temp0 16 tok | 62.80 s | 63.34 s | `739184`, 16/16 ids identical; 225.8 tok/s |
| 128k natural M4 temp0 64 tok | 326.50 s; dense target 55.8 ms; 232.1 tok/s | 270.44 s (-17.2% prefill); target 46.4 ms; 270.4 tok/s | **64/64 greedy ids identical** dense vs sparse |
| 64k natural M4 temp0 64 tok | 141.19 s; dense decode 49.15 ms; 258.0 tok/s | 141.45 s sparse decode 47.7 ms | **64/64 greedy ids identical** dense vs sparse |
| 512k natural M4 temp0 64 tok (511,680 prompt) | n/a | 1075.36 s | prefill sparse; **target 52.7 ms, draft 10.7 ms, agg 242.7 tok/s** (60.7/slot, p95 66.7 ms); 3 small shadow evictions (~222 MiB net) on dev0 |

### Direct engine results (no clock cap, C4, 4 slots)

| prompt / cfg | prefill | target | draft | agg tok/s | notes |
|---|---:|---:|---:|---:|---|
| 2k natural, M4, temp 0 | 4.0 s | 38.9 ms | 10.1 ms | 308.0 | sparse off, 32/32 ids vs dense |
| 32k natural, M4 sparse, temp 0, 64 tok | 62.7 s | 46.9 ms | 10.6 ms | 267.4 | dense run: 48.3 ms / 260.5 tok/s; **64/64 greedy ids identical** |
| 32k retrieval needle @9k, M4 sparse, temp 0 | 64.2 s | 45.4 ms | 10.3 ms | 210.4 (16 tok) | dense & sparse both answer `739184`, 16/16 ids identical |
| 64k natural, M4 sparse, temp 0, 64 tok | 141.5 s | 47.7 ms | 10.5 ms | 263.7 | sparse target flat vs 32k |
| 64k natural, M8 sparse, temp 1, 64 tok | 139.9 s | 65.3 ms | 16.5 ms | 374.0 | grouped M=8, full acceptance on this prompt |
| 128k natural, M4 sparse, temp 0, 64 tok | 270.4 s sparse prefill | 46.4 ms | 10.4 ms | 270.4 | sparse target ~46 ms at 128k; 64/64 ids vs dense |
| 64k unique uniq_65536, M4 reject sp=0, temp 1, 128 tok | 133.5 s sparse prefill | 48.2 ms | 10.8 ms | 205.2 | rejection sampling; 41 rounds |

The sparse kernel's `target` stays ~47 ms from 32k to 128k (dense grew linearly); outputs match dense on greedy
natural text at 32k (64/64) and needle retrieval at 32k (16/16). 128k was measured with M4 temp0 only; no 128k dense
comparison or 512k cold prefill was run.

### Orchestrator (port 8080, clock cap 1500 MHz verified, `/tmp/opencode/bench_orq_file.py`, temp 1 unless noted)

| prompt | prompt tokens | config | per-slot tok/s | aggregate tok/s |
|---|---:|---|---:|---:|
| short chat arxiv snippet | 2,131 | M8 ZE | 72.8-77.0 | **303.2** |
| repeated sentence, short | 1,782 | M8 ZE | 35.2-38.2 | 145.2 |
| prose/arxiv+cgu, long | 67,564 | M8 ZE sparse | 22.3-28.3 | 97.3 |
| prose/arxiv+cgu, long | 67,564 | **M4 reject** QT1.5 sparse (sparse prefill 165 s) | 26.6-37.8 | **127.9** |
| repeated sentence, 54,705 tok | 54,705 | M8 ZE dense (<65k threshold) | 24.6-27.5 | 104.1 |
| repeated abstract, long | 63,852 | M8 ZE dense (<65k threshold) | 20.1-21.5 | 83.0 |
| repeated abstract, long, temp 0 | 63,852 | M8 ZE dense (<65k threshold) | 19.9-24.3 | 90.7 |

**Blocker / not yet met:** direct engine hits **242.7 tok/s aggregate at 512k configured context (511,680 prompt,
temp 0, 4 slots)** with sparse prefill+decode, and sparse quality matches dense greedily at 32k/64k/128k (64/64 ids)
and retrieval at 32k (739184, 16/16). The orchestrator cap-1500 MHz long-chat case is still below target on arbitrary
long prompts (acceptance-limited, see table above; M4 rejection + sparse prefill raised 67.5k long-chat from 97 to
127.9 tok/s aggregate). Model JSON defaults to M4 rejection (QT1.5) + sparse min 24576 as the best long-context config;
short chat M8 ZE reached 303.2 tok/s aggregate under the same cap. The ~240 tok/s aggregate target at 512k is not demonstrated
on arbitrary long chat prompts or under the orchestrator cap. The throughput collapse at ~64k + long chat prompts is acceptance, not sparse attention: target/draft
step times stay ~47-65 ms and sparse target is flat, but DFlash only attends to its last 2,048-token draft KV window
while the target attends 24k selected history, so agreement collapses on long prose/chat outputs (e.g., ~2-3 tokens
committed per speculative round vs ~8 on short prompts). Rejection sampling with DFlash candidate scores did not fix
this (candidate scores are ranking scores, not calibrated draft probabilities; uniform/softmax mixtures were worse).
A 512k cold prefill was not run yet: measured prefill scaling is ~1.9 ms/token linear + quadratic global attention
(~32 min dense for 512k), which needs sparse prefill or draft-history compression (HiDraft-style) before 512k tests
are practical. Experimental `GLIMMER_DRAFT_SW_WIN=8192` hurt (draft trained with 2048 window).

## Notes / limits

- Greedy output for C=1 DFlash is identical to the no-DFlash baseline. With C=4 the target verify batch is T=16
  (vs T=4 without speculation), and T-dependent kernel/FP16-allreduce rounding can diverge from the T=4 greedy path
  after long runs (first difference observed at token 41 on the 34-token bench prompt), as expected for speculative
  batching; verification within the batch step is exact argmax.
- Long-context decode degrades with the current dense global attention kernel (C=1 M=4 temp 1: 64.9 tok/s at 512-token
  prompt, 43.8 tok/s at 2048; 4k prompt prefill ~8.8 s). Context capacity is 512k with lazy KV, but sparse/retrieval
  attention is still needed for ~60 tok/s at very long contexts.
- Raw shadow backups use ~4.4 GiB host RAM; evicting a shadow for lazy KV growth restores its raw IQ copy on GPU
  (slower fallback) and frees only the R4-minus-raw net bytes.
