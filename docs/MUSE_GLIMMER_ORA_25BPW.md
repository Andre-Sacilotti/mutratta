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
