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
cd mutratta   # the repository root
cmake -S engine/src/glimmer -B build-glimmer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GLIMMER_AVX2=OFF -DCMAKE_CUDA_ARCHITECTURES=86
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
| prose/arxiv+cgu, long | 67,564 | M4 reject QT1.5 DOT1.0 sparse | 26.6-37.8 | 127.9 |
| prose/arxiv+cgu, long | 67,564 | **M4 reject QT1.2 DOT0** sparse (sparse prefill ~173 s) | 27.6-36.5 | **130.6** |
| repeated sentence, 54,705 tok | 54,705 | M8 ZE dense (<65k threshold) | 24.6-27.5 | 104.1 |
| repeated abstract, long | 63,852 | M8 ZE dense (<65k threshold) | 20.1-21.5 | 83.0 |
| repeated abstract, long, temp 0 | 63,852 | M8 ZE dense (<65k threshold) | 19.9-24.3 | 90.7 |

### HiDraft archive/staging experiment (opt-in, negative result)

Implemented HiDraft-style draft history on top of the batched paged path (`GLIMMER_HIDRAFT=1`, off by default):

- prefill captures target taps for all chunks and projects sampled positions (every 16 tokens) through the draft
  FC/layers into a host archive of 256-token pages (`DraftArchive`, 20,480 B/sample FP16 across 5 layers, COW share
  on prefix reuse);
- after each target verify step the target sparse selected pages pick up to 256 older archived rows (`stage_rows`,
  refresh every 32 positions via `GLIMMER_HIDRAFT_REFRESH`), upload them to GPU stage buffers;
- `k_dflash_gqa4_splitk_tc` processes one extra 32-row stage tile per split-K slice (split across 8 splits), so the
  draft attends to its 2,048-token local ring plus staged evidence. Knobs: `GLIMMER_HIDRAFT_ROWS`,
  `GLIMMER_HIDRAFT_REFRESH`, `GLIMMER_HIDRAFT_MODE` (0 all selected pages, 1 historical only, 2 no sink, 3 recent only),
  plus `GLIMMER_BENCH_SEEDS=1` for 4 independent bench trajectories.

Validation:
- 32k natural M4 temp0 greedy with HiDraft: prefill 61.9 s, decode target 44.2 ms, **64/64 greedy ids identical**
  dense baseline, 252.2 tok/s aggregate -> archive/stage path is functionally exact under target verification.
- 32k long-chat prompt (`orq_long32k`, temp 1, M4 reject, 4 independent seeds per row, clock uncapped):

| config | tokens/step | accept | agg tok/s |
|---|---:|---:|---:|
| baseline QT1.5 DOT1.0 | 6.68 | 27.5% | 113.1 |
| DOT0 QT1.5 | 6.60 | 28.3% | 118.4 |
| HiDraft r256 refresh32 mode0 DOT0 | 6.51 | 24.8% | 107.9 |
| HiDraft r256 refresh32 mode1 (hist) DOT0 | 6.35 | 25.1% | 104.4 |
| HiDraft r64 refresh32 mode0 DOT0 | 6.51 | 25.4% | 113.0 |

Conclusion: staging historical rows consistently lowered acceptance on this prompt (as did simply widening the draft
window to 2,304/2,560/8,192 earlier); the DFlash draft was trained with a 2,048-token SWA and extra keys dilute its
softmax. Keep the implementation opt-in/experimental; it is not enabled in the model JSON.

### Rejection sampling calibration and step profile

- `GLIMMER_DRAFT_DOT_SCALE=0` removes the selector ranking dot from proposal logits (using raw DFlash LM-head scores
  for the top-16 proposal q); `GLIMMER_DRAFT_Q_TEMP=1.2` is a compromise between hard and easy prompt temperatures.
  2k prompt, 3 seeds each: orq_tail2k avg aggregate 176.2 -> **195.9 tok/s** (QT1.5 DOT0; QT1.2 DOT0 187.3);
  uniq_tail2k 262.2 -> **268.4 tok/s** (QT1.2 DOT0; QT1.5 DOT0 258.2).
- Full 67,564-token prompt direct, 4 independent seeds: DOT0 QT1.2 **134.6 tok/s** (prefill 132.4 s, tokens/step
  8.91, accept 47.8%, target 54.4 ms, draft 10.4 ms) vs old DOT1 QT1.5 122.8 tok/s (tokens/step 7.94, accept 46.4%).
- Clock cap check on direct 64k unique M4 reject: uncapped 205.2 tok/s (target 48.2 ms) vs cap 1500 MHz **201.5 tok/s**
  (target 49.2 ms, draft 10.9 ms): the 1500 MHz cap costs only ~1.8% here, so the long-chat gap is draft acceptance,
  not the clock cap.
- Prompt content dominates acceptance on the same short window: orq_tail2k accept 44.4% vs uniq_tail2k 81.7%;
  full long-chat direct 47.8%, truncated 32k mid-document 28%. M8 reject on the hard 32k prompt is much worse than M4
  reject (86.4 vs 134.2 tok/s, accept 12.7%); M4 stays the best width.

### 4 distinct sessions at 128k, clock cap 1500 MHz

- `/tmp/opencode/branch4_128k.ids`: 4 prompts of 131,072 tokens sharing a 131,008-token prefix with four distinct
  64-token natural tails (prefix sharing; slots 1-3 prefill only the tail), temp 0 greedy, M4 reject QT1.2 DOT0,
  sparse prefill/decode, GPU clock locked at 1500 MHz during the run (verified via nvidia-smi, reset afterwards).
- Result: prefill 277.44 s, decode 0.953 s, 252 committed tokens -> **264.45 tok/s aggregate** (66.11 tok/s/slot),
  target 47.05 ms, draft 10.79 ms, ingest 0.94 ms, accept 100%, `identical_to_slot0=NO` (4 distinct outputs).
- This shows >240 tok/s aggregate at 128k with 4 distinct sessions under the 1500 MHz cap when draft acceptance is
  high (greedy natural continuation). Open-ended temp-1 chat at 67.5k with the same code/config remains
  acceptance-limited at **130.6 tok/s** on the orchestrator.

**Status / blocker:** sparse prefill+decode reaches ~240+ tok/s aggregate directly at 512k configured context
(511,680 prompt, temp 0, 4 slots: 242.7 tok/s, target 52.7 ms), and sparse quality matches dense greedy at
32k/64k/128k (64/64 ids) and retrieval at 32k (`739184`, 16/16). M4 rejection sampling improved long-context temp1
(64k unique direct: 205.2 tok/s vs M8 ZE 149.4; M8 reject 179.8), and sparse prefill cut 128k prefill from
326.5 s to 270.4 s. Under the orchestrator cap 1500 MHz at long chat (67,564 tokens) the best config is now
**130.6 tok/s aggregate** (M4 reject QT1.2 DOT0 + sparse prefill; vs 127.9 previous, 97.3 M8 ZE), still far from the
~240 goal. With M=4 the hard ceiling is 4 tokens/step/slot: reaching 240 tok/s at ~60 ms/step needs ~85-90% draft
acceptance, while hard chat prompts are at 28-48%. Remaining blocker is draft quality/acceptance on open-ended long
chat, not the clock cap or sparse context (dense vs sparse 128k is 64/64 identical; HiDraft staging and window
extension both degrade acceptance).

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


## MUTRATTA repository and head-to-head validation (2027-01-01)

This engine now lives in its own repository (`mutratta`, fork of upstream Strata at `0ad1f3d24` plus the
`glimmer-ora-25bpw` commits and the sm_86 optimizations committed in `main`).  The canonical config is
`muse-glimmer-ora-25bpw-512k.json` on the repo root, generated by `mutratta/make_config.py` (git ignores it; the
production values are in `muse-glimmer-ora-25bpw-512k.example.json`).

### Single-session coding/prose vs stock Strata

Stock Strata = upstream `0ad1f3d24` built from source with the same GGUF, drafter and context, running its
single-slot TP2 path (`--parallel 1 --gpus 2 --tp 1`, `suffix=1`).  MUTRATTA = production config
(`--parallel 4`, batched DFlash M4 rejection, sparse threshold 24,576).  Both servers ran uncapped on this host
(NVML unavailable); 4 prompts x 256 output tokens x 2 seeds, temp 1, top_p 0.95, top_k 64, xhigh:

| prompt | MUTRATTA decode tok/s | Strata decode tok/s | delta |
|---|---:|---:|---:|
| code | 57.4 | 54.4 | +5.5% |
| code_debug | 71.8 | 81.3 | -11.7% |
| prose_explain | 53.7 | 49.3 | +8.9% |
| prose_essay | 50.1 | 45.0 | +11.3% |
| all | 58.3 | 57.5 | +1.4% |

Raw rows: `mutratta/bench/results/{mutratta,strata}.jsonl`; summary in
`mutratta/bench/results/summary.md`.  The single-session profile is close to stock; MUTRATTA's target workload
is 4 concurrent slots (see the 4-slot tables above; latest `coding_64k.ids` max512 run: 185.37 tok/s aggregate,
best recorded 237.67 tok/s).

### KL divergence

Same 4 prompts, 128 forced continuation tokens each (512 positions), teacher-forced with the engine `--jobs`
mode (top-64 logits + full-vocab LSE), compared over the reference's top-20 tokens:

| direction | KL mean | median of prompts | top-1 | code KL / top-1 | prose KL / top-1 |
|---|---:|---:|---:|---:|---:|
| Strata -> MUTRATTA | 0.00022 | 0.00021 | 97.7% | 0.00014 / 98.8% | 0.00030 / 96.5% |
| MUTRATTA -> Strata | 0.00022 | 0.00016 | 97.7% | 0.00016 / 98.8% | 0.00029 / 96.5% |

This is effectively lossless on these weights (mean KL 2.2e-4).  The set uses short prompts, so the sparse
selector is off; sparse-vs-dense greedy checks above cover the long-context path.  Raw outputs:
`mutratta/bench/results/kl/summary.txt` and `mutratta/bench/results/kl/{mutratta,strata}/*.tf.bin`.


### Four concurrent sessions (2027-01-01, coding/prose prompts, 256 tok)

Using `mutratta/bench/bench_concurrent.py` on the same four prompts (code, code_debug, prose_explain,
prose_essay), temp 1, xhigh, 256 output tokens per session, 4 simultaneous requests:

| engine (4 clients) | code | code_debug | prose_explain | prose_essay | all |
|---|---:|---:|---:|---:|---:|
| MUTRATTA aggregate tok/s (2 reps) | 236.2 | 305.9 | 210.7 | 221.8 | **243.6** |
| MUTRATTA per-slot tok/s | 63.2 | 83.2 | 58.5 | 58.6 | 65.9 |
| Stock Strata `0ad1f3d24` default aggregate | 54.3 | 74.4 | 44.8 | 44.3 | 54.4 |
| Stock Strata default per-slot | 55.1 | 76.0 | 45.3 | 44.8 | 55.3 |

Stock upstream 0ad1f3d24 rejects `--parallel > 1` together with `--gpus 2` ("Multi-request continuous
batching (--parallel > 1) requires --gpus 1"), so its default 2-GPU server serialized the four requests
(queue waits/TTFT 3.7-17.6 s for sessions 2-4) and stayed around single-session aggregate throughput (~54
tok/s).  MUTRATTA's production 4-slot TP2 batcher runs all four concurrently (TTFT 0.5-0.8 s), a **4.48x
aggregate gain** on this test, with per-slot speed also slightly higher (65.9 vs 55.3 tok/s mean).  Stock
was not modified; raw rows: `mutratta/bench/results/{mutratta_4s,strata_4s}.jsonl`.
