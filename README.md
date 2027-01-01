# MUTRATTA

**An optimized Strata fork for Muse-Glimmer-1.5-30B-Ora-2.5bpw + DFlash-2 on two RTX 3060 12 GBs.**

MUTRATTA is a fork of [Strata](https://github.com/Niko1221/Strata) (MIT), based on upstream commit
`0ad1f3d24` (Strata v0.2.48) plus the Glimmer 25bpw engine work on branch `glimmer-ora-25bpw` and the
sm_86 kernel/allreduce optimizations on top.  Commit hashes in this repository differ from upstream's: here
that same commit, with identical files, is `2aeb01768`.  Strata's own README is kept as
[README.strata.md](README.strata.md); the detailed engine notes are in
[docs/MUSE_GLIMMER_ORA_25BPW.md](docs/MUSE_GLIMMER_ORA_25BPW.md).

The repo targets one setup:

- Model: `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
- Hardware: 2x RTX 3060 12 GB (sm_86), no P2P
- Serving profile: TP=2, 512,000-token context configured, 4 concurrent paged slots, global KV `q4_1`
  (lazy VMM), batched DFlash-2 M=4, exact rejection sampling calibrated at `QT=1.2`, `DOT=0`, and sparse
  global attention from 24,576 tokens
- Sampling: temperature 1, top_p 0.95, top_k 64, reasoning effort xhigh (the production model card)

## Highlights

- **The changes in MUTRATTA are optimizations to enable 4 concurrent sessions more efficiently on this
  2-GPU machine**, not a single-session speed rewrite.
- **Four simultaneous coding/prose sessions: 243.6 tok/s aggregate vs 54.4 tok/s for unmodified default
  Strata — a 4.48× aggregate gain** (256 tokens per session, temp 1, xhigh).
- Stock Strata's default 2-GPU build (`--parallel 1 --gpus 2 --tp 1`) **cannot run 4 slots**: its engine
  rejects `--parallel > 1` with `--gpus 2` (it requires `--gpus 1`), so the server serializes concurrent
  requests. Sessions 2-4 waited 3.7-17.6 s for the engine, and aggregate throughput stayed at ~54 tok/s.
  MUTRATTA starts all four slots together (TTFT 0.5-0.8 s) and keeps all four decoding concurrently.
- Quality: **KL 0.00022** (Strata -> MUTRATTA, top-1 97.7%) — effectively lossless on the same weights.
- Single-session coding/prose is roughly at parity (58.3 vs 57.5 tok/s, +1.4%; prose +9-11%, coding mixed);
  MUTRATTA's gain is concurrency and long-context throughput.

## Results

### 4 concurrent sessions: MUTRATTA vs stock Strata default

Four simultaneous requests (one per slot), 256 output tokens each, same four prompts, temp 1, xhigh.
MUTRATTA runs its production `--parallel 4` batched TP2 engine (`mutratta/bench/results/mutratta_4s.jsonl`,
2 reps per prompt); stock Strata is the unmodified upstream `0ad1f3d24` default 2-GPU config
(`--parallel 1 --gpus 2 --tp 1`, 1 rep, `strata_4s.jsonl`).  Aggregate is total decoded tokens over the
concurrent window; slot is mean per-request decode tok/s.

| engine | code | code_debug | prose_explain | prose_essay | all |
|---|---:|---:|---:|---:|---:|
| **MUTRATTA aggregate** | **236.2** | **305.9** | **210.7** | **221.8** | **243.6** |
| **MUTRATTA slot** | 63.2 | 83.2 | 58.5 | 58.6 | 65.9 |
| Strata default aggregate | 54.3 | 74.4 | 44.8 | 44.3 | 54.4 |
| Strata default slot | 55.1 | 76.0 | 45.3 | 44.8 | 55.3 |
| aggregate gain | +4.35x | +4.11x | +4.71x | +5.01x | **+4.48x** |

Stock Strata's default 2-GPU build **does not support 4 concurrent slots**: its engine refuses
`--parallel > 1` with `--gpus 2` (`Multi-request continuous batching (--parallel > 1) requires --gpus 1`),
so its OpenAI server serializes the four requests one at a time.  The stock rows above show that behaviour:
the 2nd-4th sessions wait 3.7-17.6 s for the engine (TTFT) and aggregate throughput stays near one session
(~54 tok/s), while MUTRATTA starts all four slots together (TTFT 0.5-0.8 s) and reaches **243.6 tok/s**
aggregate.  Stock was not modified for this test; the `--gpus 1 --parallel 4` path it advertises in code is
not the default 2-GPU setup and was not used.

### Single-session coding vs prose: MUTRATTA vs stock Strata

Same model files, same drafter, same prompts and sampling; one request at a time, streamed through
`/v1/chat/completions`.  Decode tok/s is timed on the client: `(completion_tokens - 1) / (last token - first
token)`, 256 output tokens per request, 2 seeds per prompt (`mutratta/bench/bench.py`).  Both servers ran
uncapped on this machine (the 1500 MHz clock lock is unavailable while NVML reports a driver/library version
mismatch).  Raw rows: `mutratta/bench/results/mutratta.jsonl` and `strata.jsonl`; summary:
`mutratta/bench/results/summary.md`.

| engine | code | code_debug | prose_explain | prose_essay | all |
|---|---:|---:|---:|---:|---:|
| **MUTRATTA** | **57.4 / 57.4** | 71.8 / 71.8 | **53.7 / 53.7** | **50.1 / 50.1** | **58.3 / 55.1** |
| Strata (upstream `0ad1f3d24`) | 54.4 / 54.4 | **81.3 / 81.3** | 49.3 / 49.3 | 45.0 / 45.0 | 57.5 / 50.4 |
| delta | +5.5% | -11.7% | +8.9% | +11.3% | +1.4% |

Each cell is mean / median tok/s.  On this single-session test MUTRATTA is clearly faster on prose (+9-11%) and
on the first coding prompt (+5.5%); the second coding prompt favoured stock Strata, which was running its
single-slot lookahead path (`suffix=1`) while the production MUTRATTA profile fixes `GLIMMER_SUFFIX=0` for the
4-slot batcher.  Overall the single-session averages are within noise of each other.  MUTRATTA's larger gain
is on its intended workload: **4 concurrent sessions** (see above).

### 4-session long-context profile

`coding_64k.ids` (60,214 tokens), temp=1, 4 slots, `--max-tokens 512`, production config:

| run | tokens/s aggregate | accept | target | draft | ingest | decode |
|---|---:|---:|---:|---:|---:|---:|
| best recorded (opt11) | **237.67** | 0.521 | 33.01 ms | 6.54 ms | 0.85 ms | 8.600 s / 210 steps |
| current build (opt13p) | 185.37 | 0.461 | 41.50 ms | 6.77 ms | 0.83 ms | 11.026 s / 222 steps |

The spread between the two rows is dominated by target time (33 vs 41.5 ms) while microbenchmark kernels and
memory bandwidth measure the same; see `docs/MUSE_GLIMMER_ORA_25BPW.md` for the full historical benchmark
table (including 242.7 tok/s at 511,680 tokens temp=0 and 264.45 tok/s at 128k greedy with 4 distinct slots).

### Quality: KL divergence

Teacher-forced scoring of exactly the same token ids through the engine's `--jobs` mode: 4 prompts (2 coding,
2 prose), 128 forced continuation tokens each = 512 scored positions, top-64 logits with full-vocabulary
log-sum-exp (`mutratta/bench/kl/`).  `KL(ref || arm)` is computed over the reference's top-20 tokens.

| direction | KL mean | median of prompts | top-1 | code KL / top-1 | prose KL / top-1 |
|---|---:|---:|---:|---:|---:|
| Strata -> MUTRATTA | **0.00022** | 0.00021 | 97.7% | 0.00014 / 98.8% | 0.00030 / 96.5% |
| MUTRATTA -> Strata | **0.00022** | 0.00016 | 97.7% | 0.00016 / 98.8% | 0.00029 / 96.5% |

The two engines read the same quantized weights, so this measures arithmetic distance, not quality against the
original model: MUTRATTA's optimizations are effectively lossless on this set (mean KL 2.2e-4, median 2.1e-4,
top-1 agreement 97.7%; the remaining prose disagreement is among near-tied tokens).  Raw files:
`mutratta/bench/results/kl/{mutratta,strata}/*.tf.bin` and `summary.txt`.  These prompts are short, so the
sparse long-context selector is not exercised here; sparse-vs-dense greedy checks (64/64 identical ids at
32k/64k/128k, needle retrieval identical) are documented in `docs/MUSE_GLIMMER_ORA_25BPW.md`.

## What was changed

MUTRATTA keeps Strata's model/loader/server structure.  Its changes are **optimizations to allow 4
concurrent sessions to run efficiently** on two RTX 3060s (plus the long-context paths those sessions need).
Concretely, in `engine/src/glimmer/`:

1. **2-GPU TP paged KV + sparse attention**: TP=2 with per-rank weights, lazy VMM global KV pages, per-slot
   KV rings, paged FlashAttention prefill (dense + sparse page selector), grouped multi-row sparse decode
   attention over `q4_1` pages (384-page budget, 24,576-token threshold).
2. **Batched DFlash-2 + exact rejection sampling**: M=4 block proposals (3 drafts + anchor per slot), batched
   tap ingest, host selector, calibrated sampled speculation (`GLIMMER_SPEC_MODE=reject`,
   `QT=1.2`, `DOT=0`), plus lookahead/suffix batching support.
3. **GPU-only TP allreduce**: FP16 partial exchange through a mapped pinned host ring (`k_tp_ar_gpu_f16_range`),
   with output-column split pipelining over `ar_stream` so allreduce of one slice overlaps the next kernel
   slice (both wo and down projections), plus auxiliary KV projection overlap.
4. **R4 tensor-core repack**: 700/700 IQ* matrices repacked into R4 TC tiles, shared target/draft LM head split
   across the two GPUs, raw IQ* copies reclaimed to host RAM for shadow eviction.
5. **sm_86 kernel tuning**: R4/Q4K tiled TC paths for T=4..16/32, `__ldcs` streaming weight loads, launch
   bounds (`minBlocks=9`), heterogeneous pair kernels, fused FFN gate/up+SwiGLU+Q8 down, Q5K split-K for small
   N, BF16 split-K `sk=4`, Q4K intra 4x2 for ingest `df_fc`, and draft TP2 FFN sharding with replicated
   attention/conv caches.

Every optimization toggle is documented in `docs/MUSE_GLIMMER_ORA_25BPW.md` and defaults are the measured
production profile.

## Build

```bash
cmake -S engine/src/glimmer -B build-glimmer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GLIMMER_AVX2=OFF -DCMAKE_CUDA_ARCHITECTURES=86
ninja -C build-glimmer -j 2 strata-glimmer
```

## Config, orchestrator and opencode2

Write the run config for your machine first:

```bash
python3 mutratta/make_config.py --models /path/to/Muse-Glimmer-1.5-30B-Ora-GGUF
```

That creates `muse-glimmer-ora-25bpw-512k.json` in the repo root, with your own paths (git ignores it).
[`muse-glimmer-ora-25bpw-512k.example.json`](muse-glimmer-ora-25bpw-512k.example.json) shows the production
values.  The config is registered in the local orchestrator as
`Muse-Glimmer-1.5-30B (Ora-2.5bpw 512K)` (port 18125, `served_name` `muse-glimmer-1.5-30b-ora-25bpw`) and in
the opencode2 local provider under the same model key.  The config sets the production environment:
`GLIMMER_SPEC_MODE=reject`, `GLIMMER_BATCH_DFLASH=1`, `GLIMMER_DF_M=4`, `GLIMMER_AR_FP16=1`,
`GLIMMER_SUFFIX=0`, `GLIMMER_SPARSE_MIN_TOKENS=24576`, `GLIMMER_DRAFT_Q_TEMP=1.2`,
`GLIMMER_DRAFT_DOT_SCALE=0`.

Start the server directly:

```bash
python3 terminal/serve/server.py --engine strata \
  --config muse-glimmer-ora-25bpw-512k.json \
  --host 127.0.0.1 --port 18125 --no-api-key --fit-max-tokens
```

The stock Strata baseline uses the same GGUF, drafter, context and KV with `--parallel 1 --gpus 2 --tp 1`
([`stock-strata.example.json`](mutratta/bench/stock-strata.example.json)).  Build it in a separate worktree from
upstream `0ad1f3d24`, which is `2aeb01768` here, and write its config:

```bash
git worktree add --detach ../mutratta-stock 2aeb01768
cmake -S ../mutratta-stock/engine/src/glimmer -B ../mutratta-stock/build-glimmer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GLIMMER_AVX2=OFF -DCMAKE_CUDA_ARCHITECTURES=86
ninja -C ../mutratta-stock/build-glimmer -j 2 strata-glimmer
python3 mutratta/make_config.py --mode stock --models /path/to/Muse-Glimmer-1.5-30B-Ora-GGUF \
  --out mutratta/bench/stock-strata.json
```

## Benchmarks

See [mutratta/bench/README.md](mutratta/bench/README.md) for the exact commands and raw results.  Short
version:

```bash
python3 mutratta/bench/bench.py http://127.0.0.1:18125 --label MUTRATTA \
  --model muse-glimmer-1.5-30b-ora-25bpw --reps 2 --max 256 \
  --out mutratta/bench/results/mutratta.jsonl
python3 mutratta/bench/summarize.py MUTRATTA=mutratta/bench/results/mutratta.jsonl \
  Strata=mutratta/bench/results/strata.jsonl
```

## Hardware / environment

- 2x NVIDIA GeForce RTX 3060 12 GB (sm_86, no P2P, host-memory allreduce path)
- Intel Xeon E5-2680 v4 (14 cores / 28 threads), 31 GB DDR4, NVMe
- CUDA 12.2 (`/usr/local/cuda-12.2`), g++/CMake/Ninja, Python 3.10+
- Clock measurements here are uncapped because `nvidia-smi`/NVML is currently unavailable on this host
  (driver/library version mismatch); the earlier long-context tables in `docs/MUSE_GLIMMER_ORA_25BPW.md`
  note where 1500 MHz was verified and active.
