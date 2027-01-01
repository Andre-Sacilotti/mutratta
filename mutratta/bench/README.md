# MUTRATTA benchmarks

Scripts and raw results behind the tables in the top-level [README](../../README.md).  They talk to any
OpenAI-compatible server, so the same harness measures MUTRATTA and the stock Strata build of the same model.

| file | what it does |
|---|---|
| `prompts.json` | four short coding/prose prompts (code, code_debug, prose_explain, prose_essay) |
| `bench.py` | streaming decode/prefill speed of one session (`/v1/chat/completions`), temp 1 / top_p 0.95 / top_k 64 |
| `bench_concurrent.py` | N simultaneous sessions (default 4): mean slot tok/s, aggregate tok/s over the concurrent window, queue/TTFT behaviour |
| `summarize.py` | markdown summary (mean / median per kind) from `bench.py` JSONL files |
| `stock-strata.example.json` | run config for the stock upstream Strata binary (upstream `0ad1f3d24`, `2aeb01768` in this repository) on the same GGUF/drafter |
| `kl/build_set.py` | builds `kl/set.json`: 4 prompts, 128 forced continuation tokens each, rendered with the model chat template |
| `kl/score_engine.py` | runs one engine config in `--jobs` teacher-forcing mode and writes its top-64 log-probabilities (`*.tf.bin`) |
| `kl/kl_table.py` | KL(reference ‖ arm) and top-1 agreement over the reference's top-20 tokens |
| `results/` | raw `bench.py` JSONL files, `mutratta_4s.jsonl` / `strata_4s.jsonl` four-session runs, and KL outputs |

## Commands used

Write both run configs with `mutratta/make_config.py` (see the main README), then start one server at a time on port
18125 (MUTRATTA) or 18126 (stock Strata):

```bash
python3 terminal/serve/server.py --engine strata \
  --config muse-glimmer-ora-25bpw-512k.json --host 127.0.0.1 --port 18125 --no-api-key --fit-max-tokens
python3 terminal/serve/server.py --engine strata \
  --config mutratta/bench/stock-strata.json --host 127.0.0.1 --port 18126 --no-api-key --fit-max-tokens
```

Speed:

```bash
python3 mutratta/bench/bench.py http://127.0.0.1:18125 --label MUTRATTA \
  --model muse-glimmer-1.5-30b-ora-25bpw --reps 2 --max 256 --out mutratta/bench/results/mutratta.jsonl
python3 mutratta/bench/bench.py http://127.0.0.1:18126 --label Strata \
  --model muse-glimmer-1.5-30b-ora-25bpw-stock --reps 2 --max 256 --out mutratta/bench/results/strata.jsonl
python3 mutratta/bench/summarize.py MUTRATTA=mutratta/bench/results/mutratta.jsonl Strata=mutratta/bench/results/strata.jsonl
```

Four concurrent sessions (same production config on MUTRATTA; stock Strata default `--parallel 1 --gpus 2 --tp 1` serializes the requests because its engine only enables `--parallel > 1` with `--gpus 1`):

```bash
python3 mutratta/bench/bench_concurrent.py http://127.0.0.1:18125 --label MUTRATTA \
  --model muse-glimmer-1.5-30b-ora-25bpw --sessions 4 --reps 2 --max 256 --warmup \
  --out mutratta/bench/results/mutratta_4s.jsonl
python3 mutratta/bench/bench_concurrent.py http://127.0.0.1:18126 --label Strata-default \
  --model muse-glimmer-1.5-30b-ora-25bpw-stock --sessions 4 --reps 1 --max 256 \
  --out mutratta/bench/results/strata_4s.jsonl
```

Teacher-forced KL divergence (`--jobs` mode; each engine loads the same model and scores exactly the same ids):

```bash
python3 mutratta/bench/kl/build_set.py --out mutratta/bench/kl/set.json --tf 128
python3 mutratta/bench/kl/score_engine.py --config muse-glimmer-ora-25bpw-512k.json \
  --set mutratta/bench/kl/set.json --out-dir mutratta/bench/results/kl/mutratta --name mutratta
python3 mutratta/bench/kl/score_engine.py --config mutratta/bench/stock-strata.json \
  --set mutratta/bench/kl/set.json --out-dir mutratta/bench/results/kl/strata --name strata
python3 mutratta/bench/kl/kl_table.py --set mutratta/bench/kl/set.json \
  --ref mutratta/bench/results/kl/strata --ref-name Strata \
  --arm mutratta/bench/results/kl/mutratta --arm-name MUTRATTA
```

The `--jobs` files hold, for each position, the top-64 token ids and raw logits plus the full-vocabulary
log-sum-exp (`P, K, ids[P*K], logits[P*K], lse[P]`).  `kl_table.py` uses `logprob = logit - lse` and compares over
the reference's top-20 tokens, flooring tokens absent from the arm's top-64 at its lowest listed log-probability.
