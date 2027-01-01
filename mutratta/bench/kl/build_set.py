#!/usr/bin/env python3
"""Build the teacher-forced KLD set (Muse-Glimmer token ids) from the benchmark prompts.

    python3 mutratta/bench/kl/build_set.py --out mutratta/bench/kl/set.json --tf 128

Each item holds prompt_ids (chat template rendered and tokenized) and cont_ids (a fixed 128-token forced
continuation).  Both engines score the exact same ids through the engine's --jobs teacher-forcing mode.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

CONT = {
    "code": """```python
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class _Entry(Generic[V]):
    value: V
    expires_at: float | None


class TTLCache(Generic[K, V]):
    def __init__(self, capacity: int, ttl: float | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._data: OrderedDict[K, _Entry[V]] = OrderedDict()
        self._lock = threading.RLock()

    def _expired(self, entry: _Entry[V], now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def get(self, key: K, default: V | None = None) -> V | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return default
            now = self.clock()
            if self._expired(entry, now):
                del self._data[key]
                return default
            self._data.move_to_end(key)
            return entry.value

    def put(self, key: K, value: V) -> None:
        with self._lock:
            now = self.clock()
            expires = None if self.ttl is None else now + self.ttl
            self._data[key] = _Entry(value, expires)
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def purge(self) -> int:
        with self._lock:
            now = self.clock()
            dead = [k for k, e in self._data.items() if self._expired(e, now)]
            for k in dead:
                del self._data[k]
            return len(dead)
```""",
    "code_debug": """The mutable default argument `default={}` is created once when the function is defined, so every call that does not pass `parts` reuses the same dictionary and counts leak between unrelated calls.  Create a fresh dictionary inside the function or use `None` as the sentinel:

```python
def merge_counts(parts, default=None):
    result = {} if default is None else dict(default)
    for part in parts:
        for k, v in part.items():
            result[k] = result.get(k, 0) + v
    return result
```

The crash in `group_by_key` happens when an item is missing the key or the key function returns `None`: `dict.setdefault` accepts `None` as a key, but a later lookup or a caller expecting a list can fail.  If the contract says items without a key should be skipped, guard it explicitly:

```python
def group_by_key(items, key):
    out = {}
    for item in items:
        k = key(item)
        if k is None:
            continue
        out.setdefault(k, []).append(item)
    return out
```

Also avoid mutating the caller's default dictionary unless that side effect is documented.""",
    "prose_explain": """Speculative decoding adds work on top of the baseline token-by-token loop, so its benefit depends on how cheaply the extra draft tokens can be checked and how often they are accepted.  A consumer GPU has a relatively narrow memory interface, and during decode the weights of the model must be streamed from VRAM for every step.  That makes the decode loop memory-bandwidth bound: adding a second small draft model costs additional memory traffic, while verifying several candidate tokens in one target forward pass reuses each loaded weight across more rows.

The L2 cache matters because both the draft model and the target model read the same activation buffers, KV cache pages, and small projection weights repeatedly.  When the two workloads run through separate streams on the same GPU, they compete for L2 capacity and bandwidth; if the working set exceeds L2, every extra kernel launch shows up as DRAM traffic.  Keeping the draft window small, using cache-friendly tiled kernels, and avoiding copies between host and device therefore translates directly into more tokens per second.  The exact gain is a product of acceptance rate, extra tokens per verification step, and the cost of the all-reduce and attention work needed to verify the batch.""",
    "prose_essay": """Local large-language-model inference feels compute-heavy, but at decode time it is usually limited by memory bandwidth.  Generating one token requires reading essentially every weight of the network once, because each token depends on the previous one and there is little opportunity to reuse a weight across independent sequences.  A 30-billion-parameter model stored at two and a half bits per weight still occupies several gigabytes, so a GPU with a few hundred gigabytes per second of memory bandwidth can only stream the model a few dozen times per second.  The arithmetic units spend most of their time waiting for those weight tiles to arrive.

Raw FLOPs become the bottleneck mainly during prefill, when hundreds or thousands of prompt tokens are processed together and each weight load feeds many multiply-accumulate operations.  Long-context attention adds another bandwidth pressure through the KV cache, especially when every layer must scan a large history.  Quantizing weights reduces bytes per parameter, speculative decoding amortizes a weight read across several verified tokens, and caching or sharding the KV state keeps the active working set inside VRAM.  Understanding which phase is bandwidth bound therefore matters more than quoting peak TFLOPS when tuning a local inference engine.""",
}


def load_tokenizer(model_dir: Path):
    sys.path.insert(0, str(REPO / "terminal" / "tools"))
    sys.path.insert(0, str(REPO / "terminal"))
    import strata_tokenizer as ST

    tp = model_dir / "tokenizer"
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m for m in (tp / "merges.txt").read_text(encoding="utf-8").split("\n") if m]
    types = json.loads((tp / "token_type.json").read_text())
    try:
        tcfg = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
    except OSError:
        tcfg = {}
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(HERE.parents[2] / "models" / "Muse-Glimmer-1.5-30B-Ora-GGUF"))
    ap.add_argument("--prompts", default=str(HERE.parent / "prompts.json"))
    ap.add_argument("--out", default=str(HERE / "set.json"))
    ap.add_argument("--tf", type=int, default=128)
    a = ap.parse_args()

    model_dir = Path(a.models)
    tok = load_tokenizer(model_dir)
    sys.path.insert(0, str(REPO / "terminal"))
    from serve.frontend import ChatTemplate
    tpl = ChatTemplate(model_dir / "tokenizer" / "chat_template.jinja")
    prompts = json.loads(Path(a.prompts).read_text())["short"]

    items = []
    for name in ("code", "code_debug", "prose_explain", "prose_essay"):
        text = tpl.render([{"role": "user", "content": prompts[name]}], add_generation_prompt=True,
                          reasoning_effort="xhigh")
        prompt_ids = tok.encode(text, parse_special=True)
        cont_ids = tok.encode(CONT[name], parse_special=False)
        if len(cont_ids) < a.tf:
            raise SystemExit(f"{name}: continuation has only {len(cont_ids)} tokens, need {a.tf}")
        items.append({
            "id": name,
            "kind": "code" if name.startswith("code") else "prose",
            "prompt_ids": prompt_ids,
            "cont_ids": cont_ids[:a.tf],
        })
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"note": "fixed Muse-Glimmer prompts and forced continuations for teacher-forced KLD",
                               "tf": a.tf, "items": items}, indent=1) + "\n")
    print(f"wrote {out}: {len(items)} items x {a.tf} tokens; prompt lengths {[len(i['prompt_ids']) for i in items]}")


if __name__ == "__main__":
    main()
