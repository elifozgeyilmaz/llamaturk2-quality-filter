"""
labeling/sample_for_labeling.py
===============================
Draw a DIVERSE sample of raw documents from your corpora, to send to the LLM
(Gemini) for labeling.

TWO IMPORTANT IDEAS
-------------------
1) BALANCE ACROSS SOURCES
   You are using two corpora (HPLT and FineWeb). We draw roughly the same number
   of docs from each so the model sees both. (Change with --source-balance.)

2) OVER-SAMPLE SPAM
   A random sample of a mostly-clean corpus contains almost no spam, so the
   classifier would never learn to catch fluent Turkish spam. We therefore make
   sure a chunk of the sample (default 40%) is "spam-like" according to the
   heuristic in cheap_filters.spam_signal_score. The LLM still makes the real
   keep/reject decision — the heuristic only decides what we SHOW it.

We use "reservoir sampling" so we can sample fairly from very large files
without loading them into memory.

Run:
    python -m labeling.sample_for_labeling \
        --source hplt    /path/to/hplt/       \
        --source fineweb /path/to/fineweb/     \
        --n 1500 --spam-ratio 0.4 \
        --out data/sample.jsonl
"""

from __future__ import annotations

import argparse
import glob
import os
import random

import yaml

from src.data_utils import read_docs, write_jsonl
from src.cheap_filters import spam_signal_score, looks_suspicious


# file extensions we know how to read
_CORPUS_GLOBS = ["*.jsonl", "*.jsonl.zst", "*.zst", "*.jsonl.gz", "*.gz", "*.parquet"]


def _expand_paths(path: str):
    """If `path` is a directory, return all corpus files inside it; else [path]."""
    if os.path.isdir(path):
        files = []
        for pattern in _CORPUS_GLOBS:
            files.extend(glob.glob(os.path.join(path, "**", pattern), recursive=True))
        return sorted(set(files))
    return [path]


class Reservoir:
    """Classic reservoir sampler: keep a uniform random sample of size `k`
    from a stream whose length we do not know in advance."""

    def __init__(self, k: int, rng: random.Random):
        self.k = k
        self.rng = rng
        self.items = []
        self.seen = 0

    def offer(self, item):
        self.seen += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randint(0, self.seen - 1)
            if j < self.k:
                self.items[j] = item


def sample_source(paths, source, fields, target, spam_ratio, rng, max_scan):
    """
    Sample `target` docs from one source, of which ~spam_ratio are spam-like.

    We keep two reservoirs: one of suspicious docs, one of normal docs, then mix.
    """
    want_spam = int(round(target * spam_ratio))
    want_normal = target - want_spam

    # Reservoirs are a bit bigger than needed so the final mix has slack.
    spam_pool = Reservoir(k=max(want_spam * 2, want_spam + 10), rng=rng)
    normal_pool = Reservoir(k=max(want_normal * 2, want_normal + 10), rng=rng)

    scanned = 0
    for path in paths:
        for doc in read_docs(path, source=source, fields=fields):
            scanned += 1
            score = spam_signal_score(doc["text"])
            doc["spam_signal"] = round(score, 3)
            if looks_suspicious(doc["text"]):
                spam_pool.offer(doc)
            else:
                normal_pool.offer(doc)

            if max_scan and scanned >= max_scan:
                break
        if max_scan and scanned >= max_scan:
            break

    # Compose the final sample for this source.
    rng.shuffle(spam_pool.items)
    rng.shuffle(normal_pool.items)

    chosen = []
    chosen += spam_pool.items[:want_spam]
    chosen += normal_pool.items[:want_normal]

    # If one pool was too small, top up from the other so we still hit `target`.
    if len(chosen) < target:
        leftover = spam_pool.items[want_spam:] + normal_pool.items[want_normal:]
        rng.shuffle(leftover)
        chosen += leftover[: (target - len(chosen))]

    rng.shuffle(chosen)
    got_spam = sum(1 for d in chosen if looks_suspicious(d["text"]))
    print(f"[{source}] scanned {scanned} docs -> chose {len(chosen)} "
          f"({got_spam} spam-like, {len(chosen) - got_spam} normal)")
    return chosen[:target]


def main():
    ap = argparse.ArgumentParser(description="Sample raw docs for LLM labeling.")
    ap.add_argument("--source", nargs=2, action="append", metavar=("NAME", "PATH"),
                    required=True,
                    help="corpus name + file-or-directory. Repeat for each source, "
                         "e.g. --source hplt /data/hplt --source fineweb /data/fineweb")
    ap.add_argument("--n", type=int, default=1500, help="total docs to sample (default 1500)")
    ap.add_argument("--spam-ratio", type=float, default=0.4,
                    help="fraction of the sample that should be spam-like (default 0.4)")
    ap.add_argument("--out", default="data/sample.jsonl", help="output sample JSONL")
    ap.add_argument("--sources-config", default="configs/sources.yaml",
                    help="YAML with per-source field names")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-scan-per-source", type=int, default=200000,
                    help="stop scanning a source after this many docs (for huge corpora). "
                         "0 = read everything. Note: capping biases toward the start of files.")
    args = ap.parse_args()

    # per-source field names (text/id/url)
    fields_by_source = {}
    if os.path.exists(args.sources_config):
        with open(args.sources_config, "rt", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        for name, spec in (cfg.get("sources") or {}).items():
            fields_by_source[name] = spec

    rng = random.Random(args.seed)
    sources = args.source
    per_source_target = max(1, args.n // len(sources))

    all_docs = []
    for name, path in sources:
        paths = _expand_paths(path)
        if not paths:
            print(f"[{name}] WARNING: no files found at {path}")
            continue
        docs = sample_source(
            paths=paths,
            source=name,
            fields=fields_by_source.get(name),
            target=per_source_target,
            spam_ratio=args.spam_ratio,
            rng=rng,
            max_scan=(args.max_scan_per_source or None),
        )
        all_docs.extend(docs)

    rng.shuffle(all_docs)

    # Write only the fields the labeler needs. We keep 'source' and 'spam_signal'
    # for later analysis, but the LLM will only be shown id + text.
    out_records = [
        {"id": d["id"], "text": d["text"], "source": d["source"],
         "spam_signal": d.get("spam_signal", 0.0)}
        for d in all_docs
    ]
    n = write_jsonl(args.out, out_records)
    print(f"\nWrote {n} sampled docs -> {args.out}")
    print("Next: label them with labeling/label_with_gemini.py")


if __name__ == "__main__":
    main()
