"""
labeling/merge_labels.py
========================
Join Gemini's labels back onto the original document TEXTS, producing the final
training file.

INPUTS
    --sample data/sample.jsonl   {"id","text","source",...}
    --labels data/labels.jsonl   {"id","label"}

OUTPUT
    --out    data/labeled.jsonl  {"id","text","label","source"}

VALIDATION (done automatically)
    * drop malformed / incomplete lines
    * drop labels whose id is not in the sample (warn)
    * warn about sampled docs that got NO label
    * report class balance (overall and per source)

Run:
    python -m labeling.merge_labels \
        --sample data/sample.jsonl \
        --labels data/labels.jsonl \
        --out data/labeled.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from src import labels as L
from src.data_utils import iter_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser(description="Merge LLM labels with document texts.")
    ap.add_argument("--sample", default="data/sample.jsonl")
    ap.add_argument("--labels", default="data/labels.jsonl")
    ap.add_argument("--out", default="data/labeled.jsonl")
    args = ap.parse_args()

    # --- load docs (id -> record) -----------------------------------------
    docs = {}
    for rec in iter_jsonl(args.sample):
        if "id" in rec and "text" in rec:
            docs[str(rec["id"])] = rec

    # --- load labels (id -> label), validating as we go -------------------
    label_by_id = {}
    bad_label = 0
    unknown_id = 0
    for rec in iter_jsonl(args.labels):
        rid = rec.get("id")
        label = rec.get("label")
        if rid is None or not L.is_valid_label(label):
            bad_label += 1
            continue
        rid = str(rid)
        if rid not in docs:
            unknown_id += 1
            continue
        label_by_id[rid] = label

    # --- build the merged training records --------------------------------
    merged = []
    for rid, label in label_by_id.items():
        d = docs[rid]
        merged.append({
            "id": rid,
            "text": d["text"],
            "label": label,
            "source": d.get("source", "unknown"),
        })

    n = write_jsonl(args.out, merged)

    # --- report -----------------------------------------------------------
    unlabeled = len(docs) - len(label_by_id)
    print(f"Merged {n} labeled docs -> {args.out}")
    if bad_label:
        print(f"   dropped {bad_label} malformed/invalid label lines")
    if unknown_id:
        print(f"   dropped {unknown_id} labels whose id was not in the sample")
    if unlabeled:
        print(f"   WARNING: {unlabeled} sampled docs got NO label "
              f"(re-run label_with_gemini to fill them in)")

    overall = Counter(m["label"] for m in merged)
    print("\nClass balance (overall):")
    for cls in L.LABELS:
        print(f"   {cls:8s}: {overall.get(cls, 0)}")

    per_source = defaultdict(Counter)
    for m in merged:
        per_source[m["source"]][m["label"]] += 1
    print("\nClass balance (per source):")
    for src, counter in per_source.items():
        parts = ", ".join(f"{cls}={counter.get(cls, 0)}" for cls in L.LABELS)
        print(f"   {src:10s}: {parts}")

    # A gentle nudge: a quality filter needs enough reject examples, and enough
    # of them should be spam, or the classifier will not learn fluent spam.
    if overall.get("reject", 0) < 50:
        print("\n   NOTE: fewer than 50 'reject' examples. Consider sampling more "
              "spam (raise --spam-ratio) and labeling another batch.")


if __name__ == "__main__":
    main()
