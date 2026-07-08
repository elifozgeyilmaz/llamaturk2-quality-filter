"""
predict_shard.py
================
Score ONE shard file with the trained model.

A "shard" is just one piece of your big corpus (e.g. fineweb_00.parquet or
hplt_00.jsonl.zst). The SLURM array job runs this script once per shard, in
parallel, so a huge corpus gets scored quickly.

INPUT : a raw corpus file (jsonl / jsonl.zst / parquet) with text (+ id, url).
OUTPUT: a JSONL file, one line per document:
    {"id": "...", "p_keep": 0.98, "p_reject": 0.02, "decision": "keep",
     "reason": "", "source": "fineweb", "url": "..."}

DECISION RULE
-------------
By default we KEEP a document when p_keep > keep_threshold (default 0.5).
Raise the threshold to be STRICTER (keep fewer, cleaner docs); lower it to keep
more. See the README section "How to tune the decision threshold".

Optionally we first run the light cheap_filters pre-filter: if a doc is
obviously broken (too short, mojibake, ...), we reject it immediately with a
reason and skip the model. Turn this off with --no-cheap-filters.

Run (one shard):
    python -m src.predict_shard \
        --model models/quality_ft.bin \
        --input /path/to/fineweb_00.parquet \
        --output preds/fineweb_00.pred.jsonl \
        --source fineweb \
        --keep-threshold 0.5
"""

from __future__ import annotations

import argparse

import fasttext

from src import labels as L
from src.data_utils import read_docs, write_jsonl, clean_text_for_fasttext
from src.cheap_filters import cheap_filter


def _predict_probs(model, text: str) -> dict:
    """Return {'keep': p, 'reject': p, ...} for every class, from fastText."""
    # k=-1 asks fastText for the probability of EVERY label, not just the top one.
    pred_labels, probs = model.predict(text, k=-1)
    out = {L.from_fasttext_label(lbl): float(p) for lbl, p in zip(pred_labels, probs)}
    # Make sure every known class has a value (defensive).
    for cls in L.LABELS:
        out.setdefault(cls, 0.0)
    return out


def score_shard(model_path, input_path, output_path, source,
                keep_threshold, apply_cheap_filters):
    model = fasttext.load_model(model_path)

    def generate():
        for doc in read_docs(input_path, source=source):
            text = clean_text_for_fasttext(doc["text"])

            # --- optional light pre-filter --------------------------------
            if apply_cheap_filters:
                verdict = cheap_filter(doc["text"])
                if not verdict["passes"]:
                    # obviously broken -> reject without bothering the model
                    yield {
                        "id": doc["id"],
                        "p_keep": 0.0,
                        "p_reject": 1.0,
                        "decision": "reject",
                        "reason": f"cheap_filter:{verdict['reason']}",
                        "source": doc["source"],
                        "url": doc.get("url", ""),
                    }
                    continue

            if not text:
                continue

            # --- model score ----------------------------------------------
            probs = _predict_probs(model, text)
            p_keep = probs.get("keep", 0.0)
            p_reject = probs.get("reject", 0.0)

            # --- decision -------------------------------------------------
            decision = "keep" if p_keep > keep_threshold else "reject"

            yield {
                "id": doc["id"],
                "p_keep": round(p_keep, 4),
                "p_reject": round(p_reject, 4),
                "decision": decision,
                "reason": "",
                "source": doc["source"],
                "url": doc.get("url", ""),
            }

    n = write_jsonl(output_path, generate())
    print(f"Scored {n} documents from {input_path}")
    print(f"   -> {output_path}")


def main():
    ap = argparse.ArgumentParser(description="Score one corpus shard with the classifier.")
    ap.add_argument("--model", required=True, help="path to trained model .bin")
    ap.add_argument("--input", required=True, help="one shard file (jsonl/jsonl.zst/parquet)")
    ap.add_argument("--output", required=True, help="output predictions .jsonl")
    ap.add_argument("--source", default="unknown", help="corpus name, e.g. hplt or fineweb")
    ap.add_argument("--keep-threshold", type=float, default=0.5,
                    help="keep a doc if p_keep > this (default 0.5; raise to be stricter)")
    ap.add_argument("--no-cheap-filters", action="store_true",
                    help="skip the light rule-based pre-filter")
    args = ap.parse_args()

    score_shard(
        model_path=args.model,
        input_path=args.input,
        output_path=args.output,
        source=args.source,
        keep_threshold=args.keep_threshold,
        apply_cheap_filters=not args.no_cheap_filters,
    )


if __name__ == "__main__":
    main()
