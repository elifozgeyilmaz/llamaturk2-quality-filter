"""
prepare_fasttext.py
===================
Turn labeled JSONL  ->  the two text files fastText needs.

INPUT  (labeled.jsonl, one JSON object per line):
    {"id": "doc_1", "text": "Türkiye ekonomisi ...", "label": "keep"}
    {"id": "doc_2", "text": "Ankara escort vip ...",  "label": "reject"}

OUTPUT (fastText "supervised" format, one document per line):
    __label__keep Türkiye ekonomisi ...
    __label__reject Ankara escort vip ...

We also split the data into a TRAIN part and a VALIDATION part so that
evaluate.py can measure the model on documents it never saw during training.

Run:
    python -m src.prepare_fasttext --input data/labeled.jsonl --outdir data/ft \
        --valid-ratio 0.1 --seed 42
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter

from src import labels as L
from src.data_utils import iter_jsonl, clean_text_for_fasttext


def _write_ft_file(path: str, rows) -> None:
    """Write rows of (label, text) to a fastText-format file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for label, text in rows:
            fh.write(f"{L.to_fasttext_label(label)} {text}\n")


def prepare(input_path: str, outdir: str, valid_ratio: float, seed: int) -> None:
    # --- 1) read + validate every labeled record ---------------------------
    good_rows = []          # list of (label, cleaned_text)
    skipped_bad_label = 0
    skipped_empty = 0

    for rec in iter_jsonl(input_path):
        label = rec.get("label")
        text = rec.get("text", "")

        if not L.is_valid_label(label):
            skipped_bad_label += 1
            continue

        cleaned = clean_text_for_fasttext(text)
        if not cleaned:
            skipped_empty += 1
            continue

        good_rows.append((label, cleaned))

    if not good_rows:
        raise SystemExit(
            f"No usable labeled rows found in {input_path}. "
            f"(bad labels: {skipped_bad_label}, empty text: {skipped_empty})"
        )

    # --- 2) report class balance ------------------------------------------
    balance = Counter(label for label, _ in good_rows)
    print("Class balance in labeled data:")
    for cls in L.LABELS:
        print(f"   {cls:8s}: {balance.get(cls, 0)}")
    if skipped_bad_label or skipped_empty:
        print(f"   (skipped {skipped_bad_label} bad-label, {skipped_empty} empty-text rows)")

    # A quick sanity warning: fastText struggles if a class is tiny.
    for cls in L.LABELS:
        if balance.get(cls, 0) < 20:
            print(f"   WARNING: class '{cls}' has very few examples "
                  f"({balance.get(cls, 0)}). Consider labeling more.")

    # --- 3) shuffle + split into train / valid ----------------------------
    rng = random.Random(seed)   # fixed seed -> same split every run (reproducible)
    rng.shuffle(good_rows)

    n_valid = max(1, int(len(good_rows) * valid_ratio))
    valid_rows = good_rows[:n_valid]
    train_rows = good_rows[n_valid:]

    train_path = os.path.join(outdir, "train.txt")
    valid_path = os.path.join(outdir, "valid.txt")
    _write_ft_file(train_path, train_rows)
    _write_ft_file(valid_path, valid_rows)

    print(f"\nWrote {len(train_rows)} train / {len(valid_rows)} valid documents:")
    print(f"   train -> {train_path}")
    print(f"   valid -> {valid_path}")


def main():
    ap = argparse.ArgumentParser(description="Convert labeled JSONL to fastText format.")
    ap.add_argument("--input", required=True, help="labeled JSONL: {id,text,label}")
    ap.add_argument("--outdir", default="data/ft", help="where to write train.txt/valid.txt")
    ap.add_argument("--valid-ratio", type=float, default=0.1,
                    help="fraction of data held out for validation (default 0.1)")
    ap.add_argument("--seed", type=int, default=42, help="random seed for the split")
    args = ap.parse_args()
    prepare(args.input, args.outdir, args.valid_ratio, args.seed)


if __name__ == "__main__":
    main()
