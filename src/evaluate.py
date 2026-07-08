"""
evaluate.py
===========
Measure how good the trained model is, on the held-out VALIDATION documents
(the ones prepare_fasttext set aside and train.py never saw).

We compute the standard metrics (accuracy, per-class precision/recall/F1, macro
F1, confusion matrix) WITHOUT scikit-learn, so there is one less dependency to
install on the offline cluster and so you can read exactly how each number is
made.

THE TWO NUMBERS THAT MATTER MOST FOR A QUALITY FILTER
-----------------------------------------------------
1) keep-precision
   "Of all the documents the model decided to KEEP, what fraction were truly
   good?"  This is the CLEANLINESS of your final corpus. If keep-precision is
   low, garbage is leaking into your pretraining data. You usually want this
   HIGH, even at the cost of throwing away some good docs.

2) reject-recall (especially on the SPAM subset)
   "Of all the truly bad documents, what fraction did the model catch?"  And
   more specifically, of the *spam-like* bad docs (escort/betting/SEO), how many
   did we catch? This tells you how much fluent spam is still slipping through.
   Rule filters already miss this spam, so this number is the whole point of the
   classifier.

There is a trade-off between the two: being stricter raises reject-recall but can
lower keep-precision (you start throwing away good docs). Tune the decision
threshold in predict_shard.py to move along this trade-off.

Run:
    python -m src.evaluate --config configs/train.yaml
"""

from __future__ import annotations

import argparse
import os

import yaml
import fasttext

from src import labels as L
from src.cheap_filters import looks_suspicious


def load_config(path: str) -> dict:
    with open(path, "rt", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_ft_file(path: str):
    """Read a fastText-format file back into (label, text) pairs."""
    rows = []
    with open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            # line looks like: "__label__keep some text here"
            parts = line.split(" ", 1)
            ft_label = parts[0]
            text = parts[1] if len(parts) > 1 else ""
            rows.append((L.from_fasttext_label(ft_label), text))
    return rows


def evaluate(config_path: str) -> None:
    cfg = load_config(config_path)
    model_path = cfg["paths"]["model"]
    valid_file = os.path.join(cfg["paths"]["ft_dir"], "valid.txt")

    if not os.path.exists(model_path):
        raise SystemExit(f"Model not found: {model_path}. Run src.train first.")
    if not os.path.exists(valid_file):
        raise SystemExit(f"Validation file not found: {valid_file}. Run src.prepare_fasttext first.")

    model = fasttext.load_model(model_path)
    rows = read_ft_file(valid_file)
    if not rows:
        raise SystemExit("Validation file is empty.")

    # --- run the model on every validation doc ----------------------------
    y_true = []
    y_pred = []
    spam_flags = []  # is this doc spam-like (by heuristic)?
    for true_label, text in rows:
        pred_labels, _probs = model.predict(text, k=1)
        pred_label = L.from_fasttext_label(pred_labels[0])
        y_true.append(true_label)
        y_pred.append(pred_label)
        spam_flags.append(looks_suspicious(text))

    n = len(y_true)

    # --- confusion counts per class ---------------------------------------
    # For each class c: TP, FP, FN. (rows = true, cols = predicted)
    classes = L.LABELS
    confusion = {t: {p: 0 for p in classes} for t in classes}
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1

    def precision_recall_f1(cls):
        tp = confusion[cls][cls]
        fp = sum(confusion[t][cls] for t in classes if t != cls)
        fn = sum(confusion[cls][p] for p in classes if p != cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return prec, rec, f1

    # --- accuracy + macro F1 ----------------------------------------------
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / n

    per_class = {cls: precision_recall_f1(cls) for cls in classes}
    macro_f1 = sum(f1 for (_, _, f1) in per_class.values()) / len(classes)

    # --- the two headline numbers -----------------------------------------
    # keep-precision = precision of the "keep" class = cleanliness of kept docs
    keep_precision = per_class["keep"][0] if "keep" in per_class else float("nan")
    # reject-recall (overall)
    reject_recall = per_class["reject"][1] if "reject" in per_class else float("nan")

    # reject-recall on the SPAM subset: among docs that look spammy AND are truly
    # reject, how many did we catch?
    spam_true_reject = 0
    spam_caught = 0
    for t, p, is_spam in zip(y_true, y_pred, spam_flags):
        if is_spam and t == "reject":
            spam_true_reject += 1
            if p == "reject":
                spam_caught += 1
    spam_reject_recall = (spam_caught / spam_true_reject) if spam_true_reject else float("nan")

    # ======================================================================
    # PRINT REPORT
    # ======================================================================
    print("=" * 60)
    print(f"Evaluated on {n} held-out validation documents")
    print("=" * 60)
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Macro F1 : {macro_f1:.3f}")
    print()
    print(f"{'class':10s} {'precision':>10s} {'recall':>10s} {'f1':>10s}")
    for cls in classes:
        prec, rec, f1 = per_class[cls]
        print(f"{cls:10s} {prec:>10.3f} {rec:>10.3f} {f1:>10.3f}")

    print("\nConfusion matrix (rows = TRUE, cols = PREDICTED):")
    header = " " * 12 + "".join(f"{c:>10s}" for c in classes)
    print(header)
    for t in classes:
        row = f"{t:>12s}" + "".join(f"{confusion[t][p]:>10d}" for p in classes)
        print(row)

    print("\n" + "-" * 60)
    print("HEADLINE NUMBERS (read the comments in this file):")
    print(f"  keep-precision            : {keep_precision:.3f}   "
          f"(cleanliness of the kept corpus — higher = less garbage kept)")
    print(f"  reject-recall (overall)   : {reject_recall:.3f}   "
          f"(share of all bad docs caught)")
    if spam_true_reject:
        print(f"  reject-recall (SPAM only) : {spam_reject_recall:.3f}   "
              f"(share of fluent-spam docs caught; n={spam_true_reject})")
    else:
        print("  reject-recall (SPAM only) : n/a   "
              "(no spam-like reject docs in this validation split — "
              "add more spam to your labeled set)")
    print("-" * 60)


def main():
    ap = argparse.ArgumentParser(description="Evaluate the fastText quality classifier.")
    ap.add_argument("--config", default="configs/train.yaml")
    args = ap.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
