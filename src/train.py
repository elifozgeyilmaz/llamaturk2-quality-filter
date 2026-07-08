"""
train.py
========
Train a fastText SUPERVISED quality classifier.

All the knobs (learning rate, epochs, n-grams, dimensions, ...) live in a YAML
config file (configs/train.yaml) so you can experiment without editing code.

WHY THESE SETTINGS FOR TURKISH
------------------------------
Turkish is agglutinative: one root word takes many suffixes
(ev, evde, evler, evlerimizden ...). If fastText only looked at whole words, it
would treat all of those as unrelated. So we turn ON CHARACTER N-GRAMS via
`minn` and `maxn` (e.g. 3–6). This lets the model recognise shared sub-word
pieces and generalise across Turkish morphology — the single most important
setting here. (Plain supervised fastText does NOT use sub-words unless you set
minn/maxn > 0.)

Run:
    python -m src.train --config configs/train.yaml
"""

from __future__ import annotations

import argparse
import os

import yaml

import fasttext


def load_config(path: str) -> dict:
    with open(path, "rt", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def train(config_path: str) -> None:
    cfg = load_config(config_path)

    ft_dir = cfg["paths"]["ft_dir"]
    train_file = os.path.join(ft_dir, "train.txt")
    model_path = cfg["paths"]["model"]

    if not os.path.exists(train_file):
        raise SystemExit(
            f"Training file not found: {train_file}\n"
            f"Did you run prepare_fasttext first?\n"
            f"    python -m src.prepare_fasttext --input {cfg['paths']['labeled']} "
            f"--outdir {ft_dir}"
        )

    ft = cfg["fasttext"]
    print("Training fastText with settings:")
    for k, v in ft.items():
        print(f"   {k:12s}: {v}")

    # ---- the actual training call ----------------------------------------
    # fastText reads train.txt (one "__label__x  text" per line) and learns.
    # On a laptop or a CPU node this takes seconds-to-minutes, no GPU needed.
    model = fasttext.train_supervised(
        input=train_file,
        lr=ft.get("lr", 0.5),
        epoch=ft.get("epoch", 25),
        wordNgrams=ft.get("wordNgrams", 2),
        dim=ft.get("dim", 100),
        minCount=ft.get("minCount", 1),
        minn=ft.get("minn", 3),          # <-- character n-grams (Turkish morphology)
        maxn=ft.get("maxn", 6),          # <--
        loss=ft.get("loss", "softmax"),
        bucket=ft.get("bucket", 200000),
        thread=ft.get("thread", 4),
    )

    # ---- save the model ---------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    model.save_model(model_path)
    print(f"\nSaved model -> {model_path}")

    # ---- quick built-in check (full metrics come from evaluate.py) -------
    valid_file = os.path.join(ft_dir, "valid.txt")
    if os.path.exists(valid_file):
        n, p_at_1, r_at_1 = model.test(valid_file)
        print(f"\nQuick check on {n} validation docs: "
              f"precision@1={p_at_1:.3f} recall@1={r_at_1:.3f}")
        print("For the metrics that actually matter (keep-precision, "
              "reject-recall, confusion matrix) run:")
        print(f"    python -m src.evaluate --config {config_path}")


def main():
    ap = argparse.ArgumentParser(description="Train a fastText quality classifier.")
    ap.add_argument("--config", default="configs/train.yaml")
    args = ap.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
