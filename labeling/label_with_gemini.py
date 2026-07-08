"""
labeling/label_with_gemini.py
=============================
Send the sampled documents to Gemini and get back keep/reject labels.

IMPORTANT — WHERE TO RUN THIS
-----------------------------
This script needs INTERNET (it calls the Gemini API). TRUBA COMPUTE NODES HAVE
NO INTERNET, so run this on the TRUBA LOGIN node or on your own laptop — NOT
inside a SLURM job. Labeling is a one-off prep step, not part of the cluster
pipeline.

SETUP
-----
    pip install google-generativeai
    export GEMINI_API_KEY="your-key-here"

WHAT IT DOES
------------
* reads data/sample.jsonl  (id, text, ...)
* reads labeling/RUBRIC.md  (the instructions the model must follow)
* sends the docs in small BATCHES (default 20) so each prompt stays manageable
* asks Gemini to return STRICT JSONL: {"id": "...", "label": "keep"|"reject"}
* validates every line, keeps only known labels
* writes data/labels.jsonl
* RESUMES: if data/labels.jsonl already has some ids, they are skipped, so you
  can stop and restart safely.

Run:
    python -m labeling.label_with_gemini \
        --sample data/sample.jsonl \
        --rubric labeling/RUBRIC.md \
        --out data/labels.jsonl \
        --model gemini-2.5-flash \
        --batch-size 20
"""

from __future__ import annotations

import argparse
import json
import os
import time

from src import labels as L
from src.data_utils import iter_jsonl


# How many characters of each document to send. Very long docs waste tokens and
# the beginning is usually enough to judge quality.
MAX_DOC_CHARS = 2000


def load_done_ids(out_path: str):
    """Ids already labeled (for resume)."""
    done = set()
    if os.path.exists(out_path):
        for rec in iter_jsonl(out_path):
            if "id" in rec:
                done.add(str(rec["id"]))
    return done


def build_prompt(rubric_text: str, batch):
    """Combine the rubric with a batch of docs into one prompt string."""
    lines = [rubric_text.strip(), "", "=" * 40,
             "Aşağıdaki belgeleri etiketle. SADECE JSONL döndür, "
             "her satır: {\"id\": \"...\", \"label\": \"keep\"|\"reject\"}",
             "Başka hiçbir şey yazma (açıklama, markdown, ``` yok).", ""]
    for d in batch:
        text = (d.get("text") or "")[:MAX_DOC_CHARS].replace("\n", " ")
        lines.append(f'--- id: {d["id"]} ---')
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def parse_response(text: str):
    """Extract {id, label} pairs from the model's reply.

    Tolerant: ignores stray prose / code fences, reads any line that is a JSON
    object with 'id' and a valid 'label'.
    """
    results = {}
    for line in text.splitlines():
        line = line.strip().strip("`")
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = obj.get("id")
        label = obj.get("label")
        if rid is not None and L.is_valid_label(label):
            results[str(rid)] = label
    return results


def call_gemini(model, prompt: str, max_retries: int = 4):
    """Call Gemini with simple exponential-backoff retries."""
    delay = 2.0
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = model.generate_content(prompt)
            return resp.text or ""
        except Exception as e:  # network / rate-limit / transient errors
            last_err = e
            print(f"   Gemini call failed (attempt {attempt}/{max_retries}): {e}")
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Gemini failed after {max_retries} attempts: {last_err}")


def main():
    ap = argparse.ArgumentParser(description="Label sampled docs with Gemini.")
    ap.add_argument("--sample", default="data/sample.jsonl")
    ap.add_argument("--rubric", default="labeling/RUBRIC.md")
    ap.add_argument("--out", default="data/labels.jsonl")
    ap.add_argument("--model", default="gemini-2.5-flash",
                    help="Gemini model id (change if you have access to another).")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="seconds to wait between batches (be gentle on rate limits)")
    args = ap.parse_args()

    # --- Gemini client (imported here so the rest of the repo runs without it) ---
    try:
        import google.generativeai as genai
    except ImportError:
        raise SystemExit(
            "google-generativeai is not installed.\n"
            "Run:  pip install google-generativeai"
        )
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Set your API key first:  export GEMINI_API_KEY=...")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(args.model)

    with open(args.rubric, "rt", encoding="utf-8") as fh:
        rubric_text = fh.read()

    done_ids = load_done_ids(args.out)
    if done_ids:
        print(f"Resuming: {len(done_ids)} docs already labeled, will skip them.")

    # gather docs still needing a label
    todo = [d for d in iter_jsonl(args.sample) if str(d["id"]) not in done_ids]
    print(f"{len(todo)} docs to label with model '{args.model}'.")

    # append mode so resume keeps earlier labels
    written = 0
    with open(args.out, "a", encoding="utf-8") as out_fh:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            prompt = build_prompt(rubric_text, batch)
            reply = call_gemini(model, prompt)
            labels = parse_response(reply)

            for d in batch:
                rid = str(d["id"])
                if rid in labels:
                    out_fh.write(json.dumps({"id": rid, "label": labels[rid]},
                                            ensure_ascii=False) + "\n")
                    written += 1
                else:
                    # Model didn't return this id -> warn; it can be re-run later.
                    print(f"   WARNING: no label returned for id={rid}")
            out_fh.flush()
            print(f"   batch {start // args.batch_size + 1}: "
                  f"{len(labels)}/{len(batch)} labeled (total written {written})")
            time.sleep(args.sleep)

    print(f"\nDone. Wrote {written} new labels -> {args.out}")
    print("Next: merge them with labeling/merge_labels.py")


if __name__ == "__main__":
    main()
