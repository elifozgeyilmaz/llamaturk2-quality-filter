# Turkish Web-Corpus Quality Filter (fastText)

A lightweight, CPU-only document quality classifier for a Turkish pretraining
corpus (project **llamaturk2**). It labels each document:

- **`keep`** — clean, useful Turkish text for the corpus
- **`reject`** — garbage / spam / unwanted text

It is built with **fastText** (not a transformer) on purpose: it runs on CPU,
trains in minutes, needs no GPU, and is ideal for a first classifier and for
TRUBA CPU partitions.

> The pipeline is deliberately structured so a **3rd class `maybe`** can be added
> later by editing one line in `src/labels.py` — no rewrite. See the "Later"
> section at the end.

---

## 1. What this does and the overall flow

Upstream **rule-based filters already remove obvious garbage** (broken encoding,
empty pages, etc.). This classifier is the *next* stage: it catches **"fluent but
unwanted" text** — especially grammatically clean Turkish spam (escort ads,
betting/casino, SEO junk) that rule filters miss precisely *because* it reads
well.

The end-to-end flow:

```
   raw corpus (HPLT + FineWeb)
          │
          ▼
 1. SAMPLE a diverse set (oversampling spam)        labeling/sample_for_labeling.py
          │
          ▼
 2. LABEL it with an LLM (Gemini)                    labeling/label_with_gemini.py
          │   → {"id","label"}
          ▼
 3. MERGE labels back onto texts                     labeling/merge_labels.py
          │   → data/labeled.jsonl {"id","text","label"}
          ▼
 4. PREPARE fastText format + train/valid split      src/prepare_fasttext.py
          │
          ▼
 5. TRAIN fastText  →  EVALUATE                       src/train.py, src/evaluate.py
          │   (keep-precision, reject-recall)
          ▼
 6. SCORE all corpus shards (SLURM array)            src/predict_shard.py
          │   → per-doc p_keep / decision
          ▼
   keep the clean docs for pretraining
```

Because HPLT and FineWeb use different field names / file formats, a single small
**reader** (`src/data_utils.py`) normalises every document to one shape
`{"id","text","url","source"}`. Everything after that is source-agnostic — one
pipeline, not two.

---

## 2. Data format

Everything is **JSONL** (one JSON object per line).

Raw corpus documents (input to sampling / prediction) — field names come from
`configs/sources.yaml`; both HPLT and FineWeb use `text`/`id`/`url`:

```json
{"id": "doc_1", "text": "Türkiye ekonomisi üzerine bir yazı...", "url": "http://..."}
```

Labeled training documents (after merge):

```json
{"id": "doc_1", "text": "Türkiye ekonomisi üzerine temiz bir makale...", "label": "keep"}
{"id": "doc_2", "text": "Ankara escort vip bayan görüşme 05xx...",        "label": "reject"}
```

Supported input file formats (auto-detected by extension):
`.jsonl`, `.jsonl.zst` (HPLT), `.jsonl.gz`, `.parquet` (FineWeb).

---

## 3. TRUBA setup

### 3.1 Create the environment (LOGIN node — it has internet)

Compute nodes on TRUBA have **no internet**, so install everything once on the
login node into a venv that jobs reuse:

```bash
# on the LOGIN node
bash scripts/setup_env.sh          # creates the venv + installs requirements.txt
```

Edit `VENV_PATH` at the top of `scripts/setup_env.sh` first, and uncomment the
correct `module load python/...` line (find it with `module avail python`).

### 3.2 Fill in the SLURM placeholders

The SLURM scripts (`scripts/slurm_train.sh`, `scripts/slurm_predict_array.sh`)
have `CHANGE_ME_*` placeholders for account, partition, QOS, time, memory, CPUs,
and paths. Discover the real values on TRUBA with:

```bash
sacctmgr show assoc user=$USER format=account,partition,qos   # account / qos
sinfo -s                                                       # partitions (pick a CPU one)
module avail python                                            # python module name
echo $SCRATCH                                                  # scratch path
```

Then set, in both SLURM scripts:
`--account`, `--partition` (a CPU partition), `--qos`, `--time`, `--mem`,
`--cpus-per-task`, and the `PROJECT_DIR` / `VENV_PATH` variables.

---

## 4. The LLM-labeling workflow (step by step)

You have no labeled data yet, so you create some with Gemini.

**Step 1 — Sample raw docs (oversampling spam).** Run on the login node:

```bash
python -m labeling.sample_for_labeling \
    --source hplt    /path/to/hplt/     \
    --source fineweb /path/to/fineweb/  \
    --n 1500 --spam-ratio 0.4 \
    --out data/sample.jsonl
```

Draws ~1500 docs, balanced ~50/50 across the two sources, with ~40% spam-like
docs (so fluent spam is well represented). Each `--source NAME PATH` can be a
single file or a directory.

**Step 2 — Label with Gemini.** Needs internet + an API key (login node/laptop,
**not** a compute node):

```bash
pip install google-generativeai       # if not already in the venv
export GEMINI_API_KEY="your-key"
python -m labeling.label_with_gemini \
    --sample data/sample.jsonl \
    --rubric labeling/RUBRIC.md \
    --out data/labels.jsonl \
    --model gemini-2.5-flash --batch-size 20
```

This sends `labeling/RUBRIC.md` + batches of docs to Gemini and writes strict
`{"id","label"}` lines to `data/labels.jsonl`. It **resumes** if interrupted
(already-labeled ids are skipped). Read `labeling/RUBRIC.md` first — it is the
exact instruction the LLM follows, with Turkish keep/reject examples.

**Step 3 — Merge labels back onto texts:**

```bash
python -m labeling.merge_labels \
    --sample data/sample.jsonl \
    --labels data/labels.jsonl \
    --out data/labeled.jsonl
```

Produces `data/labeled.jsonl` (`{"id","text","label","source"}`), dropping
malformed lines, warning about missing ids, and printing class balance overall
and per source.

> **Prefer to paste into the Gemini web UI instead of the API?** You can: open
> `labeling/RUBRIC.md`, paste it plus a chunk of docs from `data/sample.jsonl`,
> save the model's JSONL reply as `data/labels.jsonl`, then run Step 3. The API
> script just automates this.

---

## 5. Train, evaluate, and read the numbers

You can smoke-test the whole thing right now with the bundled demo data before
you have any real labels:

```bash
# quick local smoke test using the tiny demo file
python -m src.prepare_fasttext --input data/sample_train.jsonl --outdir data/ft
python -m src.train    --config configs/train.yaml
python -m src.evaluate --config configs/train.yaml
```

With your real data, point `paths.labeled` in `configs/train.yaml` at
`data/labeled.jsonl` (the default) and run the same three commands — or just
submit the SLURM job which does all three:

```bash
sbatch scripts/slurm_train.sh
```

### Reading the evaluation

`evaluate.py` prints accuracy, macro F1, per-class precision/recall/F1, a
confusion matrix, and two **headline numbers**:

- **keep-precision** — of the docs the model decided to *keep*, what fraction
  were truly good. This is **how clean your kept corpus is**. Want it HIGH — low
  keep-precision means garbage is leaking into pretraining data.
- **reject-recall (on the spam subset)** — of the truly bad *spam-like* docs, how
  many the model *caught*. This is **how much fluent spam you're stopping** — the
  whole reason this classifier exists.

There is a trade-off: being stricter raises reject-recall but can lower
keep-precision. You move along that trade-off with the decision threshold (§7).

---

## 6. Scoring shards

### One shard (locally or interactively)

```bash
python -m src.predict_shard \
    --model models/quality_ft.bin \
    --input /path/to/fineweb_00.parquet \
    --output preds/fineweb_00.pred.jsonl \
    --source fineweb --keep-threshold 0.5
```

Output, one line per doc:

```json
{"id":"...","p_keep":0.98,"p_reject":0.02,"decision":"keep","reason":"","source":"fineweb","url":"..."}
```

Keep the clean docs later with a one-liner, e.g.:

```bash
# keep only decision == "keep"
python -c "import json,sys;[print(l,end='') for l in open('preds/fineweb_00.pred.jsonl') if json.loads(l)['decision']=='keep']" > keep_ids_00.jsonl
```

### Many shards (SLURM array — the real run)

1. List your shards, one path per line:

   ```bash
   ls /path/to/corpus/*.parquet /path/to/corpus/*.jsonl.zst > shards.txt
   ```

2. Submit an array job with one task per line (score 10 at a time here):

   ```bash
   sbatch --array=1-$(wc -l < shards.txt)%10 scripts/slurm_predict_array.sh shards.txt fineweb
   ```

   Each task reads its shard from line `$SLURM_ARRAY_TASK_ID` of `shards.txt` and
   writes `preds/<shardname>.pred.jsonl`. The `%10` limits how many run at once —
   useful for **hundreds of shards** so you don't flood the queue.

---

## 7. Tuning the decision threshold

The decision is simply: **keep if `p_keep > keep_threshold`** (default `0.5`).

- **Raise it** (e.g. `0.7`, `0.8`) → stricter → keeps fewer, cleaner docs →
  higher keep-precision, lower keep-recall (you throw away more good docs too).
- **Lower it** (e.g. `0.4`) → more permissive → keeps more, catches less spam.

Set it per run without retraining:

```bash
python -m src.predict_shard ... --keep-threshold 0.75
# or for the SLURM array:
KEEP_THRESHOLD=0.75 sbatch --array=1-N scripts/slurm_predict_array.sh shards.txt fineweb
```

A good workflow: look at keep-precision / reject-recall from `evaluate.py`, pick
the threshold that gives the corpus cleanliness you want, then use it for scoring.

---

## 8. Later: active learning (not implemented yet)

Once the first model runs, you can make it better cheaply:

1. Score a batch of **unlabeled** docs with `predict_shard.py`.
2. Pick the **uncertain** ones — where `p_keep` is near the threshold (say
   `0.4 < p_keep < 0.6`). Those are the docs the model is least sure about.
3. Send just those back to Gemini for labels (reuse the labeling scripts).
4. Add the new labels to `data/labeled.jsonl` and **retrain**.

This "label the confusing ones, retrain" loop (active learning) improves the
model far faster than labeling random docs. It is intentionally **not built yet**
— get the end-to-end skeleton working first.

---

## Project layout

```
turkish_quality_filter/
  README.md
  requirements.txt
  configs/
    train.yaml            # all training hyper-parameters + paths
    sources.yaml          # per-corpus field names (hplt, fineweb)
  labeling/
    RUBRIC.md             # instructions you give the LLM (Turkish, with examples)
    sample_for_labeling.py
    label_with_gemini.py  # Gemini API labeler (resumable)
    merge_labels.py
  data/
    sample_train.jsonl    # tiny demo labeled data (works out of the box)
    sample_valid.jsonl
  src/
    labels.py             # THE class list (edit here to add "maybe")
    data_utils.py         # readers/writers + normalisation (jsonl/zst/parquet)
    cheap_filters.py      # light pre-filter + spam heuristic for sampling
    prepare_fasttext.py   # labeled JSONL -> fastText format + split
    train.py              # train fastText (CPU)
    evaluate.py           # metrics incl. keep-precision / reject-recall
    predict_shard.py      # score one shard -> p_keep / decision
  scripts/
    setup_env.sh          # build the venv on the LOGIN node
    slurm_train.sh        # SLURM: prepare + train + evaluate
    slurm_predict_array.sh# SLURM array: score many shards in parallel
```
