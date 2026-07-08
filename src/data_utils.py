"""
data_utils.py
=============
Low-level helpers for READING and WRITING documents, and for normalising the
different corpora (HPLT, FineWeb) into ONE common shape.

THE BIG IDEA
------------
HPLT and FineWeb store text under different field names and in different file
formats (HPLT is usually JSONL / JSONL.zst, FineWeb is usually Parquet). Instead
of writing two pipelines, we write ONE tiny "reader" that turns every source into
the same little dictionary:

    {"id": "...", "text": "...", "url": "...", "source": "hplt" | "fineweb"}

After this step, nothing else in the project needs to know which corpus a
document came from. Adding a new corpus later = add a few config lines, not new
code.

SUPPORTED INPUT FORMATS (auto-detected from the file extension)
    *.jsonl            plain JSON-lines (one JSON object per line)
    *.jsonl.zst / *.zst  zstd-compressed JSON-lines (common for HPLT)
    *.jsonl.gz  / *.gz   gzip-compressed JSON-lines
    *.parquet          Apache Parquet (common for FineWeb)
"""

from __future__ import annotations

import io
import json
import os
from typing import Dict, Iterable, Iterator, List, Optional


# ---------------------------------------------------------------------------
# Default field names. Both HPLT and FineWeb happen to use "text", "id", "url",
# but you can override these per-source in configs/sources.yaml.
# ---------------------------------------------------------------------------
DEFAULT_FIELDS = {
    "text_field": "text",
    "id_field": "id",
    "url_field": "url",
}


# ===========================================================================
# TEXT CLEANING
# ===========================================================================
def clean_text_for_fasttext(text: str) -> str:
    """
    fastText reads ONE document PER LINE, so the text must not contain newlines.
    We also collapse runs of whitespace so the model sees clean tokens.

    This is intentionally light: we do NOT lowercase or strip punctuation here,
    because Turkish casing (İ/i, I/ı) and characters carry signal. fastText's
    character n-grams (see configs/train.yaml: minn/maxn) handle morphology.
    """
    if not text:
        return ""
    # Replace every kind of line break / tab with a single space.
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    # Collapse multiple spaces into one.
    text = " ".join(text.split())
    return text.strip()


# ===========================================================================
# READING  (plain / compressed JSONL, and Parquet)
# ===========================================================================
def _open_text_lines(path: str) -> Iterator[str]:
    """
    Yield raw text lines from a JSONL file, transparently handling .zst and .gz.
    (Parquet is handled separately in `_iter_parquet_records`.)
    """
    lower = path.lower()

    if lower.endswith(".zst"):
        # zstandard is only imported here so the rest of the project runs even
        # if you never touch .zst files.
        import zstandard as zstd  # pip install zstandard

        with open(path, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    yield line

    elif lower.endswith(".gz"):
        import gzip

        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield line

    else:  # plain .jsonl / .txt
        with open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield line


def _iter_jsonl_records(path: str) -> Iterator[dict]:
    """Yield parsed JSON objects from a (possibly compressed) JSONL file.

    Malformed lines are skipped with a warning rather than crashing the job —
    real web corpora always contain a few broken lines.
    """
    for lineno, line in enumerate(_open_text_lines(path), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            print(f"[data_utils] WARNING: skipping malformed JSON at "
                  f"{os.path.basename(path)}:{lineno}")
            continue


def _iter_parquet_records(path: str, columns: Optional[List[str]] = None) -> Iterator[dict]:
    """Yield row-dicts from a Parquet file, reading in batches to save memory.

    We only pull the columns we actually need (text/id/url) when they exist.
    """
    import pyarrow.parquet as pq  # pip install pyarrow

    parquet_file = pq.ParquetFile(path)
    available = set(parquet_file.schema.names)
    # Keep only the requested columns that really exist in this file.
    use_cols = [c for c in (columns or []) if c in available] or None

    for batch in parquet_file.iter_batches(batch_size=1000, columns=use_cols):
        rows = batch.to_pylist()  # list of dicts, one per row
        for row in rows:
            yield row


def _make_id(source: str, path: str, lineno: int) -> str:
    """Build a stable id when the source has no id field of its own."""
    base = os.path.basename(path)
    return f"{source}:{base}:{lineno}"


def read_docs(
    path: str,
    source: str = "unknown",
    fields: Optional[Dict[str, str]] = None,
) -> Iterator[dict]:
    """
    THE main reader. Yields normalised docs from ONE file, whatever its format:

        {"id": ..., "text": ..., "url": ..., "source": source}

    Parameters
    ----------
    path    : the corpus file (.jsonl, .jsonl.zst, .parquet, ...)
    source  : a short name for this corpus, e.g. "hplt" or "fineweb". It is
              carried through so you can later check class balance per source.
    fields  : optional {"text_field":..., "id_field":..., "url_field":...}
              to override the default field names for this source.
    """
    fields = {**DEFAULT_FIELDS, **(fields or {})}
    text_field = fields["text_field"]
    id_field = fields["id_field"]
    url_field = fields["url_field"]

    is_parquet = path.lower().endswith(".parquet")
    if is_parquet:
        raw_iter = _iter_parquet_records(path, columns=[text_field, id_field, url_field])
    else:
        raw_iter = _iter_jsonl_records(path)

    for lineno, rec in enumerate(raw_iter, start=1):
        text = rec.get(text_field)
        if not text or not isinstance(text, str):
            continue  # no usable text -> skip

        doc_id = rec.get(id_field)
        if doc_id is None or doc_id == "":
            doc_id = _make_id(source, path, lineno)

        yield {
            "id": str(doc_id),
            "text": text,
            "url": rec.get(url_field, ""),
            "source": source,
        }


# ===========================================================================
# READING / WRITING our own simple JSONL files (labels, samples, predictions)
# ===========================================================================
def iter_jsonl(path: str) -> Iterator[dict]:
    """Read one of OUR plain .jsonl files (sample / labeled / predictions)."""
    for lineno, line in enumerate(_open_text_lines(path), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            print(f"[data_utils] WARNING: skipping malformed JSON at "
                  f"{os.path.basename(path)}:{lineno}")


def write_jsonl(path: str, records: Iterable[dict]) -> int:
    """Write an iterable of dicts to a .jsonl file. Returns how many were written."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n
