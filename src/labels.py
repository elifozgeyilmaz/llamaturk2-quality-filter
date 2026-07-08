"""
labels.py
=========
The single source of truth for the class labels used everywhere in this project.

WHY THIS FILE EXISTS
--------------------
Every other script imports the label list from here. That means the day you want
to add a third class (e.g. "maybe"), you change ONE line below and the rest of the
pipeline (training format, evaluation, prediction) keeps working. No rewrite.

fastText expects labels to look like "__label__keep" / "__label__reject" inside its
training files. We keep that prefix logic here so nobody has to remember it.
"""

# ---------------------------------------------------------------------------
# THE CLASS LIST.  To add a 3rd class later, just append it here:
#     LABELS = ["keep", "reject", "maybe"]
# Everything downstream (prepare/train/evaluate/predict) reads from this list.
# ---------------------------------------------------------------------------
LABELS = ["keep", "reject"]

# Which label we lean toward when something is ambiguous / on the fence.
# Used as a safe default in a couple of places. For a *quality* filter it is
# usually safer to default to "reject" (be strict) — but for the very first
# model we keep it forgiving. Change if you prefer stricter behaviour.
DEFAULT_LABEL = "keep"

# fastText writes/reads labels with this prefix. Do not change unless you know
# fastText internals.
FASTTEXT_PREFIX = "__label__"


def is_valid_label(label: str) -> bool:
    """True if `label` is one of our known classes."""
    return label in LABELS


def to_fasttext_label(label: str) -> str:
    """'keep' -> '__label__keep'  (used when writing fastText training files)."""
    return FASTTEXT_PREFIX + label


def from_fasttext_label(ft_label: str) -> str:
    """'__label__keep' -> 'keep'  (used when reading fastText predictions)."""
    if ft_label.startswith(FASTTEXT_PREFIX):
        return ft_label[len(FASTTEXT_PREFIX):]
    return ft_label
