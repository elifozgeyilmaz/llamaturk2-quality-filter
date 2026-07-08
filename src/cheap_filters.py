"""
cheap_filters.py
================
Two cheap, rule-based things live here:

1) `cheap_filter()`  — a LIGHT pre-filter that flags obviously broken documents
   (too short, drowning in URLs, mojibake, extreme repetition). It is
   intentionally NOT aggressive: upstream rule filters already catch the worst
   garbage, and the fastText model is what really decides keep/reject. Think of
   this as a cheap safety net that runs before the model.

2) `spam_signal_score()` — a heuristic that guesses how "spam-like" a document
   looks (escort ads, betting/casino, SEO junk). The SAMPLER uses this to
   OVER-sample suspicious docs so that spam is well represented in the set you
   send to the LLM for labeling. Without this, a random sample of a mostly-clean
   corpus would contain almost no spam, and the classifier would never learn to
   catch it.

Both are pure Python, no heavy dependencies.
"""

from __future__ import annotations

import re
from typing import Dict


# ---------------------------------------------------------------------------
# 1) LIGHT PRE-FILTER
# ---------------------------------------------------------------------------

# Mojibake = text that was decoded with the wrong character set, so Turkish
# letters turn into sequences like "Ã§" (ç), "ÄŸ" (ğ), "Å" (ş). These are strong
# signs the document is broken.
_MOJIBAKE_MARKERS = ["Ã§", "ÄŸ", "Ã¶", "Ã¼", "Ã–", "Ãœ", "Å", "Ã‡", "Ä±", "â€"]

_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Default thresholds. Kept lenient on purpose. Tune in one place.
DEFAULT_FILTER_CFG = {
    "min_chars": 150,          # shorter than this -> probably not a useful doc
    "min_words": 20,           # too few words -> probably a stub / menu / spam line
    "max_url_ratio": 0.20,     # (#urls / #words) above this -> link farm
    "max_mojibake": 3,         # more than this many mojibake markers -> broken text
    "max_repeat_ratio": 0.55,  # if the most common word is >55% of all words -> spammy repetition
}


def cheap_filter(text: str, cfg: Dict = None) -> Dict:
    """
    Decide whether a document should pass the light pre-filter.

    Returns a dict:
        {"passes": True/False, "reason": "" or "why it failed"}

    "passes": True  means "not obviously broken -> let the model judge it".
    "passes": False means "obviously broken -> you can reject without the model".
    """
    cfg = {**DEFAULT_FILTER_CFG, **(cfg or {})}
    t = text or ""

    # -- too short -------------------------------------------------------
    if len(t) < cfg["min_chars"]:
        return {"passes": False, "reason": f"too_short_chars(<{cfg['min_chars']})"}

    words = _WORD_RE.findall(t)
    n_words = len(words)
    if n_words < cfg["min_words"]:
        return {"passes": False, "reason": f"too_few_words(<{cfg['min_words']})"}

    # -- too many URLs (link farm) --------------------------------------
    n_urls = len(_URL_RE.findall(t))
    if n_words > 0 and (n_urls / n_words) > cfg["max_url_ratio"]:
        return {"passes": False, "reason": "too_many_urls"}

    # -- mojibake (wrong-encoding garbage) ------------------------------
    mojibake_hits = sum(t.count(marker) for marker in _MOJIBAKE_MARKERS)
    if mojibake_hits > cfg["max_mojibake"]:
        return {"passes": False, "reason": "mojibake"}

    # -- extreme repetition ---------------------------------------------
    # If a single word dominates the whole document, it is usually spam or a
    # broken crawl (e.g. "bonus bonus bonus bonus ...").
    if n_words >= 10:
        lowered = [w.lower() for w in words]
        most_common_count = max(lowered.count(w) for w in set(lowered))
        if (most_common_count / n_words) > cfg["max_repeat_ratio"]:
            return {"passes": False, "reason": "excessive_repetition"}

    return {"passes": True, "reason": ""}


# ---------------------------------------------------------------------------
# 2) SPAM-SIGNAL HEURISTIC  (used by the sampler to over-sample spam)
# ---------------------------------------------------------------------------

# Keywords that frequently appear in fluent Turkish spam. This list is
# deliberately easy to extend — add your own terms as you discover them.
# NOTE: a hit here does NOT mean the doc is spam. It only means "worth showing
# to the labeler", so that the LLM (not this list) makes the real decision.
_SPAM_KEYWORDS = [
    # adult / escort
    "escort", "eskort", "vip bayan", "gece arkadaş", "masaj salonu", "ilişki",
    # betting / casino / gambling
    "bahis", "casino", "kumar", "bonus", "iddaa", "deneme bonusu", "canlı bahis",
    "slot", "rulet", "poker", "jackpot", "kayıp bonusu", "yatırım bonusu",
    # SEO / marketing junk
    "seo hizmeti", "backlink", "takipçi satın", "en ucuz", "hemen tıkla",
    "kampanya", "indirim kodu", "sipariş ver", "whatsapp hattı",
]

_PHONE_RE = re.compile(r"(0?5\d{2}[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2})")  # Turkish mobile
_MANY_DIGITS_RE = re.compile(r"\d")


def spam_signal_score(text: str) -> float:
    """
    Return a rough 0.0–1.0 'looks spammy' score. Higher = more suspicious.

    This is a HEURISTIC for sampling only — never a final decision. It combines:
      * spam keyword hits,
      * presence of phone numbers (contact-for-service pattern),
      * very high digit density (price lists, phone spam).
    """
    if not text:
        return 0.0
    t = text.lower()

    score = 0.0

    # keyword hits (each adds a little, capped)
    hits = sum(1 for kw in _SPAM_KEYWORDS if kw in t)
    score += min(hits * 0.25, 0.7)

    # phone number present
    if _PHONE_RE.search(text):
        score += 0.2

    # digit density (lots of numbers relative to length -> price/phone spam)
    if len(t) > 0:
        digit_ratio = len(_MANY_DIGITS_RE.findall(t)) / len(t)
        if digit_ratio > 0.15:
            score += 0.2

    return min(score, 1.0)


def looks_suspicious(text: str, threshold: float = 0.25) -> bool:
    """Convenience wrapper: True if spam_signal_score is above `threshold`."""
    return spam_signal_score(text) >= threshold
