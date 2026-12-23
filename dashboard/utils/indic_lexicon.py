"""Bhasha-Wiki-Indic lexicon helper.

Wraps the precomputed 146k Indian-context entity set built from
``soketlabs/bhasha-wiki-indic`` (built in ``features/d9_semantics_pragmatics.ipynb``, Cache 3).  It lives at
``data/lexicons/indian_entities.json.gz`` as a list of
lower-cased entries — single tokens (``panchayat``, ``banyan``) and
multi-word phrases (``gram panchayat``, ``raw mango``) alike.

The lexicon is used to *exempt* India-context English vocabulary
(``panchayat``, ``banyan``, ``mango``, ``ladoo``, ``rangoli``, ...) from
being flagged as rare or late-AoA by frequency-driven heuristics
(wordfreq Zipf, Kuperman/Brysbaert norms), since those norms are built
on US/UK adult populations and systematically under-rate Indian-English
loanwords.

Because the raw lexicon was harvested as multi-word capitalised noun
phrases and then lower-cased, common English short tokens (``the``,
``tree``, ``shade``, ``with``, ...) appear as substrings.  We filter at
load-time using wordfreq's English Zipf score: entries whose
single-token form is *already common* in standard English (Zipf
≥ ``ENGLISH_COMMON_ZIPF``) are dropped, since they don't need an
Indian-context exemption.
"""
from __future__ import annotations

import gzip
import json
from functools import lru_cache
from typing import Optional


from ..config import INDIAN_LEXICON as LEXICON_FP

# Single-token entries with English Zipf ≥ this are dropped — they are
# common English words that happen to also appear in Wikipedia-Indic
# (e.g. ``tree``, ``shade``, ``with``).  3.5 ≈ "more frequent than
# `crisp`/`bake`" — comfortably above any genuine Indian-English
# loanword (``panchayat`` 2.77, ``banyan`` 2.57, ``ladoo``/``rangoli``
# ≈ 1–2).
ENGLISH_COMMON_ZIPF = 3.5


def _wordfreq_zipf():
    try:
        from wordfreq import zipf_frequency
        return zipf_frequency
    except Exception:
        return None


@lru_cache(maxsize=1)
def _load() -> Optional[frozenset[str]]:
    if not LEXICON_FP.exists():
        return None
    try:
        with gzip.open(LEXICON_FP, "rt", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None
    if not isinstance(obj, (set, frozenset, list, tuple)):
        return None

    zipf = _wordfreq_zipf()
    out: set[str] = set()
    for raw in obj:
        if not raw:
            continue
        e = str(raw).strip().lower()
        if not e:
            continue
        if " " in e:
            # Multi-word phrases stay as-is; ``is_indic_word`` only
            # checks single-token candidates against the set, so these
            # are inert unless the caller also queries phrases.
            out.add(e)
            continue
        # Single-token entry — drop if it's already common in English.
        if zipf is not None and zipf(e, "en") >= ENGLISH_COMMON_ZIPF:
            continue
        out.add(e)
    return frozenset(out)


def is_indic_word(*candidates: str) -> bool:
    """Return True if any of the candidate strings (typically a token's
    surface form and its lemma) is in the Bhasha-Wiki-Indic lexicon.

    Lower-cases and strips before lookup.  Returns False if the lexicon
    file is missing or malformed — callers should fall back to their
    normal rare-word heuristic in that case.
    """
    s = _load()
    if not s:
        return False
    for c in candidates:
        if not c:
            continue
        if c.strip().lower() in s:
            return True
    return False


def lexicon_size() -> int:
    s = _load()
    return len(s) if s else 0
