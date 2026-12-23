"""Shared NER helpers used by D6 (cohesion) and D8 (discourse).

spaCy's small English model produces noisy entities on narrative text:
title nouns labelled GPE (``Sultan``), stop-words labelled LOC
(``the``), sentence-initial pronouns labelled WORK_OF_ART (``My``,
``O``), verbs labelled NORP (``Finish``).  We filter those out before
surfacing them to a teacher.

Two helpers are exported:

  * :func:`collect_entities` — yields cleaned ``(start, end, canon,
    label, ent)`` tuples for the entities worth showing.

  * :func:`merge_name_chains` — collapses nicknames into full names so
    ``Tom`` and ``Tom Sawyer`` are the same canonical.
"""
from __future__ import annotations

import re


# Labels we treat as "real" narrative entities for the dashboard.
_NARRATIVE_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "FAC", "NORP",
    "EVENT", "WORK_OF_ART", "PRODUCT", "LANGUAGE",
}

# Pronouns, determiners, articles, and interjections that spaCy
# occasionally mis-labels at sentence starts.
_STOPWORD_NOISE = {
    "the", "a", "an", "this", "that", "these", "those",
    "my", "your", "his", "her", "their", "our",
    "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "us", "them",
    "o", "oh", "ah", "well", "yes", "no",
}

# Root-token POS tags that disqualify an entity (it's a verb / adverb /
# function word, not a real proper noun).
_BAD_ROOT_POS = {"VERB", "ADJ", "ADV", "DET", "PRON", "AUX",
                 "ADP", "CCONJ", "SCONJ", "PART", "INTJ"}

_POSSESSIVE_RE = re.compile(r"['’]s$", re.IGNORECASE)
_TRAILING_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$")
_WS_RE = re.compile(r"\s+")


def normalize_entity_text(text: str) -> str:
    """Lowercase, strip possessives, strip surrounding punct, collapse WS."""
    s = text.strip().lower()
    s = _POSSESSIVE_RE.sub("", s)
    s = _TRAILING_PUNCT_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def _is_meaningful_entity(ent, narrative_only: bool) -> bool:
    """Reject empty / noisy / mis-tagged entities."""
    if ent is None or not ent.text:
        return False
    label = ent.label_
    if not label:
        return False
    if narrative_only and label not in _NARRATIVE_LABELS:
        return False
    norm = normalize_entity_text(ent.text)
    if len(norm) < 2:
        return False
    if not any(c.isalpha() for c in norm):
        return False
    if norm in _STOPWORD_NOISE:
        return False
    # All narrative labels are proper-noun classes — require capital(s)
    # in the original surface form.
    if not any(c.isupper() for c in ent.text):
        return False
    # Root-token POS check — if spaCy thinks the head is a verb / function
    # word, this is almost certainly a mis-tag.
    root = getattr(ent, "root", None)
    if root is not None and root.pos_ in _BAD_ROOT_POS:
        return False
    return True


def collect_entities(doc, *, narrative_only: bool = True):
    """Yield ``(start_char, end_char, canon, label, ent)`` for clean entities."""
    for ent in doc.ents:
        if not _is_meaningful_entity(ent, narrative_only):
            continue
        yield (ent.start_char, ent.end_char,
               normalize_entity_text(ent.text), ent.label_, ent)


def merge_name_chains(canonicals):
    """Collapse nicknames into full names.

    If a single-word canonical (``tom``) appears as a whitespace-bounded
    token inside a longer canonical (``tom sawyer``), the short form
    aliases to the longest matching long form.  Returns a
    ``dict[canon -> canon]``.
    """
    uniq = list(set(canonicals))
    multi = sorted((c for c in uniq if " " in c), key=len, reverse=True)
    out = {c: c for c in uniq}
    for short in uniq:
        if " " in short or len(short) < 3:
            continue
        for longer in multi:
            if short in longer.split():
                out[short] = longer
                break
    return out
