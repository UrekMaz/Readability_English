"""Tiny helper for emitting the per-content-word data attrs that the
shared ``synonyms.js`` (or D3's inline popup JS) reads on click.

Kept in one place so D1 / D2 / D3 / D7 don't drift.
"""
from __future__ import annotations
from html import escape

# spaCy POS tag → Datamuse POS filter.  Only the four open content
# classes get a synonym popup; function words don't have useful
# substitutes.  Both fine (Penn-Treebank: NN/VBD/...) and coarse
# (NOUN/VERB/ADJ/ADV) keys are mapped so the caller can pass whichever
# tag set it happens to have.
DM_POS_MAP: dict[str, str] = {
    # Fine tags
    "NN": "n", "NNS": "n", "NNP": "n", "NNPS": "n",
    "VB": "v", "VBD": "v", "VBG": "v", "VBN": "v", "VBP": "v", "VBZ": "v",
    "JJ": "adj", "JJR": "adj", "JJS": "adj",
    "RB": "adv", "RBR": "adv", "RBS": "adv",
    # Coarse tags
    "NOUN": "n", "PROPN": "n",
    "VERB": "v",
    "ADJ":  "adj",
    "ADV":  "adv",
}


def is_content_word_tag(pos_tag: str) -> bool:
    return (pos_tag or "") in DM_POS_MAP


def syn_data_attrs(text: str, lemma: str = "", pos_tag: str = "",
                   zipf: float = 0.0, sentence: str = "") -> str:
    """Return ``data-syn-lookup="1" data-word="…" …`` for a content-word
    span.  Returns ``""`` when the POS tag isn't an open content class —
    caller can paste the result inside a ``<span …>`` opening tag.

    ``sentence`` is the containing sentence text; used by the popup JS as
    Lesk WSD context when fetching synonyms, and added as ``data-hlt-text``
    so the global click-to-highlight handler can locate the word in the
    textarea (it searches for ``text``, not the full sentence).
    """
    dm = DM_POS_MAP.get(pos_tag or "")
    if not dm or not text:
        return ""
    ctx = escape((sentence or "")[:300])
    return (f' data-syn-lookup="1"'
            f' data-word="{escape(text)}"'
            f' data-lemma="{escape(lemma)}"'
            f' data-pos="{escape(pos_tag)}"'
            f' data-dm-pos="{dm}"'
            f' data-zipf="{float(zipf):.2f}"'
            f' data-context="{ctx}"'
            f' data-hlt-text="{escape(text)}"')
