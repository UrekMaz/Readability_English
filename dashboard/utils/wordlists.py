"""Oxford 3000 / 5000 loader.

The xlsx files have:
  Word           — surface form (lowercase)
  POS : CEFR     — JSON-ish dict like {"v.": "B2", "n.": "A2"}

We expose normalized lookup sets keyed on the lowercase Word, and a per-word POS->CEFR
map so callers can do `oxford.cefr_of("happy", "JJ")`.
"""
from __future__ import annotations
import json
from functools import lru_cache
from typing import Optional

import pandas as pd

from ..config import OXFORD_3000_XLSX, OXFORD_5000_ADDITIONAL_XLSX

# Map Penn-Treebank-ish POS coarse families to the abbreviations used in the xlsx.
# The xlsx uses "n.", "v.", "adj.", "adv.", "prep.", "pron.", "conj.", "det.",
# "exclam.", "indefinite article", "definite article", "modal v.", "auxiliary v.", "number".
_POS_ALIASES = {
    "n.":   {"NN", "NNS", "NNP", "NNPS", "NOUN", "PROPN"},
    "v.":   {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "VERB"},
    "adj.": {"JJ", "JJR", "JJS", "ADJ"},
    "adv.": {"RB", "RBR", "RBS", "WRB", "ADV"},
    "prep.": {"IN", "ADP"},
    "pron.": {"PRP", "PRP$", "WP", "WP$", "PRON"},
    "conj.": {"CC", "IN", "CCONJ", "SCONJ"},
    "det.":  {"DT", "WDT", "PDT", "DET"},
    "exclam.": {"UH", "INTJ"},
    "modal v.": {"MD"},
    "auxiliary v.": {"MD"},
    "number": {"CD", "NUM"},
    "indefinite article": {"DT", "DET"},
    "definite article":   {"DT", "DET"},
}


def _parse_pos_cefr_cell(raw: str) -> dict:
    """Parse the 'POS : CEFR' cell which contains JSON like {"v.": "B2"}."""
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except Exception:
        return {}


class OxfordVocab:
    def __init__(self, df3000: pd.DataFrame, df5000_add: pd.DataFrame):
        self._entries: dict[str, dict[str, str]] = {}
        for df in (df3000, df5000_add):
            for _, row in df.iterrows():
                w = str(row["Word"]).strip().lower()
                if not w:
                    continue
                pos_cefr = _parse_pos_cefr_cell(row.get("POS : CEFR", ""))
                if w in self._entries:
                    self._entries[w].update(pos_cefr)
                else:
                    self._entries[w] = pos_cefr
        self._words_3000 = {str(w).strip().lower() for w in df3000["Word"] if isinstance(w, str)}
        self._words_5000 = set(self._entries.keys())  # 3000 + additional 1999 ≈ 4999

    def in_3000(self, word: str) -> bool:
        return word.lower() in self._words_3000

    def in_5000(self, word: str) -> bool:
        return word.lower() in self._words_5000

    def cefr_of(self, word: str, pos: Optional[str] = None) -> Optional[str]:
        """Return CEFR level (A1..C2) for word, ideally matching POS tag.

        If POS is given and a matching entry is found, returns that level.
        Otherwise returns the first CEFR level listed for the word.
        """
        entry = self._entries.get(word.lower())
        if not entry:
            return None
        if pos:
            for abbrev, tags in _POS_ALIASES.items():
                if pos in tags and abbrev in entry:
                    return entry[abbrev]
        # fallback: first listed
        return next(iter(entry.values()), None)


@lru_cache(maxsize=1)
def get_oxford_vocab() -> OxfordVocab:
    df3 = pd.read_excel(OXFORD_3000_XLSX)
    df5 = pd.read_excel(OXFORD_5000_ADDITIONAL_XLSX)
    return OxfordVocab(df3, df5)


# ─── Dale-Chall 3000 (bundled with textstat) ─────────────────────────────────


@lru_cache(maxsize=1)
def get_dale_chall_easy_words() -> frozenset[str]:
    """The ~3000-word Dale-Chall easy-word list, lowercased."""
    from pathlib import Path
    import textstat as _ts
    path = Path(_ts.__file__).parent / "resources" / "en" / "easy_words.txt"
    with path.open(encoding="utf-8") as f:
        return frozenset(line.strip().lower() for line in f if line.strip())


def in_dale_chall_3000(word: str) -> bool:
    return word.lower() in get_dale_chall_easy_words()
