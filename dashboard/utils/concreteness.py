"""Brysbaert et al. (2014) concreteness ratings for ~40k English lemmas.

Auto-downloads from the ArtsEngine/concreteness GitHub mirror on first
use and caches under `data/wordlists/`. Ratings are 1.0 (most abstract) →
5.0 (most concrete).
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import urllib.request

from ..config import BRYSBAERT_TXT, BRYSBAERT_URL


def _download_if_missing(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(BRYSBAERT_URL, timeout=60).read()
    path.write_bytes(data)


@lru_cache(maxsize=1)
def get_concreteness_table() -> dict[str, float]:
    """Return {word_lemma_lowercase: mean_concreteness}."""
    _download_if_missing(BRYSBAERT_TXT)
    table: dict[str, float] = {}
    with open(BRYSBAERT_TXT, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        try:
            i_word = header.index("Word")
            i_conc = header.index("Conc.M")
        except ValueError:
            i_word, i_conc = 0, 2
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(i_word, i_conc):
                continue
            try:
                table[parts[i_word].lower()] = float(parts[i_conc])
            except ValueError:
                continue
    return table


def lookup(word: str) -> float | None:
    table = get_concreteness_table()
    return table.get(word.lower())
