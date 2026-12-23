"""Discourse connectives — published linguistic data, not heuristics.

Categorisation broadly follows the Penn Discourse Treebank (PDTB) sense
hierarchy and Halliday & Hasan (1976) taxonomy of cohesion. The lists are
closed-class data: they don't grow with text, only with linguistic theory.

We match longest connectives first and prefer multi-word forms (`as a
result`) over their single-word substrings.
"""
from __future__ import annotations

# (lowercase) connective text → category
CONNECTIVES_BY_CATEGORY: dict[str, list[str]] = {
    "additive": [
        "and", "also", "moreover", "furthermore", "in addition",
        "additionally", "besides", "as well", "too", "not only",
    ],
    "contrastive": [
        "but", "however", "yet", "nevertheless", "nonetheless",
        "on the other hand", "in contrast", "conversely", "though",
        "although", "even though", "whereas", "while", "still",
        "instead", "rather",
    ],
    "causal": [
        "because", "since", "so", "therefore", "thus", "hence",
        "consequently", "as a result", "for this reason", "due to",
        "owing to", "accordingly",
    ],
    "temporal": [
        "then", "after", "before", "afterwards", "meanwhile",
        "subsequently", "later", "earlier", "previously", "finally",
        "first", "second", "next", "eventually", "at last",
        "in the meantime", "as soon as", "until", "when", "while",
    ],
    "conditional": [
        "if", "unless", "provided that", "as long as", "in case",
    ],
    "purposive": [
        "so that", "in order to", "in order that",
    ],
    "exemplifying": [
        "for example", "for instance", "such as", "namely",
        "in particular", "specifically",
    ],
    "summative": [
        "in conclusion", "to sum up", "in summary", "overall",
        "in short", "all in all",
    ],
}


# Flat list of (phrase, category), sorted longest first so multi-word
# connectives shadow their single-word substrings during matching.
def _flatten() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for cat, items in CONNECTIVES_BY_CATEGORY.items():
        for phrase in items:
            out.append((phrase, cat))
    out.sort(key=lambda x: -len(x[0]))
    return out


CONNECTIVE_PHRASES: list[tuple[str, str]] = _flatten()


CATEGORY_COLORS = {
    "additive":     "#cfe9d4",
    "contrastive":  "#f4cdd7",
    "causal":       "#ffd9b5",
    "temporal":     "#cfe2f4",
    "conditional":  "#e0d5f0",
    "purposive":    "#ddebd0",
    "exemplifying": "#fff1a8",
    "summative":    "#dbd4c5",
}
