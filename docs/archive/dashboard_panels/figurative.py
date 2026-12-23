"""Figurative-language and cultural-entity helpers used by D9.

All loaders are lazy + cached.  Heavy resources (the XLM-R metaphor
model, the Bhasha-Wiki-Indic lexicon) degrade gracefully: if the cache
isn't present we return ``None`` so D9 can still render the rest of
its panel.

Public surface
--------------
    get_simile_matcher(nlp)           → spaCy Matcher
    get_idiom_matcher()               → idiomatch.Idiomatcher | None
    get_indian_entity_lexicon()       → set[str] | None
    get_metaphor_pipe()               → HF pipeline | None
    find_similes(doc)                 → [(start_char, end_char)]
    find_idioms(doc)                  → [(start_char, end_char, label)]
    find_metaphors(text)              → [(start_char, end_char)]
    find_cultural_entities(doc, lex)  → [(start_char, end_char, label)]

References
----------
* simile pattern set: Niculae & Danescu-Niculescu-Mizil 2014, also used
  in the project's D9 ipynb (``d9_17_05_26.ipynb`` §16).
* idiom matcher: idiomatch (Eubanks 2021, MIT licence; 4961 patterns
  derived from SLIDE).
* metaphor model: ``lwachowiak/Metaphor-Detection-XLMR`` (token-level
  VUA Metaphor Corpus, label LABEL_1 = metaphor).
* cultural entities: lexicon built from ``soketlabs/bhasha-wiki-indic``
  per the ipynb §11.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Optional

from ..config import READABILITY_ROOT


# ---------------------------------------------------------------------------
# Cache locations
# ---------------------------------------------------------------------------

D9_CACHE_DIR = READABILITY_ROOT / "data" / "d9_cache"
INDIAN_ENTITY_PKL = D9_CACHE_DIR / "indian_entities_lexicon.pkl"

# Words that NER labels as PERSON/GPE/… but are not really cultural;
# mirror the ipynb's NON_CULTURAL_WORDS so the dashboard stays in sync.
_NON_CULTURAL = {
    "time", "day", "night", "year", "month", "week", "hour", "minute",
    "today", "yesterday", "tomorrow", "now", "then", "ago", "later",
    "first", "second", "last", "next", "previous", "current",
    "this", "that", "these", "those", "some", "any", "no", "every",
    "all", "both", "each", "either", "neither", "none",
    "very", "too", "also", "just", "only", "even", "such", "same",
    "different", "other", "another", "former", "latter",
}
_CULTURAL_LABELS = {"PERSON", "GPE", "LOC", "ORG", "NORP", "FAC",
                    "EVENT", "WORK_OF_ART"}


# ---------------------------------------------------------------------------
# Simile matcher (cheap, always available)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _build_simile_matcher(vocab_id, vocab):
    """Inner cache keyed by Vocab identity; rebuilt per spaCy pipeline."""
    from spacy.matcher import Matcher
    matcher = Matcher(vocab)
    matcher.add("SIMILE", [
        # "like a X" / "like the X"
        [{"LOWER": "like"}, {"POS": "DET", "OP": "?"},
         {"POS": {"IN": ["NOUN", "PROPN", "ADJ"]}}],
        # "as ADJ as"  (cover ADJ or ADV tagging — spaCy varies)
        [{"LOWER": "as"}, {"POS": {"IN": ["ADJ", "ADV"]}}, {"LOWER": "as"}],
        # explicit resemblance verbs — lemma-based so all inflections match
        [{"LEMMA": {"IN": ["resemble", "similar"]}}],
    ])
    return matcher


def get_simile_matcher(vocab):
    """Return a spaCy Matcher prepopulated with the three simile patterns
    from the D9 ipynb."""
    return _build_simile_matcher(id(vocab), vocab)


def find_similes(doc) -> list[tuple[int, int]]:
    """Return [(start_char, end_char)] for each simile span in *doc*."""
    matcher = get_simile_matcher(doc.vocab)
    return [(doc[s].idx, doc[e - 1].idx + len(doc[e - 1]))
            for _, s, e in matcher(doc)]


# ---------------------------------------------------------------------------
# Idiom matcher (idiomatch — ~4 s first-load, then cheap)
# ---------------------------------------------------------------------------

_IDIOM_MATCHER = None
_IDIOM_LOAD_ATTEMPTED = False


def get_idiom_matcher():
    """Return a singleton ``idiomatch.Idiomatcher`` or ``None``.

    First call takes ~4 s while idiomatch loads its 4961-pattern SLIDE
    inventory.  Subsequent calls are free.
    """
    global _IDIOM_MATCHER, _IDIOM_LOAD_ATTEMPTED
    if _IDIOM_LOAD_ATTEMPTED:
        return _IDIOM_MATCHER
    _IDIOM_LOAD_ATTEMPTED = True
    try:
        from idiomatch import Idiomatcher
        _IDIOM_MATCHER = Idiomatcher.from_pretrained(n=1)
    except Exception as e:
        print(f"[D9] idiomatch unavailable: {e}")
        _IDIOM_MATCHER = None
    return _IDIOM_MATCHER


def find_idioms(doc) -> list[tuple[int, int, str]]:
    """Return [(start_char, end_char, idiom_label)] spans in *doc*."""
    matcher = get_idiom_matcher()
    if matcher is None:
        return []
    out: list[tuple[int, int, str]] = []
    try:
        matches = matcher(doc)
    except Exception:
        return []
    for m in matches:
        meta = m.get("meta")
        if not meta or len(meta) < 3:
            continue
        _mid, t_start, t_end = meta
        if t_end > len(doc) or t_start >= t_end:
            continue
        start_char = doc[t_start].idx
        end_char   = doc[t_end - 1].idx + len(doc[t_end - 1])
        out.append((start_char, end_char, m.get("idiom", "idiom")))
    return out


# ---------------------------------------------------------------------------
# Metaphor classifier (XLM-R token-level; OPT-IN — only if cached locally)
# ---------------------------------------------------------------------------

_METAPHOR_PIPE = None
_METAPHOR_LOAD_ATTEMPTED = False
_METAPHOR_MODEL_ID = "lwachowiak/Metaphor-Detection-XLMR"


def get_metaphor_pipe():
    """Try to load the metaphor model from local cache only.

    We deliberately *do not* download — the model is ~1 GB.  If the user
    hasn't cached it, return ``None`` and the caller skips metaphor
    highlighting.
    """
    global _METAPHOR_PIPE, _METAPHOR_LOAD_ATTEMPTED
    if _METAPHOR_LOAD_ATTEMPTED:
        return _METAPHOR_PIPE
    _METAPHOR_LOAD_ATTEMPTED = True
    try:
        from huggingface_hub import try_to_load_from_cache, snapshot_download
        from huggingface_hub.utils import LocalEntryNotFoundError
        # Probe the cache without triggering a download.
        cached = try_to_load_from_cache(
            repo_id=_METAPHOR_MODEL_ID,
            filename="config.json",
        )
        if cached is None or cached == "_CACHED_NO_EXIST":
            print(f"[D9] {_METAPHOR_MODEL_ID} not in HF cache — "
                  "metaphor highlighting disabled.")
            return None
        from transformers import pipeline as hf_pipeline
        _METAPHOR_PIPE = hf_pipeline(
            "token-classification",
            model=_METAPHOR_MODEL_ID,
            device=-1,
            aggregation_strategy="simple",
            ignore_labels=[],
        )
    except Exception as e:
        print(f"[D9] metaphor model load failed: {e}")
        _METAPHOR_PIPE = None
    return _METAPHOR_PIPE


def find_metaphors(text: str) -> list[tuple[int, int]]:
    """Return [(start_char, end_char)] for tokens classified LABEL_1
    (metaphor).  Empty if the model isn't cached locally."""
    pipe = get_metaphor_pipe()
    if pipe is None or not text.strip():
        return []
    try:
        preds = pipe(text)
    except Exception:
        return []
    out: list[tuple[int, int]] = []
    for tok in preds:
        label = tok.get("entity_group") or tok.get("entity", "")
        if label == "LABEL_1":
            out.append((tok["start"], tok["end"]))
    return out


# ---------------------------------------------------------------------------
# Bhasha-Wiki-Indic cultural entities (OPT-IN — only if cached locally)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_indian_entity_lexicon() -> Optional[set]:
    """Return the cached Indian-entity set or ``None``.

    Build it once with
       ``python -m dashboard.utils.figurative --build-indian-entities``
    from the ipynb's streaming Bhasha-Wiki-Indic pass.  Takes ~20 min.
    """
    if not INDIAN_ENTITY_PKL.exists():
        print(f"[D9] Indian-entity cache not found at {INDIAN_ENTITY_PKL} "
              "— cultural-entity highlighting disabled.")
        return None
    try:
        with INDIAN_ENTITY_PKL.open("rb") as f:
            lex = pickle.load(f)
        if not isinstance(lex, (set, frozenset)):
            lex = set(lex)
        print(f"[D9] loaded {len(lex):,} Indian entities from cache")
        return lex
    except Exception as e:
        print(f"[D9] failed to load Indian-entity cache: {e}")
        return None


def find_cultural_entities(doc, lexicon: Optional[set] = None
                           ) -> list[tuple[int, int, str]]:
    """Return [(start_char, end_char, label)] for spaCy entities (and
    proper-noun tokens) whose lowercased surface is in the Bhasha-Wiki-
    Indic lexicon."""
    if lexicon is None:
        lexicon = get_indian_entity_lexicon()
    if not lexicon:
        return []
    out: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()
    for ent in doc.ents:
        if ent.label_ not in _CULTURAL_LABELS:
            continue
        tl = ent.text.strip().lower()
        if tl in _NON_CULTURAL or len(tl) < 2 or tl.isdigit():
            continue
        if tl in lexicon:
            key = (ent.start_char, ent.end_char)
            if key in seen:
                continue
            seen.add(key)
            out.append((ent.start_char, ent.end_char, ent.label_))
    # Standalone PROPN tokens that NER missed.
    for tok in doc:
        if tok.pos_ != "PROPN":
            continue
        tl = tok.text.lower()
        if (tl in _NON_CULTURAL or len(tl) < 2 or not tok.text[0].isupper()
                or tl not in lexicon):
            continue
        key = (tok.idx, tok.idx + len(tok))
        if key in seen:
            continue
        seen.add(key)
        out.append((tok.idx, tok.idx + len(tok), "PROPN"))
    return out


# ---------------------------------------------------------------------------
# CLI builder for the Bhasha-Wiki-Indic lexicon (one-time, ~20 min).
# ---------------------------------------------------------------------------

def _build_indian_entity_lexicon(stream_cap: int = 260_000,
                                 char_cap: int = 1000) -> set[str]:
    """Streaming pass over Bhasha-Wiki-Indic to extract capitalised
    candidate entities of frequency ≥ 3.  Mirrors the ipynb §11 code
    exactly so the dashboard sees the same lexicon as the standalone
    feature extractor."""
    import re, gc
    from collections import Counter
    from time import time
    from datasets import load_dataset

    D9_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Building Indian entity lexicon → {INDIAN_ENTITY_PKL}")
    print(f"  (streaming {stream_cap:,} articles from Bhasha-Wiki-Indic)")

    ds = load_dataset("soketlabs/bhasha-wiki-indic", "20231101.en",
                      split="train", streaming=True)
    entity_re = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
    counter: Counter = Counter()
    t0 = time()
    for i, article in enumerate(ds):
        if i >= stream_cap:
            break
        if i and i % 20_000 == 0:
            print(f"  {i:>7,} articles  elapsed {time()-t0:.0f}s  "
                  f"vocab={len(counter):,}")
            gc.collect()
        title = article.get("title") or ""
        text = (article.get("text") or "")[:char_cap]
        for m in entity_re.findall(f"{title} {text}"):
            if len(m) >= 4 and not m.isupper():
                counter[m.lower()] += 1
    entities = {e for e, c in counter.items() if c >= 3}
    print(f"  ✓ {len(entities):,} entities (freq≥3) in {time()-t0:.0f}s")
    with INDIAN_ENTITY_PKL.open("wb") as f:
        pickle.dump(entities, f)
    print(f"  ✓ saved to {INDIAN_ENTITY_PKL} "
          f"({INDIAN_ENTITY_PKL.stat().st_size/1e6:.1f} MB)")
    return entities


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--build-indian-entities", action="store_true",
                   help="Build the Bhasha-Wiki-Indic lexicon (~20 min).")
    p.add_argument("--cap", type=int, default=260_000,
                   help="Max articles to stream.")
    args = p.parse_args()
    if args.build_indian_entities:
        _build_indian_entity_lexicon(stream_cap=args.cap)
    else:
        p.print_help()
