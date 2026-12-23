"""Lazy, cached loaders for the heavy NLP resources we share across dimensions.

Two spaCy models:

  * :func:`get_spacy` — ``en_core_web_sm`` (fast, ~12MB).  Default for
    every dimension except those that surface named entities.
  * :func:`get_spacy_ner` — ``en_core_web_trf`` (~500MB, RoBERTa-base).
    Used only by D6 (cohesion / first-mention labels) and D8 (entity
    grid) because the small model mis-labels archaic / non-Western
    names.  Apple-Silicon MPS is enabled when available, which keeps a
    full NCERT-length story (~1500 words) under one second per call
    after warm-up.
"""
from __future__ import annotations
from functools import lru_cache

from .config import SPACY_MODEL, SPACY_MODEL_NER


@lru_cache(maxsize=1)
def get_spacy():
    import spacy
    return spacy.load(SPACY_MODEL)


@lru_cache(maxsize=1)
def get_spacy_ner():
    """High-accuracy NER pipeline (transformer-based, CPU).

    Loaded lazily on first call.  We deliberately *do not* enable Apple-
    Silicon MPS here — Flask serves requests on worker threads while
    spaCy/PyTorch loads the model on the main (or warm-up) thread, and
    PyTorch's MPS device context does not share cleanly across threads
    (``RuntimeError: Placeholder storage has not been allocated on MPS
    device``).  CPU inference on a typical NCERT story (~1.5 s per
    1500-word doc, ~0.3 s after warm-up) is more than fast enough for
    a single-user dashboard.
    """
    import spacy
    return spacy.load(SPACY_MODEL_NER)


@lru_cache(maxsize=1)
def get_g2p():
    from g2p_en import G2p
    return G2p()


@lru_cache(maxsize=1)
def get_pyphen():
    import pyphen
    # en_GB matches the espeak-ng en-gb voice used for IPA in D1.
    return pyphen.Pyphen(lang="en_GB")


@lru_cache(maxsize=1)
def get_phonemizer():
    """Return (phonemize, Separator) tuple from phonemizer (espeak-ng en-gb).

    Falls back to (None, None) if espeak-ng is not installed, letting
    callers degrade gracefully to a pyphen-only path.
    """
    import features  # noqa: F401  points phonemizer at the bundled espeak-ng
    try:
        from phonemizer import phonemize
        from phonemizer.separator import Separator
        # Probe once so we surface the error early if espeak is missing.
        phonemize("test", language="en-gb", backend="espeak", strip=True,
                  with_stress=False,
                  separator=Separator(phone=" ", word=""))
        return phonemize, Separator
    except Exception as e:  # pragma: no cover
        print(f"[D1] espeak-ng unavailable ({e}); falling back to g2p-en")
        return None, None


@lru_cache(maxsize=1)
def get_morphemes_parser():
    """MorphoLex-backed morpheme parser.

    The upstream ``morphemes`` package stores its 68 k-word table in a
    TinyDB JSON file and looks each word up via a regex full-table-scan
    (~270 ms / word).  That makes D2 unusable on real stories — a 500-
    word piece takes ≈60 s of MorphoLex lookups alone.

    We fix this by replacing ``MorphDB.lookup`` with a Python dict
    indexed on the lowercased Word once, at first parser construction.
    Lookup goes from O(N) regex-scan to O(1) dict hit.  Measured
    end-to-end speed-up on D2: ~60 s → <1 s per fresh story.
    """
    import time as _time
    from features import cache_dir
    from morphemes import Morphemes
    parser = Morphemes(str(cache_dir()))
    parser.parse("warmup")               # forces DB load + initial download

    _t0 = _time.time()
    db = parser.db.load_db("r")
    rows = db.table("WORDS").all()
    word_index: dict[str, list] = {}
    for row in rows:
        w = row.get("Word")
        if not isinstance(w, str) or not w:
            continue
        word_index.setdefault(w.lower(), []).append(row)
    print(f"[nlp] MorphoLex index built: {len(word_index)} entries "
          f"({len(rows)} rows) in {_time.time() - _t0:.2f}s", flush=True)

    def _fast_lookup(_self, word: str) -> list:
        if not word:
            return []
        return word_index.get(word.lower(), [])

    # Bind the patched lookup on the bound instance (overrides the slow
    # class method for this parser).  Future Morphemes() instances would
    # need their own patch — but this singleton is the only one used.
    parser.db.lookup = _fast_lookup.__get__(parser.db, type(parser.db))
    return parser


@lru_cache(maxsize=1)
def get_cefr_analyzer():
    from cefrpy import CEFRAnalyzer
    return CEFRAnalyzer()


@lru_cache(maxsize=1)
def get_sentence_transformer():
    """Shared sentence-transformer (all-MiniLM-L6-v2). Used by D7/D8/D9."""
    from sentence_transformers import SentenceTransformer
    # CPU everywhere: some Apple GPUs return different similarities, which shifts scores.
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
