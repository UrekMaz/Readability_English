"""One-shot backfill of features missing from NCERT_data_features_eng.xlsx.

Goal: every feature listed in radarplot.md should have a value for every
NCERT story so the radar-plot pipeline can z-score everything against
the NCERT distribution.

Backfilled features (11 of the 13 listed-as-missing):

    D1: syllable_complexity                  (port of archived D1 module)
    D2: 5 TAMMI features                     (archived compute_tammi)
    D3: dale_chall_3000_coverage             (textstat easy-words list)
        mean_concreteness                    (Brysbaert; dashboard helper)
    D9: implicature_marker_density           (Hyland/Mann-Thompson regex)
        story_arc_complexity                 (VADER per-sent compound std)
        tense_consistency                    (spaCy morph)

Deferred (need extra resources; reported at end):

    D3: WRDVALm           — Warriner et al. 2013 valence norms not in repo
    D9: metaphor_density  — lwachowiak/Metaphor-Detection-XLMR not cached

Output: writes ``<input>_extended.xlsx`` next to the source file (so the
original xlsx stays untouched).  Re-running the script is idempotent —
already-populated columns are recomputed and overwritten.

Usage:
    ./run.sh  # uses the project venv
    # or:
    /path/to/venv/python -m scripts.backfill_missing_features
"""
from __future__ import annotations

import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ─── paths ────────────────────────────────────────────────────────────────────

HERE          = Path(__file__).resolve().parent
DASHBOARD_DIR = HERE.parent
REPO_ROOT     = DASHBOARD_DIR.parent
ARCHIVED_FEAT = REPO_ROOT / "archived" / "dashboard_research" / "Features"
NCERT_XLSX    = REPO_ROOT / "data" / "NCERT_data_features_eng.xlsx"
OUTPUT_XLSX   = NCERT_XLSX.with_name(NCERT_XLSX.stem + "_extended.xlsx")

# Ensure the dashboard package + archived modules import cleanly.
sys.path.insert(0, str(DASHBOARD_DIR))
sys.path.insert(0, str(ARCHIVED_FEAT))


# ─── feature lists ────────────────────────────────────────────────────────────

D1_NEW = ["syllable_complexity"]
D2_NEW = [
    "perc_more_freq_words_morpho_family_affix_per_cw",
    "inflectional_MCI_10",
    "perc_more_freq_words_morpho_family_prefix_per_cw",
    "prefix_family_size_per_cw",
    "perc_more_freq_words_morpho_family_root",
    "num_morphemes_per_cw",
]
D3_NEW = ["dale_chall_3000_coverage", "mean_concreteness", "WRDVALm"]
D4_NEW = ["DESSLd"]
D6_NEW = ["CNCAll", "CNCCaus", "CNCLogic", "CNCADC"]
D7_NEW = ["SMINTEp"]
D9_NEW = ["implicature_marker_density", "story_arc_complexity", "tense_consistency"]

ALL_NEW = D1_NEW + D2_NEW + D3_NEW + D4_NEW + D6_NEW + D7_NEW + D9_NEW
DEFERRED = ["metaphor_density (XLM-R model not cached)"]


# ─── lazy resource loaders ────────────────────────────────────────────────────

_RESOURCES: dict = {}


def _spacy_nlp():
    if "nlp" not in _RESOURCES:
        import spacy
        # Lemmatizer stays ON — mean_concreteness reads tok.lemma_, which
        # returns "" when the pipe is disabled (and the surface fallback
        # silently produces a slightly different distribution).  Keeping
        # this in lockstep with dashboard.feature_extractor so NCERT and
        # input values are computed identically.
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download as spacy_download
            spacy_download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")
        _RESOURCES["nlp"] = nlp
    return _RESOURCES["nlp"]


def _vader():
    if "vader" not in _RESOURCES:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _RESOURCES["vader"] = SentimentIntensityAnalyzer()
    return _RESOURCES["vader"]


def _brysbaert():
    if "brysbaert" not in _RESOURCES:
        from dashboard.utils.concreteness import get_concreteness_table
        _RESOURCES["brysbaert"] = get_concreteness_table()
    return _RESOURCES["brysbaert"]


def _easy_words():
    """Dale-Chall easy-word set (~3000), via textstat's bundled resource."""
    if "easy_words" not in _RESOURCES:
        import textstat as _ts_pkg
        path = Path(_ts_pkg.__file__).parent / "resources" / "en" / "easy_words.txt"
        with path.open(encoding="utf-8") as f:
            words = {line.strip().lower() for line in f if line.strip()}
        _RESOURCES["easy_words"] = words
    return _RESOURCES["easy_words"]


def _warriner():
    if "warriner" not in _RESOURCES:
        import csv as _csv
        path = REPO_ROOT / "data" / "wordlists" / "warriner_valence.csv"
        table: dict[str, float] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                reader = _csv.DictReader(f)
                for row in reader:
                    w = (row.get("Word") or "").strip().lower()
                    try:
                        v = float(row.get("V.Mean.Sum", ""))
                    except (TypeError, ValueError):
                        continue
                    if w:
                        table[w] = v
        _RESOURCES["warriner"] = table
    return _RESOURCES["warriner"]


def _sbert():
    if "sbert" not in _RESOURCES:
        from sentence_transformers import SentenceTransformer
        _RESOURCES["sbert"] = SentenceTransformer("all-MiniLM-L6-v2")
    return _RESOURCES["sbert"]


def _connectives_index():
    """{phrases sorted longest-first} for word-boundary safe matching."""
    if "conn_idx" not in _RESOURCES:
        sys.path.insert(0, str(DASHBOARD_DIR))
        from dashboard.utils.connectives import CONNECTIVES_BY_CATEGORY
        items = [(p.lower(), cat)
                 for cat, phrases in CONNECTIVES_BY_CATEGORY.items()
                 for p in phrases]
        items.sort(key=lambda x: -len(x[0]))
        _RESOURCES["conn_idx"] = items
    return _RESOURCES["conn_idx"]


def _compute_d1():
    """The archived D1_surfaceWordLevel.compute_d1 function (returns a
    dict including ``syllable_complexity``)."""
    if "compute_d1" not in _RESOURCES:
        import D1_surfaceWordLevel as d1
        _RESOURCES["compute_d1"] = d1.compute_d1
    return _RESOURCES["compute_d1"]


def _compute_tammi():
    if "compute_tammi" not in _RESOURCES:
        import tammi_features as tf
        _RESOURCES["compute_tammi"] = tf.compute_tammi
    return _RESOURCES["compute_tammi"]


# ─── D9 lexicons (ported from d9_17_05_26.ipynb) ──────────────────────────────

_CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}

_IMPLICATURE_MARKERS = {
    "but", "however", "although", "though", "yet", "still", "nevertheless",
    "nonetheless", "despite", "on the other hand", "even so", "admittedly",
    "while", "whereas", "even though", "in spite of", "because", "since",
    "therefore", "thus", "hence", "consequently", "so", "as a result",
    "for this reason", "accordingly", "thereby", "moreover", "furthermore",
    "in addition", "besides", "additionally", "also", "perhaps", "maybe",
    "possibly", "probably", "apparently", "seemingly", "it seems",
    "it appears", "supposedly", "allegedly", "if", "unless", "provided that",
    "as long as", "in case", "for example", "for instance", "that is",
    "namely", "in other words",
}
_IMPLICATURE_RE = re.compile(
    r"\b(" + "|".join(re.escape(m) for m in _IMPLICATURE_MARKERS) + r")\b"
)


# ─── feature implementations ──────────────────────────────────────────────────


def _f_syllable_complexity(text: str) -> float:
    out = _compute_d1()(text)
    return float(out.get("syllable_complexity", 0.0))


def _f_tammi(text: str) -> dict[str, float]:
    """Returns all 5 of the D2_NEW features.  TAMMI emits more than 5 —
    we only keep the ones radarplot.md requests."""
    raw = _compute_tammi()(text)
    return {k: float(raw.get(k, 0.0)) for k in D2_NEW}


def _f_dale_chall_3000_coverage(text: str) -> float:
    easy = _easy_words()
    words = re.findall(r"[A-Za-z]+", text.lower())
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in easy)
    return hits / len(words)


def _f_mean_concreteness(text: str) -> float:
    nlp = _spacy_nlp()
    table = _brysbaert()
    doc = nlp(text)
    scores: list[float] = []
    for tok in doc:
        if tok.pos_ not in _CONTENT_POS or not tok.is_alpha or len(tok.text) < 2:
            continue
        v = table.get(tok.lemma_.lower()) or table.get(tok.text.lower())
        if v is not None:
            scores.append(float(v))
    return float(np.mean(scores)) if scores else 0.0


def _f_implicature_marker_density(text: str) -> float:
    nlp = _spacy_nlp()
    doc = nlp(text)
    n_sents = max(sum(1 for _ in doc.sents), 1)
    hits = len(_IMPLICATURE_RE.findall(text.lower()))
    return hits / n_sents


def _f_story_arc_complexity(text: str) -> float:
    nlp = _spacy_nlp()
    vader = _vader()
    doc = nlp(text)
    sent_scores = [vader.polarity_scores(s.text)["compound"] for s in doc.sents]
    return float(np.std(sent_scores)) if sent_scores else 0.0


def _f_tense_consistency(text: str) -> float:
    nlp = _spacy_nlp()
    doc = nlp(text)
    finite = [(t.morph.get("Tense") or ["?"])[0]
              for t in doc if t.pos_ == "VERB" and t.morph.get("Tense")]
    if not finite:
        return 0.0
    counts = Counter(finite)
    dom = counts.most_common(1)[0][0]
    return counts[dom] / len(finite)


def _f_WRDVALm(text: str) -> float:
    nlp = _spacy_nlp()
    warr = _warriner()
    doc = nlp(text)
    vals = []
    for tok in doc:
        if not tok.is_alpha:
            continue
        v = warr.get(tok.lemma_.lower()) or warr.get(tok.text.lower())
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else 0.0


def _f_DESSLd(text: str) -> float:
    nlp = _spacy_nlp()
    doc = nlp(text)
    lens = [sum(1 for t in s if t.is_alpha) for s in doc.sents]
    lens = [n for n in lens if n > 0]
    return float(np.std(lens, ddof=0)) if lens else 0.0


def _f_CNC(text: str) -> dict[str, float]:
    """Returns CNCAll / CNCCaus / CNCLogic / CNCADC, all per 1000 words."""
    nlp = _spacy_nlp()
    doc = nlp(text)
    boundaries = set()
    for tok in doc:
        boundaries.add(tok.idx)
        boundaries.add(tok.idx + len(tok))
    text_lower = text.lower()
    counts: dict[str, int] = {}
    consumed = [False] * len(text)
    for phrase, cat in _connectives_index():
        start = 0
        while True:
            i = text_lower.find(phrase, start)
            if i == -1:
                break
            end = i + len(phrase)
            if (i in boundaries and end in boundaries
                    and not any(consumed[i:end])):
                counts[cat] = counts.get(cat, 0) + 1
                for k in range(i, end):
                    consumed[k] = True
            start = i + 1
    n_words = max(sum(1 for t in doc if t.is_alpha), 1)
    scale = 1000.0 / n_words
    return {
        "CNCAll":   scale * sum(counts.values()),
        "CNCCaus":  scale * counts.get("causal", 0),
        "CNCLogic": scale * (counts.get("causal", 0)
                             + counts.get("contrastive", 0)
                             + counts.get("conditional", 0)),
        "CNCADC":   scale * counts.get("contrastive", 0),
    }


def _f_SMINTEp(text: str) -> float:
    """Mean cosine similarity between adjacent sentences (MiniLM)."""
    nlp = _spacy_nlp()
    doc = nlp(text)
    sents = [s.text.strip() for s in doc.sents if s.text.strip()]
    if len(sents) < 2:
        return 0.0
    embs = _sbert().encode(sents, show_progress_bar=False,
                           normalize_embeddings=True)
    sims = [float(np.dot(embs[i - 1], embs[i])) for i in range(1, len(embs))]
    return float(np.mean(sims)) if sims else 0.0


# ─── driver ───────────────────────────────────────────────────────────────────


def _row_features(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    out["syllable_complexity"]          = _f_syllable_complexity(text)
    out.update(_f_tammi(text))
    out["dale_chall_3000_coverage"]     = _f_dale_chall_3000_coverage(text)
    out["mean_concreteness"]            = _f_mean_concreteness(text)
    out["WRDVALm"]                      = _f_WRDVALm(text)
    out["DESSLd"]                       = _f_DESSLd(text)
    out.update(_f_CNC(text))
    out["SMINTEp"]                      = _f_SMINTEp(text)
    out["implicature_marker_density"]   = _f_implicature_marker_density(text)
    out["story_arc_complexity"]         = _f_story_arc_complexity(text)
    out["tense_consistency"]            = _f_tense_consistency(text)
    return out


def main(limit: Optional[int] = None) -> None:
    print(f"[backfill] reading {NCERT_XLSX}")
    df = pd.read_excel(NCERT_XLSX)
    print(f"[backfill] {len(df)} rows, {df.shape[1]} cols")

    # Make sure every target column exists (NaN-filled if absent).
    for col in ALL_NEW:
        if col not in df.columns:
            df[col] = np.nan

    rows = df.iloc[:limit] if limit else df
    t0 = time.time()
    n = len(rows)
    for i, (idx, row) in enumerate(rows.iterrows(), start=1):
        text = str(row.get("content") or "").strip()
        if not text:
            print(f"[backfill] {i}/{n} grade={row.get('grade')} — empty content, skipping")
            continue
        try:
            feats = _row_features(text)
            for k, v in feats.items():
                df.at[idx, k] = v
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            print(f"[backfill] {i}/{n} grade={row.get('grade')} ok "
                  f"({elapsed:.0f}s, {rate:.2f} rows/s)")
        except Exception as e:  # noqa: BLE001
            print(f"[backfill] {i}/{n} idx={idx} FAILED: "
                  f"{type(e).__name__}: {e}")

    print(f"[backfill] writing {OUTPUT_XLSX}")
    df.to_excel(OUTPUT_XLSX, index=False)
    print(f"[backfill] done in {time.time() - t0:.0f}s")

    print()
    print("Backfilled features:")
    for c in ALL_NEW:
        non_null = df[c].notna().sum()
        print(f"  {c:50s}  {non_null}/{len(df)} non-null  "
              f"mean={df[c].mean():.3f}  sd={df[c].std():.3f}")
    print()
    print("Deferred (not backfilled — extra resources required):")
    for d in DEFERRED:
        print(f"  - {d}")


if __name__ == "__main__":
    lim = None
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        lim = int(sys.argv[1])
        print(f"[backfill] running on first {lim} rows only (smoke test)")
    main(limit=lim)
