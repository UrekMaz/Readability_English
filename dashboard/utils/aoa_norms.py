"""Per-word Age-of-Acquisition (AoA) lookup using the same Kuperman 2012
and Brysbaert 2017 norms LFTK ships with.

LFTK aggregates these into ``a_kup_pw`` / ``a_bry_pw`` (mean per content
word) and ``a_kup_ps`` / ``a_bry_ps`` (mean per sentence) for D3.2.  The
condensed dashboard's radar in turn composites them (with Warriner
valence) into the ``aoa_composite`` axis.

This module exposes the per-word values directly so the lexical-panel
highlighter can shade individual tokens by their AoA, *backed by the
same data the radar uses* — instead of the wordfreq Zipf-derived proxy
that was previously running.

Both norms are scored in *years* (~2.5 = "learned by age 2.5", ~17 =
"learned in late adolescence/adulthood").  We average whichever of the
two is available, then normalise into [0, 1] using a fixed clamp
``[3, 15]`` — values outside that range saturate.  Words flagged as
Indian-context by the Bhasha-Wiki-Indic lexicon are capped at the low
end so they don't get mis-flagged as late-acquired (the norms were
collected on US/UK adults).
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .indic_lexicon import is_indic_word


# AoA in years; values outside this clamp saturate to [0, 1].
AOA_YEARS_MIN = 3.0
AOA_YEARS_MAX = 15.0

# Indic-context words are capped at this normalised AoA so they don't
# light up as "late-acquired".  ~age 6, ~Grade 1.
INDIC_AOA_CAP = (6.0 - AOA_YEARS_MIN) / (AOA_YEARS_MAX - AOA_YEARS_MIN)


def _lftk_resources_dir() -> Optional[Path]:
    """Locate LFTK's bundled AoA CSVs at runtime.  Falls back to None if
    the package is not importable from the active interpreter."""
    try:
        import lftk  # type: ignore
    except Exception:
        return None
    pkg_dir = Path(lftk.__file__).resolve().parent
    cand = pkg_dir / "resources"
    return cand if cand.is_dir() else None


@lru_cache(maxsize=1)
def _load_kuperman() -> dict[str, float]:
    """Return ``{word_lower: rating_mean_years}``.  Skips header rows
    that LFTK ships with a BOM on the ``Word`` column."""
    res = _lftk_resources_dir()
    out: dict[str, float] = {}
    if res is None:
        return out
    fp = res / "AoA_ratings_kup.csv"
    if not fp.exists():
        return out
    with fp.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            w = (row.get("Word") or "").strip().lower()
            if not w:
                continue
            try:
                v = float(row.get("Rating.Mean") or "")
            except (TypeError, ValueError):
                continue
            out[w] = v
    return out


@lru_cache(maxsize=1)
def _load_brysbaert() -> dict[str, float]:
    """Return ``{word_lower: AoArating_years}`` from LFTK's Brysbaert
    CSV (Kuperman-style 2-17 scale)."""
    res = _lftk_resources_dir()
    out: dict[str, float] = {}
    if res is None:
        return out
    fp = res / "AoA_ratings_bry.csv"
    if not fp.exists():
        return out
    with fp.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            w = (row.get("WORD") or row.get("Word") or "").strip().lower()
            if not w:
                continue
            try:
                v = float(row.get("AoArating") or "")
            except (TypeError, ValueError):
                continue
            out[w] = v
    return out


def _years_to_norm(years: float) -> float:
    """Clamp AoA in years into [0, 1] over ``[AOA_YEARS_MIN, AOA_YEARS_MAX]``."""
    span = AOA_YEARS_MAX - AOA_YEARS_MIN
    if span <= 0:
        return 0.0
    norm = (years - AOA_YEARS_MIN) / span
    if norm < 0.0:
        return 0.0
    if norm > 1.0:
        return 1.0
    return norm


def aoa_for_word(lemma: str, surface: str = "") -> Optional[tuple[float, str]]:
    """Return ``(aoa_norm, source_label)`` for a single word, or
    ``None`` if neither norm matches.

    Lookup order:
      1. Indic-context override — if the word is in Bhasha-Wiki-Indic,
         cap at ``INDIC_AOA_CAP`` (Grade-1-ish).  This prevents
         ``panchayat``/``banyan``/``mango`` etc.\\ from being flagged as
         late-acquired by US/UK-trained norms.
      2. Mean of Kuperman + Brysbaert (whichever are available).
      3. ``None`` — caller can fall back to a Zipf proxy.
    """
    lemma_l   = (lemma or "").strip().lower()
    surface_l = (surface or "").strip().lower()
    if not lemma_l and not surface_l:
        return None

    if is_indic_word(lemma_l, surface_l):
        return INDIC_AOA_CAP, "Indian-context (Bhasha-Wiki-Indic) — capped"

    kup = _load_kuperman()
    bry = _load_brysbaert()

    candidates = [c for c in (lemma_l, surface_l) if c]
    k = next((kup[c] for c in candidates if c in kup), None)
    b = next((bry[c] for c in candidates if c in bry), None)

    if k is None and b is None:
        return None
    if k is not None and b is not None:
        years = (k + b) / 2.0
        src = f"Kuperman+Brysbaert AoA ≈ {years:.1f}y"
    elif k is not None:
        years = k
        src = f"Kuperman AoA ≈ {years:.1f}y"
    else:
        years = b  # type: ignore[assignment]
        src = f"Brysbaert AoA ≈ {years:.1f}y"

    return _years_to_norm(years), src


def availability() -> str:
    """Diagnostic string for the metrics card.  Reports whether the
    Kuperman/Brysbaert CSVs were located via LFTK."""
    parts = []
    if _load_kuperman():
        parts.append(f"Kuperman ({len(_load_kuperman()):,} words)")
    if _load_brysbaert():
        parts.append(f"Brysbaert ({len(_load_brysbaert()):,} words)")
    if not parts:
        return "unavailable"
    return " + ".join(parts) + " via LFTK"
