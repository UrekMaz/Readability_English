"""Per-feature scoring on top of the NCERT distribution.

The condensed dashboard's radar shows individual features (not
dimension aggregates), so each feature gets its own NCERT band and
linear grade-equivalent map.  Same math as ``dim_scoring.DimScorer``
but at the feature level — no aggregation.

For each radar feature ``f``:
  * z-score ``f`` against the whole NCERT distribution
  * sign-correct by ``corr(f, grade)`` so positive z = "more grade-like"
  * fit ``grade ~ a + b * z̃`` on NCERT
  * per-grade band: mean ± SD of z̃ within that grade, mapped through fit
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


from .config import NCERT_XLSX

RADAR_GRADE_MIN, RADAR_GRADE_MAX = 1.5, 8.5
GRADE_MIN, GRADE_MAX = 2, 8
Z_CLAMP = 3.0


# ─── Radar feature spec ─────────────────────────────────────────────────────
#
# Source: end of radarplot.md.  Each tuple is
# ``(feature_code, display_name, heading)``.  Headings group axes on the
# radar (rendered as a colour or angular cluster).

RADAR_FEATURES: list[tuple[str, str, str]] = [
    # Surface
    ("a_syll_pw",                "Word length",            "Surface"),
    # Morphology — the affix-family feature carries the actual signal;
    # raw morpheme count per content word is flat across NCERT grades
    # (Spearman ρ=+0.06, ns).
    ("perc_more_freq_words_morpho_family_affix_per_cw",
                                 "Morpho. familiarity",       "Morphology"),
    # Lexical — three independent signals, all directly interpretable.
    ("dale_chall_3000_coverage", "Easy-word coverage",     "Lexical"),
    # Brysbaert 2014 concreteness (1=concrete, 5=abstract), sign-inverted:
    # word_difficulty = 5.0 - mean_concreteness, so higher = more abstract =
    # harder. Pearson r ≈ +0.55 with grade in the NCERT corpus — the
    # strongest single lexical signal. Indic words are excluded.
    ("word_difficulty",          "Word difficulty",        "Lexical"),
    # TTR: type-token ratio — how varied the vocabulary is.  Adjacent to the
    # other lexical features so the filter dropdown groups them together.
    # Only shown for grades 6-8 (default); add manually for lower grades.
    ("simp_ttr",                 "Vocabulary diversity",   "Lexical"),
    # Syntactic
    # ``as_TreeH_C`` (avg parse-tree height per sentence) rather than
    # ``to_TreeH_C`` (total summed across sentences).  The "total"
    # variant is length-confounded: NCERT mean grows from 170 (G2) to
    # 933 (G8) mostly because story length grows from ~170 to ~1270
    # words, not because per-sentence depth grows.  Per-sentence
    # averaging isolates the embedding signal — Pearson(grade) drops
    # from +0.80 to +0.63 but the construct now matches the axis label
    # and the radar responds to per-sentence edits.
    ("as_TreeH_C",               "Sentence depth",         "Syntactic"),
    ("a_word_ps",                "Sentence length",        "Syntactic"),
    ("a_adp_ps",                 "Preposition use",        "Syntactic"),
    # Cohesion axes (heading hidden in the condensed dim-list)
    ("as_UEnti_C",               "Entity richness",        "Cohesion"),
    ("ra_NNTo_C",                "Topic persistence",      "Cohesion"),
    ("BTopc10_S",                "Topic breadth",          "Cohesion"),
]

# Grade-band default features shown on the radar.
# Keys: inclusive grade ranges as (lo, hi) tuples.
# Values: ordered list of feature codes shown by default for that band.
# Users can add/remove features via the Features selector; these are the
# starting selection when a target grade is chosen.
_GRADE_2_3 = [
    "a_syll_pw",
    "perc_more_freq_words_morpho_family_affix_per_cw",
    "dale_chall_3000_coverage",
    "word_difficulty",
    "as_TreeH_C",
    "a_word_ps",
]
_GRADE_4_5 = _GRADE_2_3 + ["a_adp_ps"]
_GRADE_6_8 = _GRADE_4_5 + ["simp_ttr", "as_UEnti_C", "ra_NNTo_C", "BTopc10_S"]

GRADE_DEFAULT_FEATURES: dict[int, list[str]] = {
    2: _GRADE_2_3,
    3: _GRADE_2_3,
    4: _GRADE_4_5,
    5: _GRADE_4_5,
    6: _GRADE_6_8,
    7: _GRADE_6_8,
    8: _GRADE_6_8,
}


# ─── per-feature stats ──────────────────────────────────────────────────────


@dataclass
class FeatureStat:
    name: str
    mean: float
    std:  float
    corr: float
    sign: int
    abs_corr: float
    fit_a: float    # grade = a + b * z̃
    fit_b: float

    def z(self, raw: float) -> float:
        z = (float(raw) - self.mean) / (self.std or 1e-9)
        return float(np.clip(z, -Z_CLAMP, Z_CLAMP))

    def signed_z(self, raw: float) -> float:
        return self.sign * self.z(raw)

    def to_grade(self, raw: float) -> float:
        g = self.fit_a + self.fit_b * self.signed_z(raw)
        return float(min(RADAR_GRADE_MAX, max(RADAR_GRADE_MIN, g)))


# ─── scorer ─────────────────────────────────────────────────────────────────


class FeatureScorer:
    """Singleton; loads NCERT once and serves per-feature scoring."""

    def __init__(self, xlsx_path: Path = NCERT_XLSX) -> None:
        self.df = pd.read_excel(xlsx_path)
        # word_difficulty = 5.0 - mean_concreteness (not stored in the Excel;
        # derived here so _build() can compute its NCERT stats normally)
        if "word_difficulty" not in self.df.columns and "mean_concreteness" in self.df.columns:
            self.df["word_difficulty"] = 5.0 - pd.to_numeric(
                self.df["mean_concreteness"], errors="coerce"
            )
        self.stats: dict[str, FeatureStat] = {}
        # per-grade band per feature: {feat: {grade: (mean_z, sd_z)}}
        self.bands_z: dict[str, dict[int, tuple[float, float]]] = {}
        self._build()

    def _build(self) -> None:
        grades = self.df["grade"].astype(float).to_numpy()
        for code, _label, _heading in RADAR_FEATURES:
            if code not in self.df.columns:
                continue
            raw = pd.to_numeric(self.df[code], errors="coerce")
            mask = raw.notna()
            if mask.sum() < 5:
                continue
            vals = raw[mask].to_numpy(dtype=float)
            gv   = grades[mask.to_numpy()]
            mean = float(vals.mean())
            std  = float(vals.std(ddof=0)) or 1e-9
            try:
                r, _ = pearsonr(vals, gv)
                if not np.isfinite(r):
                    r = 0.0
            except Exception:
                r = 0.0
            sign  = 1 if r > 0 else (-1 if r < 0 else 0)
            # Build sign-corrected z over all NCERT stories.
            z = np.clip((vals - mean) / std, -Z_CLAMP, Z_CLAMP) * sign
            # Linear fit grade = a + b * z (one-feature regression)
            denom = float(((z - z.mean()) ** 2).sum()) or 1e-9
            b = float(((z - z.mean()) * (gv - gv.mean())).sum()) / denom
            a = float(gv.mean() - b * z.mean())
            self.stats[code] = FeatureStat(
                name=code, mean=mean, std=std, corr=float(r),
                sign=sign, abs_corr=abs(float(r)),
                fit_a=a, fit_b=b,
            )
            # Per-grade band in z-space (mapped to grade later)
            band: dict[int, tuple[float, float]] = {}
            for g in range(GRADE_MIN, GRADE_MAX + 1):
                m = (gv == g)
                if m.sum() == 0:
                    continue
                band[g] = (float(z[m].mean()), float(z[m].std(ddof=0)))
            self.bands_z[code] = band

    # ── public API ──────────────────────────────────────────────────────────

    def feature_to_grade(self, features: dict[str, float], code: str
                         ) -> Optional[float]:
        st = self.stats.get(code)
        v  = features.get(code)
        if st is None or v is None or not np.isfinite(v):
            return None
        return st.to_grade(float(v))

    def ncert_band(self, code: str, grade: int) -> Optional[dict]:
        band = self.bands_z.get(code, {}).get(grade)
        st = self.stats.get(code)
        if band is None or st is None:
            return None
        m, sd = band
        return {
            "lo":   float(min(RADAR_GRADE_MAX, max(RADAR_GRADE_MIN,
                          st.fit_a + st.fit_b * (m - sd)))),
            "mean": float(min(RADAR_GRADE_MAX, max(RADAR_GRADE_MIN,
                          st.fit_a + st.fit_b * m))),
            "hi":   float(min(RADAR_GRADE_MAX, max(RADAR_GRADE_MIN,
                          st.fit_a + st.fit_b * (m + sd)))),
            # Keep native sign-corrected z-space (mean ± SD) for strict
            # target/freeze constraints in the AI assistant prompt.
            "z_lo":   float(m - sd),
            "z_mean": float(m),
            "z_hi":   float(m + sd),
        }

    def score(self, features: dict[str, float],
              target_grade: Optional[int] = None) -> dict[str, dict]:
        """Per-feature scoring payload for the radar.

        Returns ``{feature_code: {label, heading, grade_continuous,
                                   raw_value, z, ncert_band: {lo, mean, hi}}}``
        """
        out: dict[str, dict] = {}
        for code, label, heading in RADAR_FEATURES:
            st = self.stats.get(code)
            v  = features.get(code)
            entry: dict = {
                "label":            label,
                "heading":          heading,
                "raw_value":        None if v is None else round(float(v), 4),
                "z":                None,
                "grade_continuous": None,
                "ncert_band":       None,
            }
            if st is not None and v is not None and np.isfinite(v):
                entry["z"] = round(st.signed_z(float(v)), 3)
                entry["grade_continuous"] = round(st.to_grade(float(v)), 2)
            if target_grade is not None:
                entry["ncert_band"] = self.ncert_band(code, int(target_grade))
            out[code] = entry
        return out


# ── singleton ────────────────────────────────────────────────────────────────


_SINGLETON: Optional[FeatureScorer] = None


def get_feature_scorer() -> FeatureScorer:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = FeatureScorer()
    return _SINGLETON
