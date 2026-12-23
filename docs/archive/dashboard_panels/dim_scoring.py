"""Dimension scoring on top of the NCERT distribution.

Given an input story's feature dict (from
``feature_extractor.FeatureExtractor.extract``), produce a per-dimension
grade-equivalent and the NCERT band (mean ± SD per grade) used to shade
the radar plot.

Aggregation method (recommended in radarplot.md):

    1. z-score each feature against the **whole NCERT distribution**
    2. multiply by ``sign(corr(feature, grade))`` so positive z-scores
       always mean "more grade-like"
    3. per-dimension aggregate as ``Σ |corr| · z̃ / Σ |corr|`` —
       correlation-weighted, so noisy features get downweighted
    4. fit ``grade ~ a + b · Z_dim`` on NCERT once at startup; use this
       to map any aggregated Z to a grade in (≈ 1.5 .. 8.5)
    5. NCERT band at grade *g* per dim = mean ± SD of Z_dim across all
       NCERT stories of grade *g*, then mapped through the linear fit.

The aggregator is robust to missing features (an input story dict that
omits some features just contributes 0 weight there).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .feature_extractor import FEATURE_TAXONOMY


# ─── config ──────────────────────────────────────────────────────────────────

HERE       = Path(__file__).resolve().parent   # …/dashboard/
REPO_ROOT  = HERE.parent                       # …/teachers-dashboard/
NCERT_XLSX = REPO_ROOT / "data" / "NCERT_data_features_eng_extended.xlsx"

# Radar axis bounds.  We give 0.5 grade of headroom either side so a
# grade-2 story doesn't sit on the wall and a grade-8 story isn't pinned
# to the rim.
RADAR_GRADE_MIN = 1.5
RADAR_GRADE_MAX = 8.5
# Hard grade clamp for the per-dim "nearest grade" pill at the bottom.
GRADE_MIN, GRADE_MAX = 2, 8

# Z-score outlier clamp.  Anything beyond ±3 standard deviations from
# the NCERT mean is rounded back — protects against pathological input.
Z_CLAMP = 3.0


# ─── per-feature stats ───────────────────────────────────────────────────────


@dataclass
class FeatureStat:
    """Pre-computed stats for one feature across the NCERT distribution."""
    name: str
    mean: float
    std:  float
    corr: float   # pearson r vs grade
    sign: int     # +1 / -1 / 0
    abs_corr: float


def _feature_stats(df: pd.DataFrame, feature: str) -> Optional[FeatureStat]:
    if feature not in df.columns:
        return None
    series = pd.to_numeric(df[feature], errors="coerce")
    mask   = series.notna()
    if mask.sum() < 5:
        return None
    vals    = series[mask].to_numpy(dtype=float)
    grades  = df.loc[mask, "grade"].to_numpy(dtype=float)
    mean    = float(vals.mean())
    std     = float(vals.std(ddof=0)) or 1e-9
    if vals.std() < 1e-12:
        corr = 0.0  # constant feature
    else:
        try:
            r, _ = pearsonr(vals, grades)
            corr = float(r) if np.isfinite(r) else 0.0
        except Exception:
            corr = 0.0
    sign     = 1 if corr > 0 else (-1 if corr < 0 else 0)
    abs_corr = abs(corr)
    return FeatureStat(feature, mean, std, corr, sign, abs_corr)


# ─── scorer ──────────────────────────────────────────────────────────────────


class DimScorer:
    """Singleton; load once at startup, then ``score`` is fast."""

    def __init__(self, xlsx_path: Path = NCERT_XLSX) -> None:
        self.xlsx_path = xlsx_path
        self.df = pd.read_excel(xlsx_path)
        self.feature_stats: dict[str, FeatureStat] = {}
        self.dim_per_story_z: dict[str, np.ndarray] = {}
        # linear fit: grade = a + b * Z_dim   per dim
        self.dim_fit: dict[str, tuple[float, float]] = {}
        # NCERT band per (dim, grade): (mean_Z, sd_Z)
        self.bands_z: dict[str, dict[int, tuple[float, float]]] = {}
        self._build()

    # ── one-time build ──────────────────────────────────────────────────────

    def _build(self) -> None:
        # 1. per-feature stats
        for dim, feats in FEATURE_TAXONOMY.items():
            for f in feats:
                stat = _feature_stats(self.df, f)
                if stat is not None:
                    self.feature_stats[f] = stat
        # 2. per-story aggregated Z per dim (on NCERT itself)
        for dim, feats in FEATURE_TAXONOMY.items():
            stats = [self.feature_stats[f] for f in feats
                     if f in self.feature_stats]
            if not stats:
                continue
            Z = np.zeros(len(self.df), dtype=float)
            W = 0.0
            for s in stats:
                series = pd.to_numeric(self.df[s.name], errors="coerce")
                z = (series.to_numpy(dtype=float) - s.mean) / s.std
                z = np.clip(z, -Z_CLAMP, Z_CLAMP)
                z = np.where(np.isfinite(z), z, 0.0)
                Z += s.abs_corr * s.sign * z
                W += s.abs_corr
            self.dim_per_story_z[dim] = Z / (W if W > 0 else 1.0)

        # 3. linear fit: grade = a + b * Z_dim  (one regression per dim)
        grades = self.df["grade"].to_numpy(dtype=float)
        for dim, Z in self.dim_per_story_z.items():
            valid = np.isfinite(Z) & np.isfinite(grades)
            if valid.sum() < 5:
                self.dim_fit[dim] = (5.0, 0.0)
                continue
            zv = Z[valid]
            gv = grades[valid]
            denom = float(((zv - zv.mean()) ** 2).sum()) or 1e-9
            b = float(((zv - zv.mean()) * (gv - gv.mean())).sum()) / denom
            a = float(gv.mean() - b * zv.mean())
            self.dim_fit[dim] = (a, b)

        # 4. NCERT band per (dim, grade): mean ± SD of Z within that grade
        for dim, Z in self.dim_per_story_z.items():
            self.bands_z[dim] = {}
            for g in range(GRADE_MIN, GRADE_MAX + 1):
                mask = grades == g
                if mask.sum() == 0:
                    continue
                vals = Z[mask]
                self.bands_z[dim][g] = (float(vals.mean()),
                                        float(vals.std(ddof=0)))

    # ── public API ──────────────────────────────────────────────────────────

    def aggregate_z(self, features: dict[str, float], dim: str) -> Optional[float]:
        """Sign-corrected, correlation-weighted z-mean for the input."""
        stats = [self.feature_stats[f] for f in FEATURE_TAXONOMY[dim]
                 if f in self.feature_stats]
        if not stats:
            return None
        num, denom = 0.0, 0.0
        for s in stats:
            v = features.get(s.name)
            if v is None or not np.isfinite(v):
                continue
            z = (v - s.mean) / s.std
            z = float(np.clip(z, -Z_CLAMP, Z_CLAMP))
            num   += s.abs_corr * s.sign * z
            denom += s.abs_corr
        return (num / denom) if denom > 0 else None

    def z_to_grade(self, dim: str, z: float) -> float:
        a, b = self.dim_fit.get(dim, (5.0, 0.0))
        g = a + b * z
        return float(min(RADAR_GRADE_MAX, max(RADAR_GRADE_MIN, g)))

    def grade_to_round(self, g: float) -> int:
        return int(min(GRADE_MAX, max(GRADE_MIN, round(g))))

    def ncert_band(self, dim: str, grade: int) -> Optional[dict]:
        """Return ``{lo, mean, hi}`` in radar grade-units for the NCERT
        distribution at ``grade`` on this dimension."""
        band = self.bands_z.get(dim, {}).get(grade)
        if band is None:
            return None
        m, sd = band
        return {
            "lo":   self.z_to_grade(dim, m - sd),
            "mean": self.z_to_grade(dim, m),
            "hi":   self.z_to_grade(dim, m + sd),
            # Keep native z-space too for mathematically constrained prompting.
            "z_lo":   float(m - sd),
            "z_mean": float(m),
            "z_hi":   float(m + sd),
        }

    def score_text(self, features: dict[str, float],
                   target_grade: Optional[int] = None
                   ) -> dict[str, dict]:
        """Per-dimension scoring summary.

        Returns ``{D1: {z, grade_continuous, grade_rounded,
                        n_features_used, n_features_total,
                        ncert_band: {lo, mean, hi} or None}, ...}``.
        ``ncert_band`` is only filled when ``target_grade`` is given.
        """
        out: dict[str, dict] = {}
        for dim, feats in FEATURE_TAXONOMY.items():
            z = self.aggregate_z(features, dim)
            stats_in_dim = sum(1 for f in feats if f in self.feature_stats)
            entry: dict = {
                "z":                None if z is None else round(z, 3),
                "grade_continuous": None if z is None else round(self.z_to_grade(dim, z), 2),
                "grade_rounded":    None if z is None else self.grade_to_round(self.z_to_grade(dim, z)),
                "n_features_used":  sum(
                    1 for f in feats
                    if f in self.feature_stats
                    and features.get(f) is not None
                    and np.isfinite(features.get(f, np.nan))
                ),
                "n_features_total": stats_in_dim,
                "ncert_band":       (self.ncert_band(dim, int(target_grade))
                                     if target_grade is not None else None),
            }
            out[dim] = entry
        return out


# ─── singleton ───────────────────────────────────────────────────────────────


_SCORER: Optional[DimScorer] = None


def get_scorer() -> DimScorer:
    global _SCORER
    if _SCORER is None:
        _SCORER = DimScorer()
    return _SCORER
