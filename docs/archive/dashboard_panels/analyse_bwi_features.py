"""Compute the three BWI features on all 172 NCERT stories and run a
correlation / importance analysis against grade.

Features
--------
  bwi_zipf_mean
      Mean BWI Zipf over content tokens (NOUN/VERB/ADJ/ADV, non-entity,
      alphabetic, len>=2, lemma lower-cased).  Tokens missing from the
      BWI table get Zipf = 0.0 (treated as "below the BWI sample's
      detection floor"), keeping the denominator fixed.

  bwi_low_freq_ratio_under_3
      Proportion of content tokens whose BWI Zipf is strictly below
      3.0 (rare in Indian-context Wikipedia English).  Missing tokens
      satisfy this (Zipf = 0.0 < 3.0).

  bwi_minus_general_zipf_mean
      Mean of (bwi_zipf - wordfreq_zipf) over content tokens.  Positive
      values = relatively more common in BWI than in general English
      (the ``panchayat``/``mango`` axis); negative = less common in BWI.

Existing analogues pulled from the NCERT xlsx for head-to-head
comparison:
  * log_word_frequency_zipf        — general-English mean Zipf
  * low_freq_ratio_zipf_under_3    — general-English low-freq ratio
  * dale_chall_3000_coverage       — Dale-Chall easy-word coverage
  * oxford_5000_coverage           — Oxford 5000 coverage

Reports written to ``Teacher's Dashboard/scripts/bwi_analysis.out``:
  1. Pearson + Spearman with grade for every candidate.
  2. Per-grade means + SDs.
  3. Partial correlation: each BWI feature with grade, controlling
     for its general-English analogue.
  4. Random-Forest grade-classifier feature-importance ranking with
     the BWI features dropped in alongside everything else.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_THIS            = Path(__file__).resolve()
# scripts/.../analyse_bwi_features.py -> parents[2] = .../Readability
READABILITY_ROOT = _THIS.parents[2]
DATA_ROOT        = READABILITY_ROOT / "data"
NCERT_XLSX       = DATA_ROOT / "NCERT_data_features_eng_extended.xlsx"
BWI_PARQ         = DATA_ROOT / "d9_cache" / "bwi_word_freq.parquet"
OUT_FP           = _THIS.parent / "bwi_analysis.out"

# Content POS tags spaCy will report (Universal POS).
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
LOW_FREQ_THRESHOLD = 3.0


def _load_bwi() -> dict[str, float]:
    if not BWI_PARQ.exists():
        sys.exit(f"BWI parquet missing: {BWI_PARQ}\n"
                 f"Run scripts/build_bwi_frequency.py first.")
    df = pd.read_parquet(BWI_PARQ)
    return dict(zip(df["lemma"], df["zipf_bwi"]))


def _compute_features(texts: list[str], bwi_zipf: dict[str, float]
                      ) -> pd.DataFrame:
    import spacy
    from wordfreq import zipf_frequency

    # Match the build pipeline: tok2vec + tagger + attribute_ruler +
    # lemmatizer.  We DO want NER here (to skip entities) so we keep
    # the default pipeline.
    nlp = spacy.load("en_core_web_sm")

    rows = []
    for doc in nlp.pipe(texts, batch_size=32):
        ent_tok_ids = {t.i for ent in doc.ents for t in ent}
        bwi_z_vals: list[float] = []
        gen_z_vals: list[float] = []
        for tok in doc:
            if tok.i in ent_tok_ids:
                continue
            if tok.pos_ not in CONTENT_POS:
                continue
            if not tok.is_alpha:
                continue
            lemma = tok.lemma_.lower()
            if len(lemma) < 2:
                continue
            bwi_z_vals.append(bwi_zipf.get(lemma, 0.0))
            gen_z_vals.append(float(zipf_frequency(lemma, "en")))

        n = len(bwi_z_vals)
        if n == 0:
            rows.append((0.0, 0.0, 0.0, 0))
            continue
        bwi_mean   = float(np.mean(bwi_z_vals))
        low_ratio  = float(sum(1 for z in bwi_z_vals
                               if z < LOW_FREQ_THRESHOLD) / n)
        delta_mean = float(np.mean([b - g for b, g in
                                    zip(bwi_z_vals, gen_z_vals)]))
        rows.append((bwi_mean, low_ratio, delta_mean, n))

    return pd.DataFrame(rows, columns=[
        "bwi_zipf_mean",
        "bwi_low_freq_ratio_under_3",
        "bwi_minus_general_zipf_mean",
        "n_content_tokens",
    ])


def _correlation_report(df: pd.DataFrame, cols: list[str],
                        y: pd.Series, label: str) -> str:
    from scipy.stats import pearsonr, spearmanr
    out: list[str] = [f"\n=== {label} ===",
                      f"  {'feature':32s} {'Pearson':>10s} {'Spearman':>10s}"
                      f" {'p_p':>9s} {'p_s':>9s}"]
    for c in cols:
        x = df[c]
        mask = x.notna() & y.notna()
        if mask.sum() < 5:
            out.append(f"  {c:32s} (insufficient n)")
            continue
        pr, ppp = pearsonr(x[mask], y[mask])
        sr, pss = spearmanr(x[mask], y[mask])
        out.append(f"  {c:32s} {pr:>+10.3f} {sr:>+10.3f}"
                   f" {ppp:>9.2e} {pss:>9.2e}")
    return "\n".join(out)


def _per_grade_table(df: pd.DataFrame, cols: list[str],
                     grade: pd.Series) -> str:
    out: list[str] = ["\n=== Per-grade means (SD in parens) ==="]
    grades = sorted(int(g) for g in grade.unique())
    header = "  " + "feature".ljust(32) + " ".join(
        f"G{g:>1}".rjust(13) for g in grades)
    out.append(header)
    for c in cols:
        cells = []
        for g in grades:
            sub = df[grade == g][c].dropna()
            if len(sub) == 0:
                cells.append("       —     ")
                continue
            cells.append(f"{sub.mean():>6.3f}({sub.std(ddof=0):4.2f})")
        out.append(f"  {c:32s} " + " ".join(cells))
    return "\n".join(out)


def _partial_correlation_report(df: pd.DataFrame,
                                pairs: list[tuple[str, str]],
                                grade: pd.Series) -> str:
    """For each (target, control) pair: compute partial Pearson
    correlation of target with grade, controlling for control."""
    from scipy.stats import pearsonr
    out = ["\n=== Partial correlation with grade (controlling for control) ==="]
    out.append(f"  {'target':32s} {'control':32s}"
               f" {'r_partial':>10s} {'r_raw':>10s}  drop?")
    for target, control in pairs:
        x = pd.to_numeric(df[target], errors="coerce")
        z = pd.to_numeric(df[control], errors="coerce")
        y = pd.to_numeric(grade,        errors="coerce")
        mask = x.notna() & z.notna() & y.notna()
        if mask.sum() < 10:
            out.append(f"  {target:32s} {control:32s}  (n<10 after NaN drop)")
            continue
        x, z, y = x[mask].to_numpy(), z[mask].to_numpy(), y[mask].to_numpy()
        if np.std(x) == 0 or np.std(z) == 0:
            out.append(f"  {target:32s} {control:32s}  (zero variance)")
            continue
        bx = np.polyfit(z, x, 1)
        by = np.polyfit(z, y, 1)
        rx = x - (bx[0] * z + bx[1])
        ry = y - (by[0] * z + by[1])
        rp, _  = pearsonr(rx, ry)
        raw, _ = pearsonr(x, y)
        verdict = "redundant" if abs(rp) < 0.20 and abs(raw) > 0.3 else "adds signal"
        out.append(f"  {target:32s} {control:32s}"
                   f" {rp:>+10.3f} {raw:>+10.3f}  {verdict}  (n={mask.sum()})")
    return "\n".join(out)


def _rf_importance(df: pd.DataFrame, feat_cols: list[str],
                   grade: pd.Series) -> str:
    """Train a single RF on the union of features and report importances.

    Mirrors the dashboard's RF (class-weight balanced, 500 trees) but
    without nested CV — this is for "would the classifier pick it up?"
    sanity, not for grade prediction itself.  Includes a permutation-
    importance pass since impurity-based importances bias toward
    high-cardinality features.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(42)

    sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1) & grade.notna()
    if mask.sum() < len(df):
        print(f"[bwi-an] RF: dropped {len(df) - mask.sum()} row(s) "
              f"with NaN in baseline cols")
    X = sub[mask].to_numpy()
    y = grade[mask].astype(int).to_numpy()
    X = StandardScaler().fit_transform(X)
    rf = RandomForestClassifier(n_estimators=500, max_depth=None,
                                min_samples_leaf=2, max_features="sqrt",
                                class_weight="balanced", n_jobs=-1,
                                random_state=42)
    rf.fit(X, y)
    imp = rf.feature_importances_

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(
            rf, X, y, n_repeats=20, random_state=42, n_jobs=-1,
        )

    rows = sorted(zip(feat_cols, imp, perm.importances_mean,
                      perm.importances_std),
                  key=lambda r: -r[2])
    out = ["\n=== Random-Forest feature importance "
           "(all features standardised, n_estimators=500) ==="]
    out.append(f"  {'feature':32s} {'impurity':>10s}"
               f" {'perm_mean':>10s} {'perm_sd':>10s}  rank")
    for i, (c, imp_i, pm, ps) in enumerate(rows, 1):
        out.append(f"  {c:32s} {imp_i:>10.4f}"
                   f" {pm:>+10.4f} {ps:>10.4f}  #{i}")
    return "\n".join(out)


def main() -> None:
    print(f"[bwi-an] loading BWI Zipf table: {BWI_PARQ}")
    bwi_zipf = _load_bwi()
    print(f"[bwi-an]   {len(bwi_zipf):,} lemmas loaded")

    print(f"[bwi-an] loading NCERT corpus: {NCERT_XLSX}")
    ncert = pd.read_excel(NCERT_XLSX)
    print(f"[bwi-an]   {len(ncert)} stories, grades "
          f"{sorted(ncert['grade'].unique())}")

    print("[bwi-an] computing BWI features on all NCERT stories...")
    feats = _compute_features(ncert["content"].astype(str).tolist(), bwi_zipf)

    # Pull existing frequency / coverage / AoA analogues from the xlsx.
    # ``a_subtlex_us_zipf_pw`` is LFTK's SubtlexUS Zipf per word — the
    # general-English frequency baseline that bwi_zipf_mean directly
    # competes with.  Dale-Chall and Kuperman/Brysbaert AoA are the
    # other natural competitors.
    baseline_cols = [
        "a_subtlex_us_zipf_pw",      # LFTK SubtlexUS Zipf per word (general English)
        "a_subtlex_us_zipf_ps",      # same, per sentence
        "WRDFRQc",                    # CohMetrix CELEX freq, content
        "dale_chall_3000_coverage",   # easy-word coverage (curated)
        "a_bry_pw",                   # Brysbaert AoA per word
        "a_kup_pw",                   # Kuperman AoA per word
    ]
    baseline_cols = [c for c in baseline_cols if c in ncert.columns]
    print(f"[bwi-an]   baselines available: {baseline_cols}")

    out_df = pd.concat([
        ncert[["grade", *baseline_cols]].reset_index(drop=True),
        feats,
    ], axis=1)

    new_cols = ["bwi_zipf_mean",
                "bwi_low_freq_ratio_under_3",
                "bwi_minus_general_zipf_mean"]

    lines = [f"BWI feature analysis  ·  n={len(out_df)}  "
             f"·  BWI vocab={len(bwi_zipf):,}"]
    lines.append(_correlation_report(out_df, new_cols + baseline_cols,
                                     out_df["grade"],
                                     "Pearson + Spearman with NCERT grade"))
    lines.append(_per_grade_table(out_df, new_cols + baseline_cols,
                                  out_df["grade"]))
    # Partial-correlation pairs: each (target, control) tests whether
    # the BWI feature adds signal *beyond* its closest existing
    # analogue.  bwi_zipf_mean vs general-English Zipf;
    # bwi_low_freq_ratio_under_3 vs Dale-Chall coverage (both
    # vocab-band signals); bwi_minus_general_zipf_mean controlling for
    # general-English Zipf is the "Indian-context specificity" test.
    candidate_pairs = [
        ("bwi_zipf_mean",                "a_subtlex_us_zipf_pw"),
        ("bwi_zipf_mean",                "a_kup_pw"),
        ("bwi_low_freq_ratio_under_3",   "dale_chall_3000_coverage"),
        ("bwi_low_freq_ratio_under_3",   "a_kup_pw"),
        ("bwi_minus_general_zipf_mean",  "a_subtlex_us_zipf_pw"),
        ("bwi_minus_general_zipf_mean",  "a_kup_pw"),
    ]
    pairs = [(t, c) for t, c in candidate_pairs
             if c in out_df.columns and t in out_df.columns]
    lines.append(_partial_correlation_report(out_df, pairs,
                                             out_df["grade"]))
    lines.append(_rf_importance(out_df,
                                new_cols + baseline_cols,
                                out_df["grade"]))

    report = "\n".join(lines)
    print(report)
    OUT_FP.write_text(report)
    print(f"\n[bwi-an] wrote report to {OUT_FP}")
    out_csv = OUT_FP.with_suffix(".csv")
    out_df.to_csv(out_csv, index=False)
    print(f"[bwi-an] wrote per-story features to {out_csv}")


if __name__ == "__main__":
    main()
