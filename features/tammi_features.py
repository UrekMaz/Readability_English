"""
TAMMI features (corrected port).
================================

Reimplements the public TAMMI 2.0 notebook
(``Tammi_simp_morpholex_batch_github.ipynb``) as a single
``compute_tammi(text) -> dict[str, float]`` function with the following
bug fixes against the upstream code:

  (1) ``if val[3] or val[5] >= 1:``  ->  ``if val[3] >= 1 or val[5] >= 1:``
      Operator-precedence bug: original treats ``val[3]`` as boolean.
      Functionally equivalent for int-typed counts, fixed for clarity.

  (2) MCI formula  ((msv + uniq) / N - 1)  ->  ((msv + uniq) / (N - 1))
      Brezina & Pallotti (2019) define MCI with N-1 in the denominator
      (corpus subsets minus 1).  The upstream parenthesisation produces
      a "/ N - 1" which is incorrect.  Guarded with safe_divide.

  (3) Derivational-window loop reads stale ``val``.
      Original loop:
            try:
                morph_dict[word]            # result discarded!
                affix_per_window.append(val[68])     # 'val' is whatever
                ...                                  # was last assigned
                                                     # outside this loop
      Fix: capture the value with ``val = morph_dict[word]`` so each
      iteration uses the right entry.  On ``Bolivia-adv.txt`` this fix
      changes ``msv_deriv`` from 0.0 to a non-degenerate value.

The 42-feature column inventory matches the metadata Excel exactly.

Source dataset:
    features/resources/morpholex_en.csv   # ~70K rows
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Optional

import spacy

# ---------------------------------------------------------------------------
# Data path / singletons
# ---------------------------------------------------------------------------

_MORPH_DICT_CSV = Path(__file__).resolve().parent / "resources" / "morpholex_en.csv"

_NLP = spacy.load("en_core_web_sm")
_STOPWORDS = spacy.lang.en.stop_words.STOP_WORDS


@lru_cache(maxsize=1)
def _load_morph_dict() -> dict:
    """Load the MorphoLex CSV into ``{word: list_of_75_typed_fields}``."""
    if not _MORPH_DICT_CSV.exists():
        raise FileNotFoundError(
            f"TAMMI MorphoLex CSV missing at {_MORPH_DICT_CSV}. "
            "Restore features/resources/ from git."
        )
    md: dict[str, list] = {}
    with open(_MORPH_DICT_CSV, mode="r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            # The CSV has 76 columns: word + 75 fields.  Slice [1:76]
            # so val[0..74] aligns with the upstream notebook indices.
            md[row[0]] = row[1:76]
    # Convert numeric fields to float in-place (preserves '' for missing).
    for k, vals in md.items():
        out = []
        for v in vals:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(v)
        md[k] = out
    return md


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


# ---------------------------------------------------------------------------
# Output column order (canonical, from TAMMI metadata Excel)
# ---------------------------------------------------------------------------

TAMMI_FEATURES: tuple[str, ...] = (
    "Inflected_Tokens", "Derivational_Tokens", "Tokens_w_Prefixes",
    "Tokens_w_Affixes", "Compounds",
    "number_prefixes_per_cw", "number_roots_per_cw", "number_suffixes_per_cw",
    "number_affixes_per_cw", "num_roots_affixes_per_cw",
    "num_morphemes_per_cw",
    "perc_more_freq_words_morpho_family_prefix_per_cw",
    "prefix_family_size_per_cw",
    "prefix_freq_per_cw", "prefix_log_freq_per_cw",
    "prefix_len_per_cw", "prefix_in_hapax_per_cw", "hapax_in_prefix_per_cw",
    "perc_more_freq_words_morpho_family_root",
    "root_family_size_per_cw",
    "root_freq_per_cw", "root_log_freq_per_cw",
    "perc_more_freq_words_morpho_family_suffix_per_cw",
    "suffix_family_size_per_cw",
    "suffix_freq_per_cw", "suffix_log_freq_per_cw",
    "suffix_len_per_cw", "suffix_in_hapax_per_cw", "hapax_in_suffix_per_cw",
    "perc_more_freq_words_morpho_family_affix_per_cw",
    "affix_family_size_per_cw",
    "affix_freq_per_cw", "affix_log_freq_per_cw",
    "affix_len_per_cw", "affix_in_hapax_per_cw", "hapax_in_affix_per_cw",
    "mean_subset_inflectional_variety_10",
    "inflectional_TTR_10",
    "inflectional_MCI_10",
    "mean_subset_derivational_variety_10",
    "derivational_TTR_10",
    "derivational_MCI_10",
)


# ---------------------------------------------------------------------------
# Column-index groups (mirror the upstream notebook)
# ---------------------------------------------------------------------------

# Indices into val[] are 0-based and reference CSV columns 1..75
# (val[0] = POS tag string, val[3] = #prefixes, val[4] = #roots, val[5] = #suffixes).
_PREFIX_PFMF_IDX   = (7, 14, 21)
_PREFIX_FAMSZ_IDX  = (8, 15, 22)
_PREFIX_FREQ_IDX   = (9, 16, 23)
_PREFIX_LOGF_IDX   = (10, 17, 24)
_PREFIX_LEN_IDX    = (11, 18, 25)
_PREFIX_INHX_IDX   = (12, 19, 26)
_HAPAX_INPRE_IDX   = (13, 20, 27)

_ROOT_PFMF_IDX     = (28, 32, 36)
_ROOT_FAMSZ_IDX    = (29, 33, 37)
_ROOT_FREQ_IDX     = (30, 34, 38)
_ROOT_LOGF_IDX     = (31, 35, 39)

_SUFFIX_PFMF_IDX   = (40, 47, 54, 61)
_SUFFIX_FAMSZ_IDX  = (41, 48, 55, 62)
_SUFFIX_FREQ_IDX   = (42, 49, 56, 63)
_SUFFIX_LOGF_IDX   = (43, 50, 57, 64)
_SUFFIX_LEN_IDX    = (44, 51, 58, 65)
_SUFFIX_INHX_IDX   = (45, 52, 59, 66)
_HAPAX_INSUF_IDX   = (46, 53, 60, 67)

# "affix" = prefix + suffix slots
_AFFIX_PFMF_IDX    = _PREFIX_PFMF_IDX  + _SUFFIX_PFMF_IDX
_AFFIX_FAMSZ_IDX   = _PREFIX_FAMSZ_IDX + _SUFFIX_FAMSZ_IDX
_AFFIX_FREQ_IDX    = _PREFIX_FREQ_IDX  + _SUFFIX_FREQ_IDX
_AFFIX_LOGF_IDX    = _PREFIX_LOGF_IDX  + _SUFFIX_LOGF_IDX
_AFFIX_LEN_IDX     = _PREFIX_LEN_IDX   + _SUFFIX_LEN_IDX
_AFFIX_INHX_IDX    = _PREFIX_INHX_IDX  + _SUFFIX_INHX_IDX
_HAPAX_INAFF_IDX   = _HAPAX_INPRE_IDX  + _HAPAX_INSUF_IDX

_DERIV_AFFIX_LABEL_IDX = (68, 69, 70, 71, 72, 73, 74)


# ---------------------------------------------------------------------------
# Per-text computation
# ---------------------------------------------------------------------------

def _list_windows(L: list, n: int):
    for i in range(0, len(L), n):
        yield L[i:i + n]


def compute_tammi(text: str) -> dict[str, float]:
    """Compute all 42 TAMMI morphological features for *text*.

    Input may be in any case; TAMMI lowercases internally because the
    MorphoLex dictionary is keyed by lowercase orthographic word.
    """
    md = _load_morph_dict()
    doc = _NLP(text.lower())

    cw: list[str] = []
    inflections: list[str] = []

    tokens_w_inflections: list[int] = []
    tokens_w_derivations: list[int] = []
    tokens_w_prefixes:    list[int] = []
    tokens_w_suffixes:    list[int] = []
    compounds:            list[int] = []

    num_prefix: list[float] = []
    num_root:   list[float] = []
    num_suffix: list[float] = []
    num_affix:  list[float] = []
    num_root_affix: list[float] = []

    prefix_PFMF=[]; prefix_fam_size=[]; prefix_freq=[]; prefix_log_freq=[]
    prefix_len=[];  prefix_in_hapax=[]; hapax_in_prefix=[]
    root_PFMF=[];   root_fam_size=[];   root_freq=[];   root_log_freq=[]
    suffix_PFMF=[]; suffix_fam_size=[]; suffix_freq=[]; suffix_log_freq=[]
    suffix_len=[];  suffix_in_hapax=[]; hapax_in_suffix=[]
    affix_PFMF=[];  affix_fam_size=[];  affix_freq=[];  affix_log_freq=[]
    affix_len=[];   affix_in_hapax=[];  hapax_in_affix=[]

    for tok in doc:
        if tok.is_stop or not tok.is_alpha:
            continue
        cw.append(tok.text)

        # inflections (spaCy lemma diff)
        if len(tok.text) > len(tok.lemma_):
            inflect = tok.text.replace(tok.lemma_, "")
            inflections.append(inflect)
        else:
            inflections.append("")
        if tok.text != tok.lemma_:
            tokens_w_inflections.append(1)

        val = md.get(tok.text)
        if val is None:
            continue

        # Defensive: make sure val has the expected length (75).
        if len(val) < 75:
            continue

        try:
            # ----- FIX #1: operator precedence -----
            if (val[3] >= 1) or (val[5] >= 1):
                tokens_w_derivations.append(1)
            if val[3] >= 1: tokens_w_prefixes.append(1)
            if val[5] >= 1: tokens_w_suffixes.append(1)
            if val[4] > 1:  compounds.append(1)

            num_prefix.append(val[3]); num_root.append(val[4]); num_suffix.append(val[5])
            num_affix.extend([val[3], val[5]])
            num_root_affix.extend([val[4], val[3], val[5]])

            for i in _PREFIX_PFMF_IDX:  prefix_PFMF.append(val[i])
            for i in _PREFIX_FAMSZ_IDX: prefix_fam_size.append(val[i])
            for i in _PREFIX_FREQ_IDX:  prefix_freq.append(val[i])
            for i in _PREFIX_LOGF_IDX:  prefix_log_freq.append(val[i])
            for i in _PREFIX_LEN_IDX:   prefix_len.append(val[i])
            for i in _PREFIX_INHX_IDX:  prefix_in_hapax.append(val[i])
            for i in _HAPAX_INPRE_IDX:  hapax_in_prefix.append(val[i])
            for i in _ROOT_PFMF_IDX:    root_PFMF.append(val[i])
            for i in _ROOT_FAMSZ_IDX:   root_fam_size.append(val[i])
            for i in _ROOT_FREQ_IDX:    root_freq.append(val[i])
            for i in _ROOT_LOGF_IDX:    root_log_freq.append(val[i])
            for i in _SUFFIX_PFMF_IDX:  suffix_PFMF.append(val[i])
            for i in _SUFFIX_FAMSZ_IDX: suffix_fam_size.append(val[i])
            for i in _SUFFIX_FREQ_IDX:  suffix_freq.append(val[i])
            for i in _SUFFIX_LOGF_IDX:  suffix_log_freq.append(val[i])
            for i in _SUFFIX_LEN_IDX:   suffix_len.append(val[i])
            for i in _SUFFIX_INHX_IDX:  suffix_in_hapax.append(val[i])
            for i in _HAPAX_INSUF_IDX:  hapax_in_suffix.append(val[i])
            for i in _AFFIX_PFMF_IDX:   affix_PFMF.append(val[i])
            for i in _AFFIX_FAMSZ_IDX:  affix_fam_size.append(val[i])
            for i in _AFFIX_FREQ_IDX:   affix_freq.append(val[i])
            for i in _AFFIX_LOGF_IDX:   affix_log_freq.append(val[i])
            for i in _AFFIX_LEN_IDX:    affix_len.append(val[i])
            for i in _AFFIX_INHX_IDX:   affix_in_hapax.append(val[i])
            for i in _HAPAX_INAFF_IDX:  hapax_in_affix.append(val[i])
        except (IndexError, TypeError):
            pass

    length = len(cw)

    # -------------- Basic counts (11) --------------
    out: list[float] = []
    out.append(_safe_div(len(tokens_w_inflections), length))
    out.append(_safe_div(len(tokens_w_derivations), length))
    out.append(_safe_div(len(tokens_w_prefixes),    length))
    out.append(_safe_div(len(tokens_w_suffixes),    length))
    out.append(_safe_div(len(compounds),            length))
    out.append(_safe_div(sum(num_prefix),           length))
    out.append(_safe_div(sum(num_root),             length))
    out.append(_safe_div(sum(num_suffix),           length))
    out.append(_safe_div(sum(num_affix),            length))
    out.append(_safe_div(sum(num_root_affix),       length))
    num_root_affix_inflec = tokens_w_inflections + num_root_affix
    out.append(_safe_div(len(num_root_affix_inflec), length))

    # -------------- MorphoLex per-cw means (25) --------------
    def per_cw(vec: list) -> float:
        filtered = [x for x in vec if x not in ("", None)]
        return _safe_div(sum(filtered), length)

    out.extend([
        per_cw(prefix_PFMF), per_cw(prefix_fam_size), per_cw(prefix_freq),
        per_cw(prefix_log_freq), per_cw(prefix_len),
        per_cw(prefix_in_hapax), per_cw(hapax_in_prefix),
        per_cw(root_PFMF), per_cw(root_fam_size),
        per_cw(root_freq), per_cw(root_log_freq),
        per_cw(suffix_PFMF), per_cw(suffix_fam_size), per_cw(suffix_freq),
        per_cw(suffix_log_freq), per_cw(suffix_len),
        per_cw(suffix_in_hapax), per_cw(hapax_in_suffix),
        per_cw(affix_PFMF), per_cw(affix_fam_size), per_cw(affix_freq),
        per_cw(affix_log_freq), per_cw(affix_len),
        per_cw(affix_in_hapax), per_cw(hapax_in_affix),
    ])

    # -------------- Inflectional MCI block (3) --------------
    mw10 = list(_list_windows(inflections, 10))
    inflec_types = [len(set(w)) - 1 for w in mw10]  # -1 to drop "" placeholder
    inflec_tokens = [len(w) for w in mw10]
    inflec_subset = [len(set(w)) for w in mw10]
    ttr_per_win = [_safe_div(t, n) for t, n in zip(inflec_types, inflec_tokens)]
    inflec_ttr = _safe_div(sum(ttr_per_win), len(ttr_per_win))
    msv_inflec = _safe_div(sum(inflec_subset), len(inflec_subset))

    flat_inflec = sum(mw10, [])
    inflec_counter = Counter(flat_inflec)
    uniq_inflec = sum(1 for v in flat_inflec if inflec_counter[v] == 1)
    # ----- FIX #2: MCI formula denominator -----
    mci_inflec = _safe_div(msv_inflec + uniq_inflec, len(inflec_subset) - 1)

    out.append(msv_inflec)
    out.append(inflec_ttr)
    out.append(mci_inflec)

    # -------------- Derivational MCI block (3) --------------
    # ----- FIX #3: assign val per word -----
    cw10 = list(_list_windows(cw, 10))
    cw10_affixes: list[list[str]] = []
    for window in cw10:
        win_affixes: list[str] = []
        for word in window:
            v = md.get(word)
            if v is None or len(v) < 75:
                continue
            for i in _DERIV_AFFIX_LABEL_IDX:
                lab = v[i]
                if isinstance(lab, str) and lab:
                    win_affixes.append(lab)
                elif isinstance(lab, float) and not math.isnan(lab):
                    win_affixes.append(str(lab))
        cw10_affixes.append(win_affixes)

    deriv_types  = [len(set(w)) for w in cw10_affixes]
    deriv_tokens = [len(w) for w in cw10_affixes]
    ttr_per_win  = [_safe_div(t, n) for t, n in zip(deriv_types, deriv_tokens)]
    deriv_ttr = _safe_div(sum(ttr_per_win), len(ttr_per_win))
    msv_deriv = _safe_div(sum(deriv_types), len(deriv_types))

    flat_deriv = sum(cw10_affixes, [])
    deriv_counter = Counter(flat_deriv)
    uniq_deriv = sum(1 for v in flat_deriv if deriv_counter[v] == 1)
    # ----- FIX #2 again: MCI denominator -----
    mci_deriv = _safe_div(msv_deriv + uniq_deriv, len(deriv_types) - 1)

    out.append(msv_deriv)
    out.append(deriv_ttr)
    out.append(mci_deriv)

    assert len(out) == len(TAMMI_FEATURES), \
        f"feature count mismatch: {len(out)} vs {len(TAMMI_FEATURES)}"
    return dict(zip(TAMMI_FEATURES, out))


if __name__ == "__main__":
    text = " This is a test text with some inflected forms, derivations, prefixes, and suffixes. " \
            "The quick brown fox jumps over the lazy dog. " \
            "Running, runner, and runs are all inflections of run. " \
            "Unhappy and happiness are derivations of happy. " \
            "Preheat and reheating are examples of prefixes. " \
            "Careful and careless are examples of suffixes. " \
            "This text is designed to test the TAMMI feature extraction code. " \
            "It contains a variety of morphological phenomena to ensure that the features are computed correctly."
    for k, v in compute_tammi(text).items():
        print(f"  {k:55s} {v:.4f}")
