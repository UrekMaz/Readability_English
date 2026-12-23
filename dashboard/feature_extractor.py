"""End-to-end feature extraction for the radar pipeline.

Produces the same feature codes that exist in
``data/dashboard/ncert_dashboard_features.xlsx`` so the input story's
values can be z-scored against the NCERT distribution.

Sources (in priority order):
  * **LFTK** (pip-installed)              — 26 features (D1, D3, D4, D5)
  * **LingFeat** (vendored locally)       — 16 features (D4, D5, D8)
  * **Backfill helpers**                  — 11 features (D1, D2, D3, D9)
                                            see docs/feature_provenance.md

Skipped (no extractor equivalent — see ``DROPPED_FEATURES`` for the
reason surfaced to the user):
  * WRDVALm (D3)                          Warriner valence norms not local
  * DRPVAL, DESSLd, SYNSTRUTt (D4)        CohMetrix CLI is Windows-only
  * CNCCaus, CNCADC, CNCAll, CNCLogic     CohMetrix; values would not match
                                          the NCERT distribution
  * SMINTEp (D7)                          CohMetrix
  * metaphor_density (D9)                 XLM-R model not cached
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional


# espeak-ng emits a "words count mismatch" warning on almost every call
# when the input has sentence-final punctuation; the warning is harmless
# (phonemization still works) and pollutes our server logs.
#
# Phonemizer's default logger ("phonemizer") still propagates to the
# root logger, and supar installs a noisy handler on the root logger.
# Cut both: set the level to ERROR *and* disable propagation.
_pho_log = logging.getLogger("phonemizer")
_pho_log.setLevel(logging.ERROR)
_pho_log.propagate = False
_pho_log.addHandler(logging.NullHandler())


# ─── feature taxonomy ────────────────────────────────────────────────────────
#
# Source of truth for which features feed which dimension on the radar.
# Keep this in sync with ``radarplot.md``.  D10 is intentionally absent —
# it's a composite of D1-D9 and shouldn't appear on the radar.

FEATURE_TAXONOMY: dict[str, list[str]] = {
    "D1": [
        "rt_fast", "a_syll_ps", "a_syll_pw", "t_uword", "t_stopword",
        "t_syll3", "syllable_complexity",
    ],
    "D2": [
        "perc_more_freq_words_morpho_family_affix_per_cw",
        "inflectional_MCI_10",
        "perc_more_freq_words_morpho_family_prefix_per_cw",
        "prefix_family_size_per_cw",
        "perc_more_freq_words_morpho_family_root",
        "num_morphemes_per_cw",
    ],
    "D3": [
        "a_bry_ps", "a_bry_pw", "a_kup_pw",
        "dale_chall_3000_coverage", "mean_concreteness", "WRDVALm",
    ],
    "D4": [
        "at_PrPhr_C", "at_FTree_C", "to_TreeH_C", "as_AvPhr_C", "ra_SuAjP_C",
        "as_VePhr_C", "to_FTree_C",
        "a_word_ps", "a_char_ps", "a_stopword_ps", "DESSLd",
    ],
    "D5": [
        "root_adj_var", "root_verb_var", "simp_adp_var", "root_noun_var",
        "corr_adv_var", "a_adp_ps", "simp_aux_var", "a_punct_ps",
        "simp_cconj_var", "simp_part_var", "a_punct_pw", "simp_pron_var",
        "a_det_ps", "a_adv_ps", "WRDADV",
    ],
    "D6": [
        "as_EntiM_C", "as_UEnti_C", "CRFCWOad",
        "CNCAll", "CNCCaus", "CNCLogic", "CNCADC",
    ],
    "D7": [
        "corr_ttr", "simp_ttr", "SMINTEp",
    ],
    "D8": [
        "ra_NNTo_C", "BTopc10_S", "BRich15_S", "WNois15_S",
        "ra_XNTo_C", "ra_NOTo_C", "WNois05_S",
    ],
    "D9": [
        "implicature_marker_density", "story_arc_complexity",
        "tense_consistency",
    ],
}


# Raw total features that grow linearly with text length.  They are
# normalised to per-100-words units at the end of extract() using
# t_word (total word count from LFTK) so the classifier and FeatureScorer
# see length-independent values.  The StandardScaler in grade_classifier.joblib
# is updated to match these new NCERT distributions (see
# training/train_grade_classifier.py, which applies the same step).
_LENGTH_DEPENDENT_FEATURES: tuple[str, ...] = (
    "t_uword",     # total unique words
    "t_stopword",  # total stop words
    "t_syll3",     # total words with ≥3 syllables
    "to_TreeH_C",  # total parse-tree height (sum across sentences)
    "to_FTree_C",  # total flat-tree clause count (sum across sentences)
)


DROPPED_FEATURES: dict[str, str] = {
    "DRPVAL":           "CohMetrix CLI is Windows-only; no LingFeat/LFTK equivalent",
    "SYNSTRUTt":        "CohMetrix CLI is Windows-only; no LingFeat/LFTK equivalent",
    "metaphor_density": "lwachowiak/Metaphor-Detection-XLMR model not cached locally",
}


def all_features() -> list[str]:
    return [f for feats in FEATURE_TAXONOMY.values() for f in feats]


def _words_without_punctuation(f: dict[str, float]) -> dict[str, float]:
    """LFTK counts punctuation marks as words. Teachers don't, and neither do our
    panels and edit suggestions, so rescale the features that depend on word count."""
    words = f.get("t_word", 0.0) - f.get("t_punct", 0.0)
    if words <= 0:
        return f
    ratio = f["t_word"] / words
    out = {k: v * ratio if k.endswith("_pw") else v for k, v in f.items()}
    out["t_word"] = words
    for k, power in (("simp_ttr", 1), ("corr_ttr", 0.5), ("root_ttr", 0.5),
                     ("a_word_ps", -1), ("rt_fast", -1), ("rt_average", -1), ("rt_slow", -1)):
        if k in out:
            out[k] = f[k] * ratio ** power
    return out


def _drop_gensim_state_warning(record) -> bool:
    """The topic models ship without their training state, which inference never uses."""
    return "failed to load state" not in str(record.msg)


# ─── extractor ───────────────────────────────────────────────────────────────


from .config import LINGFEAT_DIR as VENDOR_LF, WARRINER_CSV


class FeatureExtractor:
    """Loads heavy dependencies once and reuses them across calls.

    First ``extract`` call takes ~20s on a cold venv (LingFeat boots a
    constituency parser + spaCy + LFTK + spacy_morpheme TAMMI tables);
    subsequent calls are ~0.5-2s depending on text length.
    """

    def __init__(self) -> None:
        self._patched   = False
        self._lf_mod    = None
        self._lftk_doc  = None  # lftk reuses a spaCy doc
        self._nlp       = None
        self._compute_d1: Optional[callable] = None
        self._compute_tammi: Optional[callable] = None
        self._vader     = None
        self._brysbaert = None
        self._easy_words: Optional[set[str]] = None
        self._warriner: Optional[dict[str, float]] = None
        self._sbert     = None
        self._conn_index: Optional[dict] = None
        # Notes that surface in the analyze() response so the frontend can
        # show "feature X unavailable" without breaking the radar.
        self.warnings: list[str] = []

    # ── lazy resource loaders ───────────────────────────────────────────────

    def _patch_torch_load(self) -> None:
        """LingFeat triggers ``SuPar.load`` at import time; on torch>=2.6
        that fails because ``torch.load`` defaults to ``weights_only=True``
        and the supar checkpoint isn't a tensors-only file.  Patch it
        once, before any LingFeat import.

        Also quietens phonemizer's words-mismatch chatter (espeak-ng
        emits a 100%-mismatch warning on every call when input contains
        sentence-final punctuation; it's cosmetic and pollutes server logs).
        """
        if self._patched:
            return
        import logging
        import torch
        orig = torch.load

        def _load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig(*args, **kwargs)

        torch.load = _load
        logging.getLogger("phonemizer").setLevel(logging.ERROR)
        self._patched = True

    def _load_lingfeat(self):
        if self._lf_mod is not None:
            return self._lf_mod
        self._patch_torch_load()
        logging.getLogger().addFilter(_drop_gensim_state_warning)
        if not VENDOR_LF.exists():
            raise RuntimeError(
                f"Vendored LingFeat not found at {VENDOR_LF}. "
                "Restore the directory from git."
            )
        # The inner ``lingfeat`` package is at <VENDOR_LF>/lingfeat.
        sys.path = [p for p in sys.path if "lingfeat" not in p.lower()]
        sys.path.insert(0, str(VENDOR_LF))
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "lf_extractor", str(VENDOR_LF / "lingfeat" / "extractor.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # supar piggybacks onto LingFeat and installs a broken logging
        # handler; strip it now so subsequent log records don't crash.
        _purge_supar_logging_handler()
        self._lf_mod = mod
        return mod

    def _load_spacy(self):
        if self._nlp is not None:
            return self._nlp
        import spacy
        # Keep the lemmatizer enabled — mean_concreteness, CRFCWOad and the
        # D9 tense-counting all read tok.lemma_, which returns "" when the
        # lemmatizer pipe is disabled.
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download as spacy_download
            spacy_download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")
        self._nlp = nlp
        return nlp

    def _load_lftk(self):
        import lftk  # noqa: F401  (kept just to fail loudly if missing)

    def _load_backfill_helpers(self):
        """Load the shared D1 and D2 implementations from ``features/``."""
        if self._compute_d1 is not None:
            return
        from features.d1_surface import compute_d1
        from features.tammi_features import compute_tammi
        self._compute_d1 = compute_d1
        self._compute_tammi = compute_tammi

    def _load_vader(self):
        if self._vader is not None:
            return self._vader
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self._vader = SentimentIntensityAnalyzer()
        return self._vader

    def _load_brysbaert(self):
        if self._brysbaert is not None:
            return self._brysbaert
        from .utils.concreteness import get_concreteness_table
        self._brysbaert = get_concreteness_table()
        return self._brysbaert

    def _load_easy_words(self):
        if self._easy_words is not None:
            return self._easy_words
        import textstat as _ts
        path = Path(_ts.__file__).parent / "resources" / "en" / "easy_words.txt"
        with path.open(encoding="utf-8") as f:
            self._easy_words = {line.strip().lower() for line in f if line.strip()}
        return self._easy_words

    def _load_warriner(self):
        """{lemma_lower: valence_mean_1_9_scale}, from Warriner et al. 2013."""
        if self._warriner is not None:
            return self._warriner
        import csv as _csv
        path = WARRINER_CSV
        out: dict[str, float] = {}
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
                        out[w] = v
        self._warriner = out
        return out

    def _load_sbert(self):
        if self._sbert is not None:
            return self._sbert
        # Prefer the dashboard's already-warmed loader if available so we
        # share the same model instance with D7 / D8 / D9 panels.
        try:
            from .nlp import get_sentence_transformer
            self._sbert = get_sentence_transformer()
            return self._sbert
        except Exception:
            pass
        from sentence_transformers import SentenceTransformer
        self._sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        return self._sbert

    def _load_connectives_index(self):
        """{phrase_lower: category}, sorted longest-first for greedy match."""
        if self._conn_index is not None:
            return self._conn_index
        from .utils.connectives import CONNECTIVES_BY_CATEGORY
        items: list[tuple[str, str]] = []
        for cat, phrases in CONNECTIVES_BY_CATEGORY.items():
            for p in phrases:
                items.append((p.lower(), cat))
        items.sort(key=lambda x: -len(x[0]))
        self._conn_index = {"items": items}
        return self._conn_index

    # ── extraction blocks ───────────────────────────────────────────────────

    def _extract_lingfeat(self, text: str) -> dict[str, float]:
        try:
            mod = self._load_lingfeat()
            L = mod.pass_text(text)
            L.preprocess()
            # supar attaches its broken logging handler the first time a
            # supar internal logs — which can happen lazily during
            # pass_text/preprocess/sub-extractor calls.  Patch it now
            # (idempotent after the first time).
            _purge_supar_logging_handler()
            raw: dict[str, float] = {}
            # OSKF_, PsyF_ and WorF_ need data files we do not ship, and nothing
            # in FEATURE_TAXONOMY uses them.
            for sub in ("WoKF_", "WBKF_", "EnDF_", "EnGF_", "PhrF_",
                        "TrSF_", "POSF_", "TTRF_", "VarF_", "ShaF_", "TraF_"):
                try:
                    raw.update(getattr(L, sub)())
                except Exception as e:  # noqa: BLE001
                    self.warnings.append(f"LingFeat.{sub}: {type(e).__name__}: {e}")
            # And once more in case a sub-extractor installed it.
            _purge_supar_logging_handler()
            return {k: float(v) if v is not None else 0.0 for k, v in raw.items()}
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"LingFeat global: {type(e).__name__}: {e}")
            return {}

    def _extract_lftk(self, text: str) -> dict[str, float]:
        try:
            import lftk, spacy  # noqa: F401
            nlp = self._load_spacy()
            doc = nlp(text)
            ext = lftk.Extractor(docs=doc)
            raw = ext.extract()
            return _words_without_punctuation(
                {k: (float(v) if v is not None else 0.0) for k, v in raw.items()})
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"LFTK: {type(e).__name__}: {e}")
            return {}

    def _extract_backfill(self, text: str) -> dict[str, float]:
        """Features computed here because no toolkit provides them as needed."""
        import re
        from collections import Counter
        from statistics import mean

        import numpy as np

        out: dict[str, float] = {}

        # ── D1: syllable_complexity ─────────────────────────────────────
        try:
            self._load_backfill_helpers()
            d1 = self._compute_d1(text)
            out["syllable_complexity"] = float(d1.get("syllable_complexity", 0.0))
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"syllable_complexity: {e}")
            out["syllable_complexity"] = 0.0

        # ── D2: TAMMI ────────────────────────────────────────────────────
        try:
            tammi = self._compute_tammi(text) if self._compute_tammi else {}
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"TAMMI: {e}")
            tammi = {}
        for k in FEATURE_TAXONOMY["D2"]:
            out[k] = float(tammi.get(k, 0.0))

        # ── D3: dale_chall_3000_coverage ─────────────────────────────────
        easy = self._load_easy_words()
        words = re.findall(r"[A-Za-z]+", text.lower())
        out["dale_chall_3000_coverage"] = (
            sum(1 for w in words if w in easy) / len(words) if words else 0.0
        )

        # ── D3: mean_concreteness / word_difficulty — Indic words excluded ──
        # Brysbaert 2014 concreteness (1=abstract, 5=concrete). Indic-context
        # words are excluded: the norms are US-normed and do not reflect
        # Indian learners' conceptual familiarity with culturally common items.
        # word_difficulty = 5.0 - mean_concreteness so it increases with grade
        # (more abstract text → higher score → positive correlation with grade).
        try:
            from .utils.indic_lexicon import is_indic_word as _is_indic
            nlp = self._load_spacy()
            table = self._load_brysbaert()
            doc = nlp(text)
            scores = []
            for tok in doc:
                if (tok.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}
                        and tok.is_alpha and len(tok.text) > 1):
                    lemma_l = tok.lemma_.lower()
                    surf_l  = tok.text.lower()
                    if _is_indic(lemma_l, surf_l):
                        continue
                    v = table.get(lemma_l) or table.get(surf_l)
                    if v is not None:
                        scores.append(float(v))
            mc = float(np.mean(scores)) if scores else 0.0
            out["mean_concreteness"] = mc
            out["word_difficulty"]   = round(5.0 - mc, 6)
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"mean_concreteness: {e}")
            out["mean_concreteness"] = 0.0
            out["word_difficulty"]   = 0.0

        # ── D5: WRDADV  (adverb incidence per 1000 words) ──────────────────
        #     The vendored LingFeat's WorF_ submodule emits Subtlex/L1
        #     frequency features instead of WRDADV, so we compute it from
        #     scratch.  This matches CohMetrix WRDADV's units (per 1000)
        #     and the NCERT baseline (grade-mean 37..63).
        try:
            nlp = self._load_spacy()
            doc = nlp(text)
            alpha_total = sum(1 for t in doc if t.is_alpha)
            n_adv       = sum(1 for t in doc if t.pos_ == "ADV")
            out["WRDADV"] = (1000.0 * n_adv / alpha_total) if alpha_total else 0.0
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"WRDADV: {e}")
            out["WRDADV"] = 0.0

        # ── D3: WRDVALm  (Warriner valence mean) ───────────────────────────
        try:
            warr = self._load_warriner()
            nlp = self._load_spacy()
            doc = nlp(text)
            vals = []
            for tok in doc:
                if not tok.is_alpha:
                    continue
                v = warr.get(tok.lemma_.lower()) or warr.get(tok.text.lower())
                if v is not None:
                    vals.append(v)
            out["WRDVALm"] = float(np.mean(vals)) if vals else 0.0
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"WRDVALm: {e}")
            out["WRDVALm"] = 0.0

        # ── D4: DESSLd  (sentence-length stdev, in words) ───────────────────
        #     Same units as CohMetrix descriptive sentence-length stdev.
        try:
            nlp = self._load_spacy()
            doc = nlp(text)
            sent_lens = [sum(1 for t in s if t.is_alpha) for s in doc.sents]
            sent_lens = [n for n in sent_lens if n > 0]
            out["DESSLd"] = float(np.std(sent_lens, ddof=0)) if sent_lens else 0.0
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"DESSLd: {e}")
            out["DESSLd"] = 0.0

        # ── D6: CNCAll / CNCCaus / CNCLogic / CNCADC ────────────────────────
        #     Connective incidence per 1000 words.  Categories follow
        #     dashboard.utils.connectives.CONNECTIVES_BY_CATEGORY:
        #       CNCAll   = all categories combined
        #       CNCCaus  = "causal"
        #       CNCLogic = causal + contrastive + conditional
        #       CNCADC   = "contrastive"  (Coh-Metrix's adversative/contrastive)
        try:
            idx = self._load_connectives_index()
            nlp = self._load_spacy()
            doc = nlp(text)
            # Build a set of word-boundary offsets so 'so' doesn't match
            # inside 'adviSOr'.
            boundaries = set()
            for tok in doc:
                boundaries.add(tok.idx)
                boundaries.add(tok.idx + len(tok))
            text_lower = text.lower()
            counts = {"causal": 0, "contrastive": 0, "conditional": 0,
                      "additive": 0, "temporal": 0, "purposive": 0,
                      "exemplifying": 0, "summative": 0}
            consumed = [False] * len(text)
            for phrase, cat in idx["items"]:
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
            out["CNCAll"]   = scale * sum(counts.values())
            out["CNCCaus"]  = scale * counts.get("causal", 0)
            out["CNCLogic"] = scale * (counts.get("causal", 0)
                                       + counts.get("contrastive", 0)
                                       + counts.get("conditional", 0))
            out["CNCADC"]   = scale * counts.get("contrastive", 0)
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"CNC*: {e}")
            for k in ("CNCAll", "CNCCaus", "CNCLogic", "CNCADC"):
                out[k] = 0.0

        # ── D7: SMINTEp  (mean adjacent-sentence MiniLM cosine sim) ─────────
        try:
            nlp = self._load_spacy()
            doc = nlp(text)
            sents = [s.text.strip() for s in doc.sents if s.text.strip()]
            if len(sents) >= 2:
                sbert = self._load_sbert()
                embs = sbert.encode(sents, show_progress_bar=False,
                                    normalize_embeddings=True)
                sims = []
                for i in range(1, len(embs)):
                    sims.append(float(np.dot(embs[i - 1], embs[i])))
                out["SMINTEp"] = float(np.mean(sims)) if sims else 0.0
            else:
                out["SMINTEp"] = 0.0
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"SMINTEp: {e}")
            out["SMINTEp"] = 0.0

        # ── D6: CRFCWOad  (content-word overlap, adjacent sentences) ────────
        #     Jaccard of content-word lemmas between adjacent sentence pairs,
        #     averaged.  Same definition as fs5_extractor.py — that's how
        #     the NCERT xlsx values were generated, so z-scoring is valid.
        try:
            CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
            nlp = self._load_spacy()
            doc = nlp(text)
            sents = list(doc.sents)
            if len(sents) >= 2:
                overlaps = []
                for i in range(len(sents) - 1):
                    s1 = {t.lemma_.lower() for t in sents[i]
                          if t.pos_ in CONTENT_POS and t.is_alpha}
                    s2 = {t.lemma_.lower() for t in sents[i + 1]
                          if t.pos_ in CONTENT_POS and t.is_alpha}
                    u = s1 | s2
                    if u:
                        overlaps.append(len(s1 & s2) / len(u))
                out["CRFCWOad"] = float(np.mean(overlaps)) if overlaps else 0.0
            else:
                out["CRFCWOad"] = 0.0
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"CRFCWOad: {e}")
            out["CRFCWOad"] = 0.0

        # ── D3: a_bry_pw / a_kup_pw / a_bry_ps — re-derive, Indic words excluded ─
        # LFTK computes these means over ALL content words. Indian-context words
        # (mango, banyan, panchayat …) have US/UK AoA ratings that do not
        # reflect familiarity for Indian learners, so we recompute excluding them.
        # The result overwrites the LFTK value since backfill runs last.
        try:
            from .utils.aoa_norms import (_load_brysbaert as _bry_table,
                                          _load_kuperman  as _kup_table)
            from .utils.indic_lexicon import is_indic_word
            nlp = self._load_spacy()
            doc = nlp(text)
            bry = _bry_table()
            kup = _kup_table()
            _CONTENT = {"NOUN", "VERB", "ADJ", "ADV"}
            bry_all: list[float] = []
            kup_all: list[float] = []
            bry_per_sent: list[list[float]] = []
            for sent in doc.sents:
                sent_bry: list[float] = []
                for tok in sent:
                    if tok.pos_ not in _CONTENT or not tok.is_alpha:
                        continue
                    lemma_l = tok.lemma_.lower()
                    surf_l  = tok.text.lower()
                    if is_indic_word(lemma_l, surf_l):
                        continue
                    b = bry.get(lemma_l) or bry.get(surf_l)
                    k = kup.get(lemma_l) or kup.get(surf_l)
                    if b is not None:
                        bry_all.append(b)
                        sent_bry.append(b)
                    if k is not None:
                        kup_all.append(k)
                if sent_bry:
                    bry_per_sent.append(sent_bry)
            if bry_all:
                out["a_bry_pw"] = float(np.mean(bry_all))
            if kup_all:
                out["a_kup_pw"] = float(np.mean(kup_all))
            if bry_per_sent:
                out["a_bry_ps"] = float(np.mean([np.mean(s) for s in bry_per_sent]))
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"a_bry_pw Indic-exclusion: {e}")

        # ── D9: implicature_marker_density / story_arc / tense_consistency ─
        try:
            nlp = self._load_spacy()
            doc = nlp(text)
            n_sents = max(sum(1 for _ in doc.sents), 1)
            out["implicature_marker_density"] = (
                len(_IMPLICATURE_RE.findall(text.lower())) / n_sents
            )

            vader = self._load_vader()
            sent_scores = [vader.polarity_scores(s.text)["compound"]
                           for s in doc.sents]
            out["story_arc_complexity"] = (
                float(np.std(sent_scores)) if sent_scores else 0.0
            )

            finite = [(t.morph.get("Tense") or ["?"])[0]
                      for t in doc if t.pos_ == "VERB" and t.morph.get("Tense")]
            if finite:
                counts = Counter(finite)
                out["tense_consistency"] = counts.most_common(1)[0][1] / len(finite)
            else:
                out["tense_consistency"] = 0.0
        except Exception as e:  # noqa: BLE001
            self.warnings.append(f"D9 backfill: {e}")
            out.setdefault("implicature_marker_density", 0.0)
            out.setdefault("story_arc_complexity", 0.0)
            out.setdefault("tense_consistency", 0.0)

        return out

    # ── public entry ────────────────────────────────────────────────────────

    def extract(self, text: str) -> dict[str, float]:
        """Return ``{feature_code: value}`` for every feature in
        ``FEATURE_TAXONOMY`` plus any extras LingFeat/LFTK produce
        (extras are kept for debugging; the scorer only looks at the
        taxonomy).
        """
        self.warnings.clear()
        if not text or not text.strip():
            return {f: 0.0 for f in all_features()}

        out: dict[str, float] = {}
        out.update(self._extract_lftk(text))
        out.update(self._extract_lingfeat(text))
        out.update(self._extract_backfill(text))

        # Force every taxonomy feature to exist (NaN-style 0.0 fallback)
        # so downstream code can rely on the schema.
        for f in all_features():
            out.setdefault(f, 0.0)

        # Normalize length-dependent raw totals to per-100-words so the
        # classifier is not confused by text length.  t_word comes from
        # LFTK and is always present after the extraction above.
        # The five features are raw running totals that scale linearly
        # with text length; all other classifier features are already
        # averages, ratios, or incidence-per-1000.
        _n_words = float(out.get("t_word") or 0.0)
        if _n_words > 0:
            for _feat in _LENGTH_DEPENDENT_FEATURES:
                if _feat in out:
                    out[_feat] = (out[_feat] / _n_words) * 100.0

        return out


# ─── module-level shared regex (avoid recompiling per call) ──────────────────


import re as _re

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
_IMPLICATURE_RE = _re.compile(
    r"\b(" + "|".join(_re.escape(m) for m in _IMPLICATURE_MARKERS) + r")\b"
)


# ─── supar logging cleanup ───────────────────────────────────────────────────


_SUPAR_HANDLER_PATCHED = False


def _purge_supar_logging_handler() -> None:
    """Neutralise supar's broken logging handler.

    LingFeat transitively imports supar, which installs a custom
    ``logging.Handler`` whose ``emit`` calls ``tqdm.write(msg)``.  On the
    venv's tqdm, ``tqdm`` is the function form (not the class), so
    ``.write`` doesn't exist and the handler raises an AttributeError on
    EVERY log record propagating through the root logger — including
    werkzeug's request log, which fills server stderr with traceback
    spam.

    Removing the handler instances doesn't stick because supar
    re-attaches one whenever a downstream supar call runs.  Instead, we
    monkey-patch the handler **class**'s ``emit`` method with a safe
    stderr fallback.  Patches every existing instance and any future
    one.  Idempotent.
    """
    global _SUPAR_HANDLER_PATCHED
    if _SUPAR_HANDLER_PATCHED:
        return
    import logging
    import sys as _sys

    candidate_classes: set = set()
    for lg in (logging.getLogger(),
               logging.getLogger("werkzeug"),
               logging.getLogger("supar")):
        for h in lg.handlers:
            mod = getattr(h.__class__, "__module__", "") or ""
            if mod.startswith("supar"):
                candidate_classes.add(h.__class__)
    if not candidate_classes:
        # Handler not yet installed; nothing to patch.  Caller is
        # expected to invoke us again after the first supar call so we
        # catch it before the next log record fires.
        return

    def _safe_emit(self, record):
        try:
            msg = self.format(record)
        except Exception:        # noqa: BLE001
            msg = record.getMessage()
        try:
            _sys.stderr.write(msg + "\n")
            _sys.stderr.flush()
        except Exception:        # noqa: BLE001
            pass

    for cls in candidate_classes:
        cls.emit = _safe_emit

    _SUPAR_HANDLER_PATCHED = True
    print(f"[feature_extractor] patched {len(candidate_classes)} supar "
          f"logging handler class(es) — broken tqdm.write replaced with "
          f"stderr fallback", flush=True)


# ─── singleton accessor ──────────────────────────────────────────────────────


_SINGLETON: Optional[FeatureExtractor] = None


def get_extractor() -> FeatureExtractor:
    """Return a process-wide ``FeatureExtractor``.  Heavy resources load
    on first ``.extract()`` call, not on import."""
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = FeatureExtractor()
    return _SINGLETON
