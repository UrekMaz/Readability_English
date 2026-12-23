"""Full-analysis JSON export.

``export_analysis(text, target_grade)`` returns a nested dict that fully
describes the text at three levels:

  story  →  grade + 11-feature radar + readability + all raw features
  sentences[]  →  syntactic summary + coherence (cosine sim, word overlap,
                   connectives)
    └── words[]  →  per-word attributes in five labeled buckets:
          surface    – syllables, phoneme / char ratio, orthographic depth
          morphology – morpheme count + breakdown
          lexical    – CEFR, AoA (difficult-words norm), Oxford band,
                       concreteness, word_difficulty, Dale-Chall,
                       Warriner valence, Zipf frequency
          syntactic  – clause depth, dependency relation, head token
          ner        – named-entity label and full span (if any)
          synonyms   – WordNet top synonyms for content words

A top-level ``"schema"`` key documents every constant, mapping, and scoring
convention used in the JSON — the dev team can interpret any value without
reading source code.

The dict is JSON-serialisable (all values are str / int / float / list /
dict / None).  Pass it to ``json.dumps`` to get the final file.
"""
from __future__ import annotations

import datetime
import re
from statistics import mean
from typing import Any, Optional

import numpy as np


# ─── Synonym lookup (WordNet) ────────────────────────────────────────────────

_WN_POS_MAP = {
    "NOUN": "n", "PROPN": "n",
    "VERB": "v",
    "ADJ":  "a",
    "ADV":  "r",
}

_WORDNET_READY = False


def _ensure_wordnet() -> bool:
    """Download WordNet corpus data if not yet present.  Returns True when
    WordNet is usable."""
    global _WORDNET_READY
    if _WORDNET_READY:
        return True
    try:
        import nltk
        from nltk.corpus import wordnet as wn
        try:
            wn.synsets("test")
            _WORDNET_READY = True
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            _WORDNET_READY = True
        return True
    except Exception:
        return False


def _get_synonyms(word: str, lemma: str, pos: str,
                  max_syns: int = 8) -> list[dict]:
    """Return up to ``max_syns`` WordNet synonyms for a content word.

    Returns [] for function words or if NLTK / wordnet is unavailable.
    """
    wn_pos = _WN_POS_MAP.get(pos)
    if not wn_pos or not _ensure_wordnet():
        return []
    try:
        from nltk.corpus import wordnet as wn
        lookup = lemma.lower() or word.lower()
        synsets = wn.synsets(lookup, pos=wn_pos)
        seen: set[str] = {lookup, word.lower()}
        results: list[dict] = []
        for syn in synsets:
            definition = syn.definition()
            for lm in syn.lemmas():
                name = lm.name().replace("_", " ").lower()
                if name in seen or not name.replace(" ", "").isalpha():
                    continue
                seen.add(name)
                results.append({
                    "word":       name,
                    "pos":        pos.lower(),
                    "definition": definition,
                })
                if len(results) >= max_syns:
                    return results
        return results
    except Exception:
        return []


# ─── Connectives lookup ──────────────────────────────────────────────────────

def _find_connectives(text: str) -> list[dict]:
    """Return connective markers found in ``text`` with their category and
    character offset.  Uses the same CONNECTIVES_BY_CATEGORY as the
    feature extractor so categories are consistent."""
    try:
        from .utils.connectives import CONNECTIVES_BY_CATEGORY
        items: list[tuple[str, str]] = []
        for cat, phrases in CONNECTIVES_BY_CATEGORY.items():
            for p in phrases:
                items.append((p.lower(), cat))
        items.sort(key=lambda x: -len(x[0]))
    except Exception:
        return []

    text_l = text.lower()
    results: list[dict] = []
    consumed = [False] * len(text)
    for phrase, cat in items:
        start = 0
        while True:
            i = text_l.find(phrase, start)
            if i == -1:
                break
            end = i + len(phrase)
            if not any(consumed[i:end]):
                pre = text_l[i - 1] if i > 0 else " "
                post = text_l[end] if end < len(text_l) else " "
                if (not pre.isalpha()) and (not post.isalpha()):
                    results.append({
                        "text":       text[i:end],
                        "category":   cat,
                        "char_offset": i,
                    })
                    for k in range(i, end):
                        consumed[k] = True
            start = i + 1
    results.sort(key=lambda x: x["char_offset"])
    return results


# ─── NER tagging ─────────────────────────────────────────────────────────────

_NER_DISPLAY_LABELS = frozenset({
    "PERSON", "GPE", "LOC", "ORG", "NORP", "FAC",
    "EVENT", "WORK_OF_ART", "PRODUCT", "LANGUAGE", "LAW",
})


def _build_ner_map(doc) -> dict[int, dict]:
    """Return {tok.i: {"label": ..., "entity_text": ...}} for each token
    that belongs to a true-name named entity."""
    ner_map: dict[int, dict] = {}
    for ent in doc.ents:
        if ent.label_ not in _NER_DISPLAY_LABELS:
            continue
        if not any(c.isupper() for c in ent.text):
            continue
        info = {"label": ent.label_, "entity_text": ent.text}
        for tok in ent:
            ner_map[tok.i] = info
    return ner_map


# ─── Core word-level enrichment ──────────────────────────────────────────────

def _word_surface(d1_tok: Optional[dict]) -> dict:
    if d1_tok is None:
        return {}
    return {
        "syllable_count":      d1_tok.get("syll_count"),
        "n_phonemes":          d1_tok.get("n_phonemes"),
        "n_chars":             d1_tok.get("n_chars"),
        "ppc":                 round(d1_tok["ppc"], 3) if d1_tok.get("ppc") is not None else None,
        "spc":                 round(d1_tok["spc"], 3) if d1_tok.get("spc") is not None else None,
        "orthographic_depth":  d1_tok.get("ppc_tier"),
        "is_polysyllabic":     d1_tok.get("is_polysyllabic", False),
        "syllable_chunks":     d1_tok.get("chunks", []),
    }


def _word_morphology(d2_tok: Optional[dict]) -> dict:
    if d2_tok is None:
        return {}
    segs = d2_tok.get("segments") or []
    return {
        "morpheme_count": d2_tok.get("morpheme_count", len(segs)),
        "morphemes":      [{"text": t, "role": r} for t, r in segs],
        "is_compound":    d2_tok.get("is_compound", False),
    }


def _word_lexical(d3_tok: Optional[dict],
                  concreteness_val: Optional[float],
                  warriner_val: Optional[float]) -> dict:
    if d3_tok is None:
        return {}
    band: Optional[str] = None
    if d3_tok.get("in_oxford_3000"):
        band = "3000"
    elif d3_tok.get("in_oxford_5000"):
        band = "5000"
    elif not d3_tok.get("is_entity"):
        band = "off_list"
    word_difficulty = round(5.0 - concreteness_val, 3) if concreteness_val is not None else None
    aoa_norm = d3_tok.get("aoa_norm")
    return {
        "cefr_level":          d3_tok.get("cefr"),
        "oxford_band":         band,
        "aoa_norm":            round(aoa_norm, 3) if aoa_norm is not None else None,
        "aoa_source":          d3_tok.get("aoa_note"),
        "word_difficulty":     word_difficulty,
        "concreteness":        round(concreteness_val, 2) if concreteness_val is not None else None,
        "dale_chall_easy":     d3_tok.get("in_dale_chall_3000", False),
        "warriner_valence":    round(warriner_val, 2) if warriner_val is not None else None,
        "zipf_frequency":      d3_tok.get("zipf"),
        "is_indic_word":       d3_tok.get("is_indic", False),
    }


def _word_syntactic(d4_tok: Optional[dict]) -> dict:
    if d4_tok is None:
        return {}
    return {
        "clause_depth":  d4_tok.get("depth", 0),
        "dep_relation":  d4_tok.get("dep", ""),
        "head_text":     d4_tok.get("head_text", ""),
    }


# ─── Schema / constants block ────────────────────────────────────────────────
#
# Full documentation of every constant and mapping used in this JSON.
# The dev team can read this section to interpret any numeric value without
# touching source code.

_RADAR_FEATURE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "a_syll_pw": {
        "source": "LFTK (lftk.LFTK)",
        "unit": "syllables / word (mean across all words)",
        "description": (
            "Average number of syllables per word across all tokens. "
            "Core surface measure: multisyllabic words are harder to decode. "
            "Pearson r ≈ +0.55 with grade in the NCERT corpus."
        ),
        "direction": "higher raw value → harder text (positive correlation with grade)",
    },
    "perc_more_freq_words_morpho_family_affix_per_cw": {
        "source": "MorphoLex (backfill via morphemes pkg)",
        "unit": "% of content words (0–100)",
        "description": (
            "Percentage of content words whose morphological affix-family is "
            "more frequent than the word itself — a proxy for how transparent "
            "the word's morphology is. Higher raw value = more transparent = easier. "
            "Sign-flipped on the radar so positive z-score = harder text."
        ),
        "direction": "higher raw value → easier text (sign-flipped on radar: positive z = harder)",
    },
    "dale_chall_3000_coverage": {
        "source": "Dale-Chall 3000 familiar-word list (backfill)",
        "unit": "fraction 0–1 (1.0 = all tokens are Dale-Chall familiar)",
        "description": (
            "Fraction of tokens (excluding named entities) that appear in the "
            "Dale-Chall 3000 list of words familiar to the average 4th-grade US reader. "
            "Higher coverage = easier text. Sign-flipped on radar."
        ),
        "direction": "higher raw value → easier text (sign-flipped on radar: positive z = harder)",
    },
    "word_difficulty": {
        "source": "Brysbaert 2014 concreteness norms (40,000+ words), sign-inverted",
        "unit": "abstractness score (0–4 scale; 0 = very concrete/easy, ~4 = very abstract/hard)",
        "description": (
            "Derived as word_difficulty = 5.0 - mean_concreteness, where "
            "mean_concreteness is the mean Brysbaert 2014 concreteness rating "
            "(1=abstract, 5=concrete) over content words (nouns, verbs, adjectives, "
            "adverbs) with a concreteness entry. "
            "Inverting gives a score that increases with grade, matching the "
            "concrete-to-abstract vocabulary shift across the NCERT curriculum. "
            "Indian-context words (flagged by the Bhasha-Wiki-Indic lexicon — e.g. "
            "'mango', 'banyan', 'panchayat') are excluded: US-normed concreteness "
            "ratings do not reliably reflect Indian learners' conceptual familiarity "
            "with culturally common items. "
            "Pearson r ≈ +0.55 with grade in the NCERT corpus (strongest single "
            "lexical signal; 29% of grade variance explained)."
        ),
        "direction": "higher raw value → harder text (positive correlation with grade)",
    },
    "as_TreeH_C": {
        "source": "LingFeat (spaCy dependency parser)",
        "unit": "tokens (mean parse-tree height per sentence)",
        "description": (
            "Average parse-tree height per sentence (depth from root to deepest leaf). "
            "Measures per-sentence syntactic embedding. Deeper trees signal more "
            "subordination and embedded clauses. Use as_TreeH_C (per-sentence average) "
            "rather than to_TreeH_C (total sum) because the total is length-confounded "
            "— it grows with story length, not just per-sentence depth. "
            "Pearson r ≈ +0.68 with grade in NCERT corpus."
        ),
        "direction": "higher raw value → harder text (positive correlation with grade)",
    },
    "a_word_ps": {
        "source": "LFTK",
        "unit": "words / sentence (mean)",
        "description": (
            "Average number of words per sentence. Fundamental sentence-complexity "
            "proxy: longer sentences carry more propositions and require more working "
            "memory to parse."
        ),
        "direction": "higher raw value → harder text (positive correlation with grade)",
    },
    "a_adp_ps": {
        "source": "LFTK",
        "unit": "adpositions / sentence (mean)",
        "description": (
            "Mean number of adpositions (prepositions / postpositions) per sentence. "
            "Higher adposition density = more prepositional phrases = more complex "
            "spatial and relational reasoning required."
        ),
        "direction": "higher raw value → harder text (positive correlation with grade)",
    },
    "as_UEnti_C": {
        "source": "LingFeat (spaCy NER)",
        "unit": "unique named entities / sentence (mean)",
        "description": (
            "Mean number of unique named entities per sentence. More entities per "
            "sentence = more referents to track simultaneously, increasing cohesion "
            "demands on the reader. Pearson r ≈ +0.48 with grade in NCERT corpus."
        ),
        "direction": "higher raw value → harder text (positive correlation with grade)",
    },
    "ra_NNTo_C": {
        "source": "LingFeat (noun-noun coreference ratio)",
        "unit": "ratio 0–1",
        "description": (
            "Ratio of repeated-noun coreference to total nouns across the text. "
            "High values indicate that nouns are re-mentioned directly (noun repetition) "
            "rather than replaced by pronouns — a sign of strong topic persistence. "
            "Higher-grade texts tend to use more varied pronominal reference."
        ),
        "direction": "higher raw value → greater referential complexity (positive correlation with grade)",
    },
    "BTopc10_S": {
        "source": "LingFeat (latent topic model — LDA on Wikipedia/SUBTLEX)",
        "unit": "proportion 0–1",
        "description": (
            "Breadth of the top-10 topic distribution across the text (via LDA). "
            "Higher breadth = text covers more distinct topics = greater thematic "
            "density = higher cognitive demand."
        ),
        "direction": "higher raw value → harder text (positive correlation with grade)",
    },
    "simp_ttr": {
        "source": "LFTK",
        "unit": "ratio 0–1 (unique tokens / total tokens)",
        "description": (
            "Simplified Type-Token Ratio: number of unique word forms divided by "
            "total word count. Higher TTR = more lexical diversity. "
            "Short texts inflate TTR, so this is most reliable on passages "
            "of 100+ words."
        ),
        "direction": "higher raw value → more diverse vocabulary (positive correlation with grade)",
    },
}

_D10_METRIC_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "Flesch Reading Ease": {
        "range": "0–100",
        "direction": "lower value = harder text",
        "description": (
            "Classic Flesch formula (1948): based on average sentence length and "
            "average syllables per word. Score 90–100 = very easy (5th grade); "
            "0–30 = very difficult (college). Calibrated on US/UK English; "
            "tends to over-estimate difficulty for Indian L2 learners with shorter "
            "simple sentences."
        ),
    },
    "Flesch-Kincaid Grade": {
        "range": "1–18+",
        "direction": "higher value = harder text (US grade level)",
        "description": (
            "Kincaid et al. (1975) recalibration of Flesch for US grade levels. "
            "Output ≈ US school grade needed to understand the text."
        ),
    },
    "SMOG Index": {
        "range": "3–18+",
        "direction": "higher value = harder text (US grade level)",
        "description": (
            "Simple Measure of Gobbledygook (McLaughlin 1969): counts polysyllabic "
            "words in 30-sentence samples. Requires ≥30 sentences for reliability; "
            "may be unreliable on short passages."
        ),
    },
    "ARI": {
        "range": "1–14+",
        "direction": "higher value = harder text",
        "description": (
            "Automated Readability Index (Senter & Smith 1967): uses characters "
            "per word rather than syllable count, so less sensitive to phonetic "
            "ambiguity."
        ),
    },
    "Coleman-Liau": {
        "range": "1–18+",
        "direction": "higher value = harder text (US grade level)",
        "description": (
            "Coleman-Liau (1975): character-based formula, does not require "
            "syllable counting. Predicts US grade level. Robust for non-standard "
            "orthography."
        ),
    },
    "Dale-Chall": {
        "range": "1–10+",
        "direction": "higher value = harder text",
        "description": (
            "Dale-Chall (1995): penalises words not on the 3000 familiar-word list. "
            "Score 5–6 ≈ Grade 5–6; 9–10 ≈ college senior. "
            "Note: the textstat score is a composite readability index, while "
            "dale_chall_3000_coverage in the radar is the raw fraction of "
            "familiar words — they are related but not identical."
        ),
    },
    "Gunning Fog": {
        "range": "6–18+",
        "direction": "higher value = harder text (years of education)",
        "description": (
            "Gunning Fog Index (1952): estimates years of formal education needed "
            "to understand the text on first reading. Based on sentence length and "
            "proportion of polysyllabic words (≥3 syllables)."
        ),
    },
    "Linsear Write": {
        "range": "1–20+",
        "direction": "higher value = harder text",
        "description": (
            "Linsear Write (originally developed for the US Air Force): "
            "counts 'easy' words (≤2 syllables) and 'hard' words (≥3 syllables), "
            "then applies a simple formula."
        ),
    },
}

_SCHEMA_CACHE: Optional[dict] = None


def _get_d10_ncert_bands_for_schema() -> dict:
    """Compute {grade: {metric_name: {mean, sd}}} from the NCERT corpus.
    Cached after first call."""
    _D10_COL_MAP = {
        "Flesch Reading Ease":  "fkre",
        "Flesch-Kincaid Grade": "fkgl",
        "SMOG Index":           "smog",
        "ARI":                  "auto",
        "Coleman-Liau":         "cole",
        "Gunning Fog":          "fogi",
        "Linsear Write":        "LinseaW_S",
    }
    try:
        import pandas as pd
        from .feature_scoring import NCERT_XLSX
        df = pd.read_excel(NCERT_XLSX)
        bands: dict = {}
        for g in range(2, 9):
            gdf = df[df["grade"] == g]
            bands[g] = {}
            for metric, col in _D10_COL_MAP.items():
                if col not in gdf.columns:
                    continue
                vals = pd.to_numeric(gdf[col], errors="coerce").dropna()
                if len(vals) > 0:
                    bands[g][metric] = {
                        "mean": round(float(vals.mean()), 2),
                        "sd":   round(float(vals.std(ddof=0)), 2),
                    }
        return bands
    except Exception:
        return {}


def _build_schema(target_grade: int) -> dict[str, Any]:
    """Build the complete schema/constants block for the JSON export.

    All values in this block are static (do not depend on the input text).
    They document every constant, scale, and mapping used elsewhere in the JSON.
    """
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is not None:
        return _SCHEMA_CACHE

    from .feature_scoring import (
        get_feature_scorer, RADAR_FEATURES, GRADE_DEFAULT_FEATURES,
        GRADE_MIN, GRADE_MAX, RADAR_GRADE_MIN, RADAR_GRADE_MAX, Z_CLAMP,
    )
    from .utils.connectives import CONNECTIVES_BY_CATEGORY

    scorer = get_feature_scorer()

    # ── NCERT corpus description ────────────────────────────────────────────
    corpus = {
        "_description": (
            "NCERT (National Council of Educational Research and Training) English "
            "reading corpus used for all z-scoring, radar bands, and classifier "
            "training. 172 stories from grades 2–8 of the Indian school curriculum."
        ),
        "name": "NCERT English Reading Corpus",
        "grades": list(range(GRADE_MIN, GRADE_MAX + 1)),
        "n_stories": 172,
        "grade_distribution": {2: 26, 3: 19, 4: 21, 5: 27, 6: 27, 7: 26, 8: 26},
    }

    # ── Radar feature schema (NCERT bands + descriptions) ──────────────────
    radar_ncert_bands: dict[str, dict] = {}
    radar_features_schema: dict[str, dict] = {}

    for code, label, heading in RADAR_FEATURES:
        desc = _RADAR_FEATURE_DESCRIPTIONS.get(code, {})
        radar_features_schema[code] = {
            "label":       label,
            "heading":     heading,
            "source":      desc.get("source", ""),
            "unit":        desc.get("unit", ""),
            "description": desc.get("description", ""),
            "direction":   desc.get("direction", ""),
        }
        # NCERT band per grade (lo/mean/hi in grade-equivalent space)
        bands_per_grade: dict[int, dict] = {}
        for g in range(GRADE_MIN, GRADE_MAX + 1):
            b = scorer.ncert_band(code, g)
            if b:
                bands_per_grade[g] = {
                    "lo":     b["lo"],
                    "mean":   b["mean"],
                    "hi":     b["hi"],
                    "z_lo":   b["z_lo"],
                    "z_mean": b["z_mean"],
                    "z_hi":   b["z_hi"],
                }
        radar_ncert_bands[code] = bands_per_grade

    radar_schema = {
        "_description": (
            "Radar plot: 11 individual linguistic features z-scored against the "
            "NCERT corpus and mapped to a continuous grade-equivalent scale. "
            "Each axis represents one directly interpretable feature. "
            "Positive z-score always means 'more grade-like' (harder), "
            "regardless of the raw feature's direction — sign-correction is applied "
            "during scoring."
        ),
        "grade_scale": {
            "_description": (
                "Continuous grade-equivalent output range for each radar axis. "
                "Values are computed by a per-feature linear regression "
                "grade = a + b * sign_corrected_z fitted on the NCERT corpus. "
                "Outputs are clamped to [RADAR_GRADE_MIN, RADAR_GRADE_MAX]."
            ),
            "min": RADAR_GRADE_MIN,
            "max": RADAR_GRADE_MAX,
        },
        "z_clamp": {
            "_description": "Raw z-scores are clamped to [-z_clamp, +z_clamp] before the grade mapping to prevent outliers from dominating.",
            "value": Z_CLAMP,
        },
        "features": radar_features_schema,
        "ncert_bands": {
            "_description": (
                "Per-grade NCERT bands for each radar feature. "
                "lo/mean/hi are in the grade-equivalent space (e.g., 3.2, 5.0, 6.8). "
                "z_lo/z_mean/z_hi are the corresponding sign-corrected z-scores in "
                "the NCERT distribution. "
                "Use these to check whether the input text falls within the expected "
                "range for a target grade: if grade_continuous < lo, the feature is "
                "below grade level; if > hi, it is above."
            ),
            "grades": list(range(GRADE_MIN, GRADE_MAX + 1)),
            "data": radar_ncert_bands,
        },
    }

    # ── Difficult-words (AoA) highlight config ─────────────────────────────
    from .dimensions.d3_lexical import DIFFICULT_WORDS_THRESHOLD
    from .web.ui_config import AOA_GRADE_TO_THRESHOLD
    aoa_highlight_schema = {
        "_description": (
            "Per-word Age-of-Acquisition (AoA) norms from Kuperman et al. (2012) and "
            "Brysbaert & Biemiller (2017), normalised to [0, 1] (0 ≈ acquired at age 3, "
            "1 ≈ acquired at age 15+). "
            "Used for the 'Difficult Words' view mode in the D3 lexical panel: words "
            "with AoA norm ABOVE the threshold are highlighted so teachers can spot "
            "vocabulary that children acquire late and may find hard. "
            "AoA is preferred over concreteness for highlighting because function words "
            "('a', 'the', 'because') are acquired early (AoA ≈ 0.05–0.20) and are "
            "never flagged at typical thresholds, whereas concreteness incorrectly flags "
            "all abstract words including function words. "
            "Indic-context loanwords are excluded — US/UK AoA norms do not reflect "
            "Indian learners' familiarity with culturally common items. "
            "Words absent from both tables fall back to a Zipf-frequency proxy "
            "(norm = 1 − Zipf/7). "
            "The radar's word_difficulty axis still uses 5.0 − concreteness "
            "(Brysbaert 2014) because that signal correlates r=+0.55 with NCERT grade."
        ),
        "sources": [
            "Kuperman, V., Stadthagen-Gonzalez, H., & Brysbaert, M. (2012). "
            "Age-of-acquisition ratings for 30,000 English words. "
            "Behavior Research Methods, 44(4), 978–990.",
            "Brysbaert, M., & Biemiller, A. (2017). Test-based age-of-acquisition norms "
            "for 44,000 English word families. Behavior Research Methods, 49(4), 1520–1523.",
        ],
        "scale": {
            "min": 0.0,
            "max": 1.0,
            "direction": "0=acquired earliest (easiest), 1=acquired latest (hardest)",
            "clamp_years": "3y → 0.0, 15y → 1.0 (linear mapping)",
        },
        "highlight_rule": "word flagged as difficult if aoa_norm >= threshold",
        "slider_direction": "moving right raises threshold → fewer (only hardest) words flagged",
        "highlight_threshold": {
            "_description": (
                "Default threshold per teacher-selected target grade. "
                "Words with AoA norm >= threshold are highlighted in the D3 panel. "
                "The in-panel slider lets the teacher adjust this live. "
                "Stored in word.lexical.aoa_norm."
            ),
            "absolute_fallback": DIFFICULT_WORDS_THRESHOLD,
            "per_grade": AOA_GRADE_TO_THRESHOLD,
        },
    }

    # ── D10 readability formulae schema ─────────────────────────────────────
    d10_ncert_bands = _get_d10_ncert_bands_for_schema()
    readability_schema = {
        "_description": (
            "Standard readability formulae from the textstat library. "
            "Calibrated on US/UK English — treat as reference only; "
            "may not accurately reflect NCERT grade placement for "
            "Indian L2 learners with shorter, syntactically simple sentences. "
            "ncert_bands gives the mean ± SD observed in the NCERT corpus "
            "for each grade, so you can check whether a score is typical "
            "for the target grade."
        ),
        "metrics": _D10_METRIC_DESCRIPTIONS,
        "ncert_bands": {
            "_description": "Mean and SD of each readability formula across NCERT stories, grouped by grade.",
            "grades": list(range(GRADE_MIN, GRADE_MAX + 1)),
            "data": {
                str(g): bands
                for g, bands in d10_ncert_bands.items()
            },
        },
    }

    # ── Connectives taxonomy ─────────────────────────────────────────────────
    connectives_schema = {
        "_description": (
            "Discourse connectives taxonomy. Categorisation follows the Penn "
            "Discourse Treebank (PDTB) sense hierarchy and Halliday & Hasan (1976) "
            "taxonomy of cohesion. Used to label sentence.coherence.connectives[] "
            "entries. Matching is longest-first so multi-word forms shadow substrings "
            "(e.g. 'as a result' shadows 'as')."
        ),
        "categories": {cat: phrases for cat, phrases in CONNECTIVES_BY_CATEGORY.items()},
    }

    # ── Grade-default radar features ────────────────────────────────────────
    # Build a label lookup for human-readable feature names
    _code_to_label = {code: label for code, label, _h in RADAR_FEATURES}
    grade_defaults_schema = {
        "_description": (
            "Default set of radar features shown when the user selects a given "
            "target grade. Lower grades show a smaller, more interpretable set; "
            "higher grades expose the full 11-axis radar. "
            "Users can add or remove features via the Features selector in the UI. "
            "The defaults reset whenever the target grade is changed."
        ),
        "bands": {
            "2-3": {
                "grades": [2, 3],
                "feature_codes": GRADE_DEFAULT_FEATURES[2],
                "feature_labels": [_code_to_label[c] for c in GRADE_DEFAULT_FEATURES[2]],
            },
            "4-5": {
                "grades": [4, 5],
                "feature_codes": GRADE_DEFAULT_FEATURES[4],
                "feature_labels": [_code_to_label[c] for c in GRADE_DEFAULT_FEATURES[4]],
            },
            "6-8": {
                "grades": [6, 7, 8],
                "feature_codes": GRADE_DEFAULT_FEATURES[6],
                "feature_labels": [_code_to_label[c] for c in GRADE_DEFAULT_FEATURES[6]],
            },
        },
        "per_grade": {
            str(g): {
                "feature_codes": codes,
                "feature_labels": [_code_to_label[c] for c in codes],
            }
            for g, codes in GRADE_DEFAULT_FEATURES.items()
        },
    }

    # ── Feature normalization ────────────────────────────────────────────────
    normalization_schema = {
        "_description": (
            "Five raw count features are normalized to per-100-words before "
            "being passed to the classifier and FeatureScorer. This prevents "
            "length confounding: a 1000-word story naturally produces more "
            "unique words than a 100-word snippet regardless of vocabulary richness. "
            "Normalization was applied identically to the NCERT training data and "
            "to all inference inputs."
        ),
        "formula": "normalized = (raw_count / t_word) * 100.0",
        "denominator": "t_word (LFTK total word count, including stop words)",
        "unit_after_normalization": "per 100 words",
        "normalized_features": {
            "t_uword": {
                "raw_description": "Total unique word count",
                "ncert_mean_normalized": 41.70,
                "ncert_std_normalized":  10.60,
            },
            "t_stopword": {
                "raw_description": "Total stop word count",
                "ncert_mean_normalized": 54.95,
                "ncert_std_normalized":  5.75,
            },
            "t_syll3": {
                "raw_description": "Total count of words with 3+ syllables",
                "ncert_mean_normalized": 1.26,
                "ncert_std_normalized":  1.35,
            },
            "to_TreeH_C": {
                "raw_description": "Total summed parse-tree height across all sentences",
                "ncert_mean_normalized": 96.67,
                "ncert_std_normalized":  3.41,
            },
            "to_FTree_C": {
                "raw_description": "Total flat-tree count (number of parse-tree nodes)",
                "ncert_mean_normalized": 82.01,
                "ncert_std_normalized":  13.20,
            },
        },
    }

    # ── Word-level attribute keys ────────────────────────────────────────────
    word_attributes_schema = {
        "_description": "Documentation of all keys present in each word object under sentences[].words[].",
        "top_level": {
            "word_index":       "Global word index (0-based, across the whole text)",
            "sent_word_index":  "Word position within its sentence (0-based)",
            "text":             "Surface form as it appears in the original text",
            "lemma":            "Base / dictionary form (spaCy lemmatization)",
            "pos":              "Universal POS tag (NOUN, VERB, ADJ, ADV, PROPN, DET, ADP, …)",
            "tag":              "Fine-grained Penn Treebank tag (NN, VBZ, JJ, …)",
            "dep_relation":     "Syntactic dependency relation to the head token (nsubj, dobj, amod, …)",
            "head_text":        "Surface form of the syntactic head of this word",
            "is_content_word":  "True if POS in {NOUN, VERB, ADJ, ADV, PROPN}",
        },
        "surface": {
            "syllable_count":      "Number of syllables (via espeak-ng phonemizer)",
            "n_phonemes":          "Number of phonemes",
            "n_chars":             "Character length (excluding punctuation)",
            "ppc":                 "Phoneme-per-character ratio (higher = more phonemically transparent)",
            "spc":                 "Syllable-per-character ratio",
            "orthographic_depth":  "Tier label: 'shallow' (ppc≥0.5), 'medium', or 'deep' (ppc<0.3)",
            "is_polysyllabic":     "True if syllable_count ≥ 3",
            "syllable_chunks":     "List of syllable strings, e.g. ['cat', 'a', 'log'] for 'catalog'",
        },
        "morphology": {
            "morpheme_count": "Number of morphemes (root + affixes)",
            "morphemes":      "List of {text, role} where role is 'root', 'prefix', or 'suffix'",
            "is_compound":    "True if the word contains two root morphemes",
        },
        "lexical": {
            "cefr_level":       "CEFR vocabulary band: A1, A2, B1, B2, C1, C2, or null",
            "oxford_band":      "'3000' (in Oxford 3000), '5000' (Oxford 5000 only), 'off_list', or null for named entities",
            "aoa_norm":         "Normalised Age-of-Acquisition score [0, 1] (Kuperman 2012 + Brysbaert & Biemiller 2017, clamped 3y→0, 15y→1). Higher = acquired later = harder. Null for named entities, Indic-context words, and words absent from both tables without a Zipf fallback. Used by the D3 'Difficult Words' view: words with aoa_norm >= threshold are highlighted. See schema.difficult_words_highlight for threshold details.",
            "aoa_source":       "Data source for aoa_norm: 'Kuperman 2012', 'Brysbaert & Biemiller 2017', 'Zipf ≈ X.X (frequency-based proxy)', or null",
            "word_difficulty":  "Per-word difficulty score = 5.0 - concreteness (Brysbaert 2014). Range 0–4; higher = more abstract = harder. Null if the word has no concreteness rating. Indic-context words are excluded from the story-level mean (see schema.radar.features.word_difficulty).",
            "concreteness":     "Raw Brysbaert 2014 concreteness rating (1=abstract, 5=concrete), or null",
            "dale_chall_easy":  "True if the word (or its lemma) is in the Dale-Chall 3000 familiar-word list",
            "warriner_valence": "Warriner et al. (2013) valence score (1=negative, 5=neutral, 9=positive), or null",
            "zipf_frequency":   "Zipf-scale word frequency in English (wordfreq library). 1=rare, 7=very common",
            "is_indic_word":    "True if the word is flagged as Indian-context by the Bhasha-Wiki-Indic lexicon",
        },
        "syntactic": {
            "clause_depth":  "Depth of this word in the parse tree (0 = root)",
            "dep_relation":  "Dependency relation label (mirrors top-level dep_relation)",
            "head_text":     "Surface form of the syntactic head (mirrors top-level head_text)",
        },
        "ner": {
            "_description": "null if the word is not part of a named entity; otherwise an object with:",
            "label":        "spaCy NER label: PERSON, GPE, LOC, ORG, NORP, FAC, EVENT, WORK_OF_ART, PRODUCT, LANGUAGE, LAW",
            "entity_text":  "Full entity span as it appears in the text (may span multiple words)",
        },
        "synonyms": {
            "_description": "WordNet synonyms for content words (NOUN/VERB/ADJ/ADV/PROPN). Empty list for function words.",
            "word":         "Candidate synonym (lowercase, single or multi-word)",
            "pos":          "POS tag of the candidate (noun, verb, adj, adv)",
            "definition":   "WordNet synset definition for context",
        },
    }

    # ── Sentence-level attribute keys ────────────────────────────────────────
    sentence_attributes_schema = {
        "_description": "Documentation of all keys present in each sentence object under sentences[].",
        "top_level": {
            "index":      "Sentence index (0-based)",
            "text":       "Raw sentence string",
            "char_start": "Character offset of the sentence start in the original text",
            "char_end":   "Character offset of the sentence end in the original text",
        },
        "surface": {
            "word_count":              "Number of tokens (excluding punctuation) in the sentence",
            "avg_syllables_per_word":  "Mean syllable count per word in this sentence",
            "polysyllabic_word_count": "Number of words with 3+ syllables in this sentence",
        },
        "syntactic": {
            "word_count":      "Same as surface.word_count",
            "tree_height":     "Maximum parse-tree depth (root-to-leaf) for this sentence",
            "clause_count":    "Estimated number of clauses (verbal predicates)",
            "is_long_outlier": "True if this sentence is unusually long compared to others in the text",
        },
        "coherence": {
            "_description": "Sentence-to-sentence coherence signals. Index i refers to similarity between sentence i-1 and sentence i.",
            "cosine_sim_to_prev":           "SBERT (all-MiniLM-L6-v2) cosine similarity to the preceding sentence. null for the first sentence.",
            "cosine_sim_to_next":           "SBERT cosine similarity to the following sentence. null for the last sentence.",
            "content_word_overlap_to_prev": "Jaccard overlap of content-word lemma sets between this and the preceding sentence. null for the first sentence.",
            "content_word_overlap_to_next": "Jaccard overlap to the following sentence. null for the last sentence.",
            "connectives":                  "List of discourse connectives found in this sentence — see schema.connectives for taxonomy.",
        },
    }

    # ── Story-level attribute keys ───────────────────────────────────────────
    story_attributes_schema = {
        "_description": "Documentation of all keys under story{}.",
        "grade": {
            "predicted":         "Predicted grade as an integer (2–8), from the RF classifier or radar mean",
            "classifier_output": {
                "grade":        "Predicted grade (int)",
                "confidence":   "Probability of the predicted class (0–1)",
                "probabilities": "dict mapping grade string to probability, e.g. {'2': 0.05, '3': 0.12, …}",
            },
        },
        "radar": {
            "_description": "11-feature radar payload. Each key is a feature code from schema.radar.features.",
            "label":            "Human-readable axis label",
            "heading":          "Axis group: Surface / Morphology / Lexical / Syntactic / Cohesion / Coherence",
            "raw_value":        "Raw feature value as extracted (units depend on feature — see schema.radar.features[code].unit)",
            "z_score":          "Sign-corrected z-score relative to full NCERT corpus distribution (clamped to ±3)",
            "grade_continuous": "Continuous grade-equivalent value from the linear regression fit (clamped to [1.5, 8.5])",
            "ncert_band": {
                "lo":     "Lower bound (mean - 1 SD) of the NCERT target-grade band in grade-equivalent space",
                "mean":   "Mean of the NCERT target-grade band",
                "hi":     "Upper bound (mean + 1 SD) of the NCERT target-grade band",
                "z_lo":   "Corresponding lower bound in sign-corrected z-space",
                "z_mean": "Mean in sign-corrected z-space",
                "z_hi":   "Upper bound in sign-corrected z-space",
            },
        },
        "readability":  "Standard readability formula scores — see schema.readability_formulae for descriptions.",
        "raw_features": "Full extracted feature dict (all ~64 features fed to the classifier). Keys match the NCERT Excel columns.",
    }

    schema = {
        "_description": (
            "Complete documentation of every constant, scale, mapping, and "
            "scoring convention used in this JSON. "
            "Read this section to interpret any numeric value without touching "
            "source code. All sub-sections are self-contained."
        ),
        "corpus":                 corpus,
        "radar":                  radar_schema,
        "grade_default_features": grade_defaults_schema,
        "difficult_words_highlight": aoa_highlight_schema,
        "readability_formulae":   readability_schema,
        "connectives":            connectives_schema,
        "feature_normalization":  normalization_schema,
        "word_attributes":        word_attributes_schema,
        "sentence_attributes":    sentence_attributes_schema,
        "story_attributes":       story_attributes_schema,
    }

    _SCHEMA_CACHE = schema
    return schema


# ─── Main export function ─────────────────────────────────────────────────────


def export_analysis(text: str, target_grade: int = 5) -> dict[str, Any]:
    """Run the full analysis pipeline and return a nested JSON-serialisable dict.

    Top-level structure:
    ```
    {
      "meta":       { word_count, sentence_count, target_grade, generated_at },
      "schema":     { … complete documentation of all fields and constants … },
      "story":      { grade, radar, readability, raw_features },
      "sentences":  [
        { index, text, char_start, char_end,
          surface: { … },
          syntactic: { … },
          coherence: { cosine_sim_to_prev/next, content_overlap_to_prev/next,
                       connectives: [...] },
          words: [
            { word_index, sent_word_index, char_start, char_end,
              text, lemma, pos, tag, dep_relation, head_text,
              is_content_word,
              surface: { … },
              morphology: { … },
              lexical: { … },
              syntactic: { … },
              ner: null | { label, entity_text },
              synonyms: [ { word, pos, definition }, ... ]
            }, ...
          ]
        }, ...
      ]
    }
    ```
    See the ``"schema"`` key for full field-by-field documentation.
    """
    if not text or not text.strip():
        return {"error": "empty text"}

    # ── Story-level scoring ─────────────────────────────────────────────────
    from .feature_extractor import get_extractor
    from .feature_scoring import get_feature_scorer, RADAR_FEATURES
    from .grade_classifier import get_classifier

    raw_features = get_extractor().extract(text)
    per_feature  = get_feature_scorer().score(raw_features, target_grade=target_grade)

    try:
        clf_out = get_classifier().predict(raw_features)
    except Exception as e:  # noqa: BLE001
        clf_out = {"error": str(e)}

    if clf_out.get("grade") is not None:
        predicted_grade = int(clf_out["grade"])
    else:
        grades = [e["grade_continuous"] for e in per_feature.values()
                  if e.get("grade_continuous") is not None]
        predicted_grade = int(round(mean(grades))) if grades else 5

    # Serialisable raw features (replace non-finite with None)
    raw_feats_clean: dict[str, Any] = {}
    for k, v in raw_features.items():
        try:
            f = float(v)
            raw_feats_clean[k] = None if not np.isfinite(f) else round(f, 6)
        except (TypeError, ValueError):
            raw_feats_clean[k] = v

    # Radar: all 11 features
    radar: dict[str, Any] = {}
    for code, label, heading in RADAR_FEATURES:
        entry = per_feature.get(code, {})
        radar[code] = {
            "label":            label,
            "heading":          heading,
            "raw_value":        entry.get("raw_value"),
            "z_score":          entry.get("z"),
            "grade_continuous": entry.get("grade_continuous"),
            "ncert_band":       entry.get("ncert_band"),
        }

    # Readability
    try:
        import textstat
        readability = {
            "Flesch Reading Ease":  round(textstat.flesch_reading_ease(text), 2),
            "Flesch-Kincaid Grade": round(textstat.flesch_kincaid_grade(text), 2),
            "SMOG Index":           round(textstat.smog_index(text), 2),
            "ARI":                  round(textstat.automated_readability_index(text), 2),
            "Coleman-Liau":         round(textstat.coleman_liau_index(text), 2),
            "Dale-Chall":           round(textstat.dale_chall_readability_score(text), 2),
            "Gunning Fog":          round(textstat.gunning_fog(text), 2),
            "Linsear Write":        round(textstat.linsear_write_formula(text), 2),
        }
    except Exception:
        readability = {}

    # ── Per-word dimension analyzers ────────────────────────────────────────
    from .dimensions import d1_surface, d2_morphology, d3_lexical, d4_syntactic

    d1_analysis = d1_surface.analyze(text)
    d2_analysis = d2_morphology.analyze(text)
    d3_analysis = d3_lexical.analyze(text)
    d4_analysis = d4_syntactic.analyze(text)

    # Extract word-only tokens in order (same spaCy tokenisation for all).
    d1_words = [t for t in d1_analysis["tokens"] if t.get("kind") == "word"]
    d2_words = [t for t in d2_analysis["tokens"] if t.get("kind") == "word"]
    d3_words = [t for t in d3_analysis["tokens"] if t.get("kind") == "word"]

    # Flatten D4 tokens preserving per-sentence clause depth.
    d4_word_list: list[dict] = []
    for sent_data in d4_analysis["sentences"]:
        for tok in sent_data["tokens"]:
            if not tok.get("is_space") and not tok.get("is_punct"):
                d4_word_list.append(tok)

    # Validate alignment (graceful fallback: None for missing entries).
    n_words = len(d1_words)

    def _safe(lst: list, i: int) -> Optional[dict]:
        return lst[i] if i < len(lst) else None

    # ── NER tagging ─────────────────────────────────────────────────────────
    from .nlp import get_spacy_ner
    ner_doc = get_spacy_ner()(text)
    ner_map = _build_ner_map(ner_doc)

    # Build token-index → NER tag.  ner_doc uses the same tokenisation.
    ner_by_global_word_idx: dict[int, dict] = {}
    word_idx = 0
    for tok in ner_doc:
        if tok.is_alpha and not tok.is_space:
            if tok.i in ner_map:
                ner_by_global_word_idx[word_idx] = ner_map[tok.i]
            word_idx += 1

    # ── Lexical word-level lookup tables ───────────────────────────────────
    from .utils.concreteness import get_concreteness_table

    conc_table: dict[str, float] = {}
    warr_table: dict[str, float] = {}

    try:
        conc_table = get_concreteness_table()
    except Exception:
        pass
    try:
        import csv as _csv
        from pathlib import Path as _Path
        from .config import WARRINER_CSV as _warr_path
        if _warr_path.exists():
            with _warr_path.open(encoding="utf-8") as fh:
                for row in _csv.DictReader(fh):
                    w = (row.get("Word") or "").strip().lower()
                    try:
                        warr_table[w] = float(row.get("V.Mean.Sum", ""))
                    except (TypeError, ValueError):
                        pass
    except Exception:
        pass

    def _lookup_concreteness(lemma: str, surface: str) -> Optional[float]:
        return conc_table.get(lemma.lower()) or conc_table.get(surface.lower())

    def _lookup_warriner(lemma: str, surface: str) -> Optional[float]:
        return warr_table.get(lemma.lower()) or warr_table.get(surface.lower())

    # ── Sentence-level coherence (SBERT cosine sim + content-word overlap) ──
    from .nlp import get_sentence_transformer
    sbert = get_sentence_transformer()

    sent_texts = [s["raw_text"] for s in d4_analysis["sentences"] if s["raw_text"]]
    cosine_sims: list[Optional[float]] = [None] * len(sent_texts)
    if len(sent_texts) >= 2:
        try:
            embs = sbert.encode(sent_texts, show_progress_bar=False,
                                normalize_embeddings=True)
            for i in range(1, len(embs)):
                cosine_sims[i] = round(float(np.dot(embs[i - 1], embs[i])), 4)
        except Exception:
            pass

    # Content-word Jaccard overlap between adjacent sentences.
    CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
    from .nlp import get_spacy as _get_spacy
    _nlp = _get_spacy()
    _plain_doc = _nlp(text)
    plain_sents = list(_plain_doc.sents)

    cw_overlap: list[Optional[float]] = [None] * len(plain_sents)
    for i in range(1, len(plain_sents)):
        s1 = {t.lemma_.lower() for t in plain_sents[i - 1]
              if t.pos_ in CONTENT_POS and t.is_alpha}
        s2 = {t.lemma_.lower() for t in plain_sents[i]
              if t.pos_ in CONTENT_POS and t.is_alpha}
        union = s1 | s2
        if union:
            cw_overlap[i] = round(len(s1 & s2) / len(union), 4)

    # ── Assemble sentences with words ───────────────────────────────────────
    # Build char-offset map for each sentence.
    sent_char_offsets: list[tuple[int, int]] = []
    running = 0
    for sent in plain_sents:
        start = text.find(sent.text.strip(), running)
        if start == -1:
            start = running
        end = start + len(sent.text.strip())
        sent_char_offsets.append((start, end))
        running = max(running, end)

    sentences_out: list[dict] = []
    global_word_idx = 0

    for si, sent_data in enumerate(d4_analysis["sentences"]):
        sent_text = sent_data["raw_text"]
        char_start, char_end = (sent_char_offsets[si]
                                if si < len(sent_char_offsets) else (0, 0))
        n_sent_words = sent_data["n_words"]

        syll_counts_in_sent: list[int] = []
        polycount = 0

        words_out: list[dict] = []
        sent_word_idx = 0

        for tok in sent_data["tokens"]:
            if tok.get("is_space") or tok.get("is_punct"):
                continue

            d1t = _safe(d1_words, global_word_idx)
            d2t = _safe(d2_words, global_word_idx)
            d3t = _safe(d3_words, global_word_idx)
            d4t = tok

            word_text = tok.get("text", "")
            lemma     = d3t.get("lemma", word_text) if d3t else word_text
            pos       = tok.get("pos", "")
            tag       = d3t.get("pos", "") if d3t else ""
            dep       = tok.get("dep", "")
            head      = tok.get("head_text", "")

            is_content = pos in CONTENT_POS

            if d1t:
                syll_counts_in_sent.append(d1t.get("syll_count", 1))
                if d1t.get("is_polysyllabic"):
                    polycount += 1

            conc_val   = _lookup_concreteness(lemma, word_text)
            warr_val   = _lookup_warriner(lemma, word_text)

            synonyms = _get_synonyms(word_text, lemma, pos) if is_content else []

            words_out.append({
                "word_index":       global_word_idx,
                "sent_word_index":  sent_word_idx,
                "text":             word_text,
                "lemma":            lemma,
                "pos":              pos,
                "tag":              tag,
                "dep_relation":     dep,
                "head_text":        head,
                "is_content_word":  is_content,
                "surface":     _word_surface(d1t),
                "morphology":  _word_morphology(d2t),
                "lexical":     _word_lexical(d3t, conc_val, warr_val),
                "syntactic":   _word_syntactic(d4t),
                "ner":         ner_by_global_word_idx.get(global_word_idx),
                "synonyms":    synonyms,
            })

            global_word_idx += 1
            sent_word_idx   += 1

        avg_syll = (round(mean(syll_counts_in_sent), 2)
                    if syll_counts_in_sent else None)

        sentences_out.append({
            "index":     si,
            "text":      sent_text,
            "char_start": char_start,
            "char_end":   char_end,
            "surface": {
                "word_count":              n_sent_words,
                "avg_syllables_per_word":  avg_syll,
                "polysyllabic_word_count": polycount,
            },
            "syntactic": {
                "word_count":       n_sent_words,
                "tree_height":      sent_data.get("max_depth", 0),
                "clause_count":     sent_data.get("n_clauses", 1),
                "is_long_outlier":  sent_data.get("is_long", False),
            },
            "coherence": {
                # cosine_sims[i] = sim(sentence i-1, sentence i)
                "cosine_sim_to_prev":           cosine_sims[si] if si > 0 else None,
                "cosine_sim_to_next":           cosine_sims[si + 1] if si + 1 < len(cosine_sims) else None,
                "content_word_overlap_to_prev": cw_overlap[si] if si > 0 else None,
                "content_word_overlap_to_next": cw_overlap[si + 1] if si + 1 < len(cw_overlap) else None,
                "connectives":                  _find_connectives(sent_text),
            },
            "words": words_out,
        })

    # ── Final assembly ───────────────────────────────────────────────────────
    return {
        "meta": {
            "word_count":      n_words,
            "sentence_count":  len(sentences_out),
            "target_grade":    target_grade,
            "generated_at":    datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        },
        "schema":  _build_schema(target_grade),
        "story": {
            "grade": {
                "predicted":         predicted_grade,
                "classifier_output": clf_out,
            },
            "radar":        radar,
            "readability":  readability,
            "raw_features": raw_feats_clean,
        },
        "sentences": sentences_out,
    }
