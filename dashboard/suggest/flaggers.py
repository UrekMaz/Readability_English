"""NLP-based sentence flaggers for each suggestion type.

Each function runs the dimension-specific analyze() on the input text and
returns the sentences most in need of editing, ranked by severity.

Public surface:
    FlaggedSentence  — dataclass with per-sentence diagnostic data
    flag_surface_words(text, direction, target_grade) -> list[FlaggedSentence]
    flag_morphological_complexity(...)
    flag_vocabulary_difficulty(...)
    flag_sentence_length(...)
    flag_sentence_depth(...)
    flag_coherence_flow(...)
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional


# ─── Data class ──────────────────────────────────────────────────────────────


@dataclass
class FlaggedSentence:
    sentence_index: int           # 0-based index in the full text
    sentence: str                 # raw sentence text
    flagged_items: list[str]      # descriptive strings: word + metric value
    severity: float               # 0..1 (higher = worse / more deviation)
    feature_values: dict = field(default_factory=dict)
    context_before: Optional[str] = None   # preceding sentence (used for D7)


# ─── Internal helpers ─────────────────────────────────────────────────────────


def _group_words_by_sentence(tokens: list[dict]) -> list[tuple[str, list[dict]]]:
    """Group word tokens by their 'sentence' field, preserving document order.

    D1/D2/D3 analyze() returns a flat token list where each word token carries
    ``tok["sentence"]`` = the sentence text it belongs to.  This groups them
    back into per-sentence buckets while keeping insertion order.
    """
    seen: "OrderedDict[str, list[dict]]" = OrderedDict()
    for tok in tokens:
        if tok.get("kind") != "word":
            continue
        sent = tok.get("sentence", "").strip()
        if not sent:
            continue
        if sent not in seen:
            seen[sent] = []
        seen[sent].append(tok)
    return list(seen.items())


def _ncert_raw_mean(feature_code: str, grade: int) -> Optional[float]:
    """Invert the FeatureScorer's per-grade z-band back to raw feature space.

    FeatureScorer.bands_z[code][grade] → (z_mean, z_sd) where z_mean is the
    sign-corrected z-score mean for that grade.  Inverting:
        z_corrected = (raw − ncert_mean) / ncert_sd × sign
        raw ≈ ncert_mean + (z_mean / sign) × ncert_sd
    Returns None if scorer or data is unavailable (cold or venv mismatch).
    """
    try:
        from dashboard.feature_scoring import get_feature_scorer
        scorer = get_feature_scorer()
        stat = scorer.stats.get(feature_code)
        band_z = scorer.bands_z.get(feature_code, {}).get(grade)
        if stat is None or band_z is None:
            return None
        z_mean, _ = band_z
        sign = stat.sign or 1
        return float(stat.mean + (z_mean / sign) * stat.std)
    except Exception:
        return None


# Fallback approximate NCERT means for the key features (from NCERT corpus).
# Used only when FeatureScorer is unavailable (e.g. unit-test without venv).
_APPROX_MEANS: dict[str, dict[int, float]] = {
    "a_syll_pw":  {2: 1.44, 3: 1.48, 4: 1.52, 5: 1.57, 6: 1.62, 7: 1.67, 8: 1.72},
    "a_word_ps":  {2: 8.5,  3: 10.0, 4: 11.5, 5: 13.0, 6: 14.5, 7: 16.0, 8: 18.0},
    "as_TreeH_C": {2: 4.0,  3: 5.0,  4: 6.0,  5: 7.0,  6: 8.0,  7: 9.0,  8: 10.0},
}


def _grade_mean(feature_code: str, grade: int) -> float:
    v = _ncert_raw_mean(feature_code, grade)
    if v is not None:
        return v
    return _APPROX_MEANS.get(feature_code, {}).get(grade, 1.5)


# ─── D1 Surface — syllable count ─────────────────────────────────────────────


def flag_surface_words(
    text: str,
    direction: str,
    target_grade: int,
    max_sentences: int = 5,
) -> list[FlaggedSentence]:
    """Flag sentences with too many (simplify) or too few (complexify) polysyllabic words.

    direction "down" → replace long words with shorter ones.
    direction "up"   → replace short words with longer ones.
    """
    from dashboard.dimensions.d1_surface import analyze
    analysis = analyze(text)
    sentences = _group_words_by_sentence(analysis["tokens"])

    grade_mean = _grade_mean("a_syll_pw", target_grade)
    flagged: list[FlaggedSentence] = []

    for idx, (sent_text, word_toks) in enumerate(sentences):
        if not word_toks:
            continue
        avg_syll = sum(t.get("syll_count", 1) for t in word_toks) / len(word_toks)

        if direction == "down":
            # Flag if sentence is above target grade syllable mean
            thresh = grade_mean + 0.08
            if avg_syll > thresh:
                hard = sorted(
                    [t for t in word_toks if t.get("syll_count", 1) > 2],
                    key=lambda t: -t.get("syll_count", 1),
                )[:6]
                if hard:
                    flagged.append(FlaggedSentence(
                        sentence_index=idx,
                        sentence=sent_text,
                        flagged_items=[
                            f"{t['text']} ({t.get('syll_count', 1)} syllables)"
                            for t in hard
                        ],
                        severity=min(1.0, (avg_syll - thresh) / 0.3),
                        feature_values={
                            "avg_syllables_per_word": round(avg_syll, 2),
                            "ncert_grade_target": round(grade_mean, 2),
                        },
                    ))
        else:  # up
            thresh = grade_mean - 0.08
            if avg_syll < thresh:
                mono = [
                    t["text"] for t in word_toks
                    if t.get("syll_count", 1) == 1 and len(t["text"]) > 3
                ][:6]
                if mono:
                    flagged.append(FlaggedSentence(
                        sentence_index=idx,
                        sentence=sent_text,
                        flagged_items=mono,
                        severity=min(1.0, (thresh - avg_syll) / 0.3),
                        feature_values={
                            "avg_syllables_per_word": round(avg_syll, 2),
                            "ncert_grade_target": round(grade_mean, 2),
                        },
                    ))

    flagged.sort(key=lambda x: -x.severity)
    return flagged[:max_sentences]


# ─── D2 Morphology ────────────────────────────────────────────────────────────


def flag_morphological_complexity(
    text: str,
    direction: str,
    target_grade: int,
    max_sentences: int = 5,
) -> list[FlaggedSentence]:
    """Flag sentences with too many (simplify) or too few (complexify) morphologically
    complex words.

    Proxy: words with morpheme_count ≥ 3 correlate strongly with the radar's
    "Morpho. familiarity" feature (perc_more_freq_words_morpho_family_affix_per_cw).
    """
    from dashboard.dimensions.d2_morphology import analyze
    analysis = analyze(text)
    sentences = _group_words_by_sentence(analysis["tokens"])

    # Higher grades tolerate more complex morphology; these ratios are the
    # fraction of content words with ≥3 morphemes that triggers a flag.
    _GRADE_THRESH: dict[int, float] = {
        2: 0.07, 3: 0.09, 4: 0.11, 5: 0.13, 6: 0.15, 7: 0.17, 8: 0.19,
    }
    thresh_ratio = _GRADE_THRESH.get(target_grade, 0.12)

    _CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
    flagged: list[FlaggedSentence] = []

    for idx, (sent_text, word_toks) in enumerate(sentences):
        content = [t for t in word_toks if t.get("pos", "") in _CONTENT_POS]
        if len(content) < 3:
            continue

        if direction == "down":
            complex_toks = [t for t in content if t.get("morpheme_count", 1) >= 3]
            ratio = len(complex_toks) / len(content)
            if ratio > thresh_ratio:
                flagged.append(FlaggedSentence(
                    sentence_index=idx,
                    sentence=sent_text,
                    flagged_items=[
                        f"{t['text']} ({t.get('morpheme_count', 1)} morphemes: "
                        f"{'+'.join(s for s, _ in t.get('segments', []))})"
                        for t in sorted(complex_toks,
                                        key=lambda t: -t.get("morpheme_count", 1))[:5]
                    ],
                    severity=min(1.0, (ratio - thresh_ratio) / 0.15),
                    feature_values={
                        "complex_word_ratio": round(ratio, 3),
                        "threshold_for_grade": thresh_ratio,
                    },
                ))
        else:  # up
            avg_mc = sum(t.get("morpheme_count", 1) for t in content) / len(content)
            if avg_mc < 1.5:
                mono_content = [
                    t["text"] for t in content if t.get("morpheme_count", 1) == 1
                ][:6]
                if mono_content:
                    flagged.append(FlaggedSentence(
                        sentence_index=idx,
                        sentence=sent_text,
                        flagged_items=mono_content,
                        severity=min(1.0, (1.5 - avg_mc) / 0.5),
                        feature_values={"avg_morphemes_per_content_word": round(avg_mc, 2)},
                    ))

    flagged.sort(key=lambda x: -x.severity)
    return flagged[:max_sentences]


# ─── D3 Lexical — vocabulary AoA ─────────────────────────────────────────────


def flag_vocabulary_difficulty(
    text: str,
    direction: str,
    target_grade: int,
    max_sentences: int = 5,
) -> list[FlaggedSentence]:
    """Flag sentences with too-hard (simplify) or too-easy (complexify) vocabulary.

    Uses the same Kuperman/Brysbaert AoA norms as the D3 panel.  Only content
    words (NOUN/VERB/ADJ/ADV POS tags) are scored; named entities are excluded.
    """
    from dashboard.dimensions.d3_lexical import analyze
    from dashboard.web.ui_config import resolve_aoa_threshold
    analysis = analyze(text)

    aoa_thresh = resolve_aoa_threshold(target_grade)
    sentences = _group_words_by_sentence(analysis["tokens"])

    flagged: list[FlaggedSentence] = []
    for idx, (sent_text, word_toks) in enumerate(sentences):
        content = [
            t for t in word_toks
            if not t.get("is_entity")
            and t.get("pos", "").startswith(("NN", "VB", "JJ", "RB"))
            and t.get("aoa_norm") is not None
        ]
        if not content:
            continue

        if direction == "down":
            hard = [t for t in content if t["aoa_norm"] >= aoa_thresh]
            # Flag if ≥2 hard words or 1 word significantly over threshold
            if len(hard) >= 2 or (hard and hard[0]["aoa_norm"] > aoa_thresh + 0.15):
                hard.sort(key=lambda t: -t["aoa_norm"])
                flagged.append(FlaggedSentence(
                    sentence_index=idx,
                    sentence=sent_text,
                    flagged_items=[
                        f"{t['text']} (AoA={t['aoa_norm']:.2f}, note: {t.get('aoa_note', '')})"
                        for t in hard[:6]
                    ],
                    severity=min(1.0, len(hard) / max(1, len(content))),
                    feature_values={
                        "aoa_threshold_for_grade": round(aoa_thresh, 2),
                        "hard_word_count": len(hard),
                        "content_word_count": len(content),
                    },
                ))
        else:  # up
            easy = [t for t in content if t["aoa_norm"] < aoa_thresh - 0.10]
            easy_ratio = len(easy) / len(content)
            if easy_ratio >= 0.70:
                easy.sort(key=lambda t: t["aoa_norm"])
                flagged.append(FlaggedSentence(
                    sentence_index=idx,
                    sentence=sent_text,
                    flagged_items=[
                        f"{t['text']} (AoA={t['aoa_norm']:.2f})" for t in easy[:6]
                    ],
                    severity=min(1.0, (easy_ratio - 0.5) / 0.5),
                    feature_values={
                        "aoa_threshold_for_grade": round(aoa_thresh, 2),
                        "easy_word_ratio": round(easy_ratio, 2),
                    },
                ))

    flagged.sort(key=lambda x: -x.severity)
    return flagged[:max_sentences]


# ─── D4 Syntactic — sentence length ──────────────────────────────────────────


def flag_sentence_length(
    text: str,
    direction: str,
    target_grade: int,
    max_sentences: int = 5,
) -> list[FlaggedSentence]:
    """Flag sentences that are too long (simplify) or too short (complexify)
    relative to the NCERT mean sentence length for the target grade.
    """
    from dashboard.dimensions.d4_syntactic import analyze
    analysis = analyze(text)

    target_wps = _grade_mean("a_word_ps", target_grade)
    flagged: list[FlaggedSentence] = []

    for idx, sent in enumerate(analysis["sentences"]):
        wc = sent["n_words"]
        if direction == "down":
            thresh = target_wps + 3.0
            if wc > thresh:
                flagged.append(FlaggedSentence(
                    sentence_index=idx,
                    sentence=sent["raw_text"],
                    flagged_items=[
                        f"{wc} words "
                        f"(target ≤ {int(target_wps + 2)} for Grade {target_grade})"
                    ],
                    severity=min(1.0, (wc - thresh) / 10.0),
                    feature_values={
                        "word_count": wc,
                        "ncert_mean_wps": round(target_wps, 1),
                    },
                ))
        else:  # up
            thresh = max(4, target_wps - 4.0)
            if wc < thresh:
                flagged.append(FlaggedSentence(
                    sentence_index=idx,
                    sentence=sent["raw_text"],
                    flagged_items=[
                        f"{wc} words "
                        f"(target ≥ {int(target_wps - 3)} for Grade {target_grade})"
                    ],
                    severity=min(1.0, (thresh - wc) / 6.0),
                    feature_values={
                        "word_count": wc,
                        "ncert_mean_wps": round(target_wps, 1),
                    },
                ))

    flagged.sort(key=lambda x: -x.severity)
    return flagged[:max_sentences]


# ─── D4 Syntactic — sentence depth ───────────────────────────────────────────


def flag_sentence_depth(
    text: str,
    direction: str,
    target_grade: int,
    max_sentences: int = 5,
) -> list[FlaggedSentence]:
    """Flag sentences whose parse-tree depth is above (simplify) or
    below (complexify) the target grade's expected range.
    """
    from dashboard.dimensions.d4_syntactic import analyze
    analysis = analyze(text)

    # Approximate NCERT max-clause-depth tolerance per grade
    _DEPTH_THRESH: dict[int, int] = {
        2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3
    }
    thresh = _DEPTH_THRESH.get(target_grade, 2)
    flagged: list[FlaggedSentence] = []

    for idx, sent in enumerate(analysis["sentences"]):
        d = sent["max_depth"]
        nc = sent["n_clauses"]

        if direction == "down" and d > thresh:
            flagged.append(FlaggedSentence(
                sentence_index=idx,
                sentence=sent["raw_text"],
                flagged_items=[
                    f"clause depth {d} (target ≤ {thresh} for Grade {target_grade})",
                    f"{nc} clause{'s' if nc != 1 else ''}",
                ],
                severity=min(1.0, (d - thresh) / 3.0),
                feature_values={
                    "max_clause_depth": d,
                    "n_clauses": nc,
                    "target_max_depth": thresh,
                },
            ))
        elif direction == "up" and d < thresh - 1 and sent["n_words"] >= 6:
            flagged.append(FlaggedSentence(
                sentence_index=idx,
                sentence=sent["raw_text"],
                flagged_items=[
                    f"simple structure (depth {d}, {nc} clause{'s' if nc != 1 else ''})"
                ],
                severity=min(1.0, (thresh - d) / 3.0),
                feature_values={
                    "max_clause_depth": d,
                    "n_clauses": nc,
                    "target_max_depth": thresh,
                },
            ))

    flagged.sort(key=lambda x: -x.severity)
    return flagged[:max_sentences]


# ─── D7 Coherence — sentence flow ────────────────────────────────────────────


def flag_coherence_flow(
    text: str,
    direction: str,
    max_sentences: int = 5,
) -> list[FlaggedSentence]:
    """Flag sentence pairs (direction "down") or sentences with over-explicit
    connectives (direction "up") for coherence editing.

    direction "down" → add connectives / improve flow at topic breaks.
    direction "up"   → replace simple connectives with more implicit transitions.

    Direct-speech pairs are excluded from flow flagging since low cosine
    similarity is expected and appropriate there.
    """
    from dashboard.dimensions.d7_coherence import analyze, _LOW_THRESHOLD
    analysis = analyze(text)
    sentences = analysis["sentences"]
    flagged: list[FlaggedSentence] = []

    if direction == "down":
        for i, sent in enumerate(sentences):
            sim = sent.get("sim_to_prev")
            if sim is None or i == 0:
                continue
            if sim >= _LOW_THRESHOLD:
                continue
            prev_text = sentences[i - 1]["text"]
            # Skip direct-speech pairs — low similarity is stylistically expected
            is_speech = (
                prev_text.strip().startswith('"')
                or prev_text.strip().endswith('"')
                or sent["text"].strip().startswith('"')
            )
            if is_speech:
                continue
            flagged.append(FlaggedSentence(
                sentence_index=i,
                sentence=sent["text"],
                flagged_items=[
                    f"cosine similarity = {sim:.2f} (threshold {_LOW_THRESHOLD:.2f})"
                ],
                severity=min(1.0, (_LOW_THRESHOLD - sim) / _LOW_THRESHOLD),
                context_before=prev_text,
                feature_values={
                    "cosine_similarity": round(sim, 3),
                    "low_threshold": _LOW_THRESHOLD,
                },
            ))
    else:  # up — reduce over-explicit simple connectives
        _SIMPLE = {
            "and then", "and so", "and also",
            "and ", "but ", "so ", "then ", "also ",
            "after that", "next ", "again ",
        }
        for i, sent in enumerate(sentences):
            lower = sent["text"].lower().lstrip()
            for conn in sorted(_SIMPLE, key=len, reverse=True):
                if lower.startswith(conn):
                    flagged.append(FlaggedSentence(
                        sentence_index=i,
                        sentence=sent["text"],
                        flagged_items=[
                            f"starts with simple connective: \"{conn.strip()}\""
                        ],
                        severity=0.6,
                        context_before=sentences[i - 1]["text"] if i > 0 else None,
                        feature_values={"connective": conn.strip()},
                    ))
                    break  # one flag per sentence

    flagged.sort(key=lambda x: -x.severity)
    return flagged[:max_sentences]
