"""Dimension 2 — Morphological complexity.

Morphemes are obtained from the `morphemes` package (MorphoLex-backed lookup),
with two fallbacks (see `utils.morph_parser`):
  * compound split for words missing from MorphoLex (firefighter, schoolteacher…)
  * trailing inflection detection by comparing surface to canonical form
    (cats → cat + s; running → run + ning; jumped → jump + ed)

Visualization (no whitespace between morphemes):
  * Word-level background **gradient** by morpheme count — light for monomorphemic,
    progressively darker as morpheme density grows (max in document = darkest).
  * Within a word, morpheme **role** is conveyed by typography:
      - root / lemma     → bold, base color (compounds keep two roots in bold)
      - prefix           → italic, slightly lighter alternation
      - suffix           → italic, slightly darker alternation
      - inflection       → italic + thin underline
  * Boundaries are shown by alternating subtle shading, not whitespace.
"""
from __future__ import annotations
from html import escape
from statistics import mean
from typing import Optional

from ..nlp import get_spacy
from ..utils.morph_parser import parse_word, Morpheme
from ..utils.color import lerp, darken
from ..utils.synonyms import syn_data_attrs
from ..render import render_legend, render_metrics, render_page


# Word-level density gradient: 1 morpheme → light, max → darkest.
_DENSITY_LIGHT = "#d6f5d6"
_DENSITY_DARK = "#4a9e5c"

# Morpheme-role tints (subtle, layered on top of the density background).
_ALT_DELTA = 0.12   # alternating shade strength inside a word


def _align_to_surface(surface: str, segments: list[Morpheme]) -> list[tuple[int, int, str]]:
    """Return (start, end, role) char-offset spans on the surface.

    Two cases:
      * sum(len(seg)) == len(surface): direct char-for-char assignment.
      * otherwise: proportional scaling so spans cover the entire surface
        (the inflection-stripping happens before alignment, so 'cats' becomes
        [cat, s] and aligns exactly).
    """
    if not segments:
        return [(0, len(surface), "root")]

    canon_total = sum(len(s.text) for s in segments)
    if canon_total == 0:
        return [(0, len(surface), "root")]

    spans: list[tuple[int, int, str]] = []
    if canon_total == len(surface):
        pos = 0
        for s in segments:
            spans.append((pos, pos + len(s.text), s.label))
            pos += len(s.text)
        return spans

    # Proportional scaling — used when canonical and surface differ in length
    # (epenthesis, vowel change, etc.).
    pos = 0
    for i, s in enumerate(segments):
        if i == len(segments) - 1:
            end = len(surface)
        else:
            end = pos + max(1, round(len(s.text) * len(surface) / canon_total))
            end = min(end, len(surface) - (len(segments) - i - 1))  # keep room for remaining
        spans.append((pos, end, s.label))
        pos = end
    return spans


def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)

    # Sentence text per token — for Lesk WSD context and click-to-highlight.
    sent_text: dict[int, str] = {}
    try:
        for sent in doc.sents:
            s = sent.text.strip()
            for tok in sent:
                sent_text[tok.i] = s
    except Exception:
        pass

    tokens: list[dict] = []
    morpheme_counts: list[int] = []

    for tok in doc:
        if tok.is_space:
            tokens.append({"kind": "space", "text": tok.text_with_ws})
            continue
        if not tok.is_alpha:
            tokens.append({"kind": "punct", "text": tok.text, "ws": tok.whitespace_})
            continue

        segments = parse_word(tok.text)
        spans = _align_to_surface(tok.text.lower(), segments)
        n_roots = sum(1 for s in segments if s.label == "root")
        morpheme_counts.append(len(segments))

        tokens.append({
            "kind": "word",
            "text": tok.text,
            "ws": tok.whitespace_,
            "lemma": tok.lemma_,
            "pos": tok.pos_,
            "segments": [(s.text, s.label) for s in segments],
            "spans": spans,
            "morpheme_count": len(segments),
            "is_compound": n_roots > 1,
            "sentence": sent_text.get(tok.i, ""),
        })

    if morpheme_counts:
        max_count = max(morpheme_counts)
    else:
        max_count = 1

    for t in tokens:
        if t["kind"] == "word":
            # Density 0..1 across the document.
            t["density"] = (t["morpheme_count"] - 1) / max(1, max_count - 1) if max_count > 1 else 0.0

    return {
        "tokens": tokens,
        "metrics": {
            "avg_morphemes_per_word": round(mean(morpheme_counts), 2) if morpheme_counts else 0.0,
            "total_words": len(morpheme_counts),
            "max_morphemes_in_word": max_count,
            "polymorphemic_words": sum(1 for c in morpheme_counts if c >= 3),
            "compound_words": sum(1 for t in tokens if t.get("is_compound")),
        },
    }


# ─── Rendering ──────────────────────────────────────────────────────────────


def _density_bg(density: float) -> str:
    return lerp(_DENSITY_LIGHT, _DENSITY_DARK, density)


def _role_style(role: str, base_bg: str, alt_idx: int) -> tuple[str, str]:
    """Return (background, extra_css) for a given morpheme role.

    `alt_idx` alternates 0/1 so consecutive morphemes have visibly different
    backgrounds even though they share the same word-level base.
    """
    bg = darken(base_bg, _ALT_DELTA) if alt_idx % 2 else base_bg
    if role == "root":
        return bg, "font-weight:600;"
    if role == "prefix":
        return bg, "font-style:italic; opacity:0.92;"
    if role == "suffix":
        return bg, "font-style:italic; opacity:0.92;"
    if role == "inflection":
        # High-contrast magenta underline against the green density gradient
        # — old #888 was too feeble against the bg shade.
        return bg, ("font-style:italic; opacity:1.0; "
                    "text-decoration:underline; text-decoration-color:#d6336c; "
                    "text-decoration-thickness:2.5px; text-underline-offset:3px;")
    return bg, ""


def _render_word(tok: dict, with_synonyms: bool = False) -> str:
    base_bg = "transparent" if tok["morpheme_count"] == 1 else _density_bg(tok["density"])
    text = tok["text"]
    spans = tok["spans"]

    parts = []
    for i, (start, end, role) in enumerate(spans):
        bg, css = _role_style(role, base_bg, i)
        seg_text = text[start:end] if end > start else ""
        if not seg_text:
            continue
        parts.append(
            f'<span style="background:{bg}; {css}">{escape(seg_text)}</span>'
        )

    title = (
        f"lemma={tok['lemma']}; "
        f"morphemes={tok['morpheme_count']} ({'+'.join(s for s,_ in tok['segments'])}); "
        + ("compound; " if tok["is_compound"] else "")
        + f"density={tok['density']:.2f}"
    )
    syn_attrs = (syn_data_attrs(tok["text"], lemma=tok.get("lemma", ""),
                                pos_tag=tok.get("pos", ""),
                                sentence=tok.get("sentence", ""))
                 if with_synonyms else "")
    return (
        f'<span title="{escape(title)}"{syn_attrs} '
        f'style="border-radius:3px; padding:1px 1px;">'
        f'{"".join(parts)}</span>{escape(tok.get("ws", ""))}'
    )


def render(text: str, analysis: Optional[dict] = None,
           condensed: bool = False) -> str:
    if analysis is None:
        analysis = analyze(text)

    body_parts = []
    for tok in analysis["tokens"]:
        if tok["kind"] == "word":
            body_parts.append(_render_word(tok, with_synonyms=condensed))
        elif tok["kind"] == "punct":
            body_parts.append(escape(tok["text"]) + escape(tok.get("ws", "")))
        else:
            body_parts.append(escape(tok["text"]))
    body_html = "".join(body_parts)

    legend = render_legend([
        (f"background:{_DENSITY_LIGHT};", "1 morpheme", "lightest shade"),
        (f"background:{lerp(_DENSITY_LIGHT, _DENSITY_DARK, 0.5)};",
         "more morphemes →", "darker as density grows"),
        (f"background:{_DENSITY_DARK};",
         f"max ({analysis['metrics']['max_morphemes_in_word']}) morphemes", "darkest"),
        ("background:#fff; font-weight:600;", "Root / lemma",
         "bold; compounds keep ≥2 roots in bold"),
        ("background:#fff; font-style:italic;", "Prefix / suffix",
         "italic; alternating shade marks the boundary"),
        ("background:#fff; font-style:italic; "
         "text-decoration:underline #d6336c; text-decoration-thickness:2.5px;",
         "Inflection (-s, -ed, -ing…)", "italic + magenta underline"),
    ])

    m = analysis["metrics"]
    metrics_html = render_metrics({
        "Words": m["total_words"],
        "Avg morphemes/word": m["avg_morphemes_per_word"],
        "Polymorphemic (≥3)": m["polymorphemic_words"],
        "Compounds": m["compound_words"],
        "Max morphemes": m["max_morphemes_in_word"],
    })

    return render_page(
        "Dimension 2 — Morphological Complexity",
        legend,
        metrics_html,
        body_html,
    )
