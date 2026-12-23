"""Dimension 5 — Grammatical Density and Diversity.

POS tagging via spaCy.  Rendering is interactive: rather than colouring
every POS at once (a rainbow that nobody can parse), we show

  1. A row of POS toggle chips at the top.  All start off; the teacher
     clicks one or more to highlight just those classes.
  2. Above every sentence, a compact **POS-distribution bar** — a
     proportional segmented bar showing what POS classes make up that
     sentence.

Metrics:
  * Lexical density, content / function counts, TTR, noun/verb ratio (the
    last is retained but de-emphasised — see paper critique).
"""
from __future__ import annotations
from html import escape
from collections import Counter
from typing import Optional

from ..nlp import get_spacy
from ..render import render_legend, render_metrics, render_page


POS_STYLE = {
    # Saturated, well-separated hues so adjacent POS bars are visually
    # distinguishable.  Tuned against the WCAG colour-wheel and the
    # IBM-Carbon categorical-12 palette.
    "NOUN":  ("#f08e2d", "Noun"),           # orange
    "PROPN": ("#a05000", "Proper noun"),    # dark amber
    "VERB":  ("#2e7dc0", "Verb"),           # blue
    "AUX":   ("#6fa8d6", "Auxiliary"),      # light blue
    "ADJ":   ("#2c9e63", "Adjective"),      # green
    "ADV":   ("#8e57c8", "Adverb"),         # purple
    "DET":   ("#9aa0a6", "Determiner"),     # neutral gray
    "ADP":   ("#c45c14", "Preposition"),    # rust
    "PRON":  ("#d9a514", "Pronoun"),        # gold
    "CCONJ": ("#c4376d", "Coord conj"),     # magenta
    "SCONJ": ("#8c2f56", "Subord conj"),    # deep magenta
    "NUM":   ("#5b67c4", "Number"),         # indigo
    "INTJ":  ("#cf3232", "Interjection"),   # red
    "PART":  ("#6b6258", "Particle"),       # taupe
    "SYM":   ("#444444", "Symbol"),         # near-black
    "X":     ("#888888", "Other"),          # mid-gray
}
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}


def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)

    sentences: list[dict] = []
    pos_counts: Counter = Counter()
    content_lemmas: list[str] = []
    total_words = 0

    for sent in doc.sents:
        sent_pos_counts: Counter = Counter()
        sent_tokens: list[dict] = []
        for tok in sent:
            if tok.is_space:
                sent_tokens.append({"kind": "space", "text": tok.text_with_ws})
                continue
            if tok.is_punct:
                sent_tokens.append({"kind": "punct", "text": tok.text,
                                    "ws": tok.whitespace_})
                continue
            pos = tok.pos_ if tok.pos_ in POS_STYLE else "X"
            total_words += 1
            pos_counts[pos] += 1
            sent_pos_counts[pos] += 1
            if pos in CONTENT_POS:
                content_lemmas.append(tok.lemma_.lower())
            sent_tokens.append({
                "kind": "word", "text": tok.text, "ws": tok.whitespace_,
                "pos": pos, "tag": tok.tag_, "lemma": tok.lemma_,
            })
        if any(t["kind"] == "word" for t in sent_tokens):
            sentences.append({
                "tokens": sent_tokens,
                "pos_counts": dict(sent_pos_counts),
                "n_words": sum(sent_pos_counts.values()),
            })

    content_count = sum(pos_counts[p] for p in CONTENT_POS)
    function_count = total_words - content_count
    lex_density = round(content_count / total_words, 3) if total_words else 0.0
    ttr = (round(len(set(content_lemmas)) / len(content_lemmas), 3)
           if content_lemmas else 0.0)
    noun_count = pos_counts["NOUN"] + pos_counts["PROPN"]
    verb_count = pos_counts["VERB"] + pos_counts["AUX"]
    nv_ratio = round(noun_count / verb_count, 2) if verb_count else 0.0

    return {
        "sentences": sentences,
        "metrics": {
            "total_words": total_words,
            "content_words": content_count,
            "function_words": function_count,
            "lexical_density": lex_density,
            "ttr_content": ttr,
            "noun_verb_ratio": nv_ratio,
            "pos_counts": dict(pos_counts),
        },
    }


# ─── rendering ──────────────────────────────────────────────────────────────


def _render_word(tok: dict) -> str:
    bg, label = POS_STYLE[tok["pos"]]
    title = f"{label} ({tok['pos']}/{tok['tag']}); lemma={tok['lemma']}"
    return (
        f'<span class="d5-tok d5-pos-{tok["pos"]}" data-bg="{bg}" '
        f'title="{escape(title)}" '
        f'style="padding:1px 3px; margin:0 1px; border-radius:3px;">'
        f'{escape(tok["text"])}</span>'
        f'{escape(tok.get("ws", ""))}'
    )


def _pos_bar(sent: dict) -> str:
    """Compact proportional POS-distribution bar above a sentence."""
    n = max(1, sent["n_words"])
    segments = []
    for pos, count in sent["pos_counts"].items():
        pct = 100 * count / n
        bg, label = POS_STYLE.get(pos, ("#cccccc", pos))
        segments.append(
            f'<span title="{escape(label)} · {count}/{n}" '
            f'style="display:inline-block; height:8px; width:{pct:.2f}%; '
            f'background:{bg};"></span>'
        )
    return (
        '<div class="d5-bar" style="display:flex; height:8px; width:100%; '
        'margin:3px 0 4px 0; border-radius:3px; overflow:hidden; '
        'background:#fafafa;">'
        + "".join(segments) +
        '</div>'
    )


def _render_sentence(sent: dict) -> str:
    body = "".join(
        _render_word(t) if t["kind"] == "word"
        else escape(t["text"]) + escape(t.get("ws", ""))
        for t in sent["tokens"]
    )
    return _pos_bar(sent) + f'<div style="margin-bottom:6px;">{body}</div>'


_TOGGLE_JS = """
<script>
(function() {
  const root = document.currentScript.parentElement;
  function styleChip(c) {
    const on = c.classList.contains('is-on');
    c.style.opacity     = on ? '1' : '0.45';
    c.style.borderWidth = on ? '2px' : '1px';
    c.style.borderColor = on ? '#1f2933' : '#bbb';
    c.style.background  = on ? (c.dataset.bg || '#fff') : '#fff';
    c.style.color       = on ? '#fff' : '#222';
    c.style.boxShadow   = on
      ? 'inset 0 0 0 1px rgba(0,0,0,0.05)' : 'none';
  }
  function refresh() {
    const on = new Set(
      Array.from(root.querySelectorAll('.d5-chip.is-on'))
        .map(c => c.dataset.pos));
    root.querySelectorAll('.d5-tok').forEach(span => {
      let pos = '';
      span.classList.forEach(c => { if (c.startsWith('d5-pos-')) pos = c.slice(7); });
      if (on.has(pos)) {
        span.style.background = span.dataset.bg;
        span.style.color      = '#fff';
        span.style.fontWeight = '600';
      } else {
        span.style.background = 'transparent';
        span.style.color      = '';
        span.style.fontWeight = '';
      }
    });
    root.querySelectorAll('.d5-chip').forEach(styleChip);
  }
  root.querySelectorAll('.d5-chip').forEach(c => {
    c.addEventListener('click', () => {
      c.classList.toggle('is-on'); refresh();
    });
  });
  refresh();
})();
</script>
"""


def _toggle_chips(pos_counts: dict) -> str:
    """One chip per POS class present in the document.  All chips start
    *off*: nothing highlighted until the teacher activates a class."""
    chips = []
    for pos, (bg, label) in POS_STYLE.items():
        n = pos_counts.get(pos, 0)
        if n == 0:
            continue
        chips.append(
            f'<button class="d5-chip" data-pos="{pos}" data-bg="{bg}" '
            f'style="background:#fff; border:1px solid #999; '
            f'padding:3px 9px; margin:0 4px 4px 0; border-radius:14px; '
            f'cursor:pointer; font-size:12px;">'
            f'<span style="display:inline-block; width:10px; height:10px; '
            f'background:{bg}; border-radius:50%; margin-right:6px; '
            f'vertical-align:middle;"></span>'
            f'<b>{label}</b> · {n}</button>'
        )
    return (
        '<div style="margin:6px 0 10px 0;">'
        '<span style="font-size:12px; color:#666; margin-right:8px;">'
        'Click to highlight a POS class →</span>'
        + "".join(chips) +
        '</div>'
    )


def render(text: str, analysis: Optional[dict] = None) -> str:
    if analysis is None:
        analysis = analyze(text)

    body_html = "".join(_render_sentence(s) for s in analysis["sentences"])
    chips_html = _toggle_chips(analysis["metrics"]["pos_counts"])

    m = analysis["metrics"]
    pos_counts = m["pos_counts"]
    legend = render_legend([
        (f"background:{bg};", label, str(pos_counts.get(pos, 0)))
        for pos, (bg, label) in POS_STYLE.items()
        if pos_counts.get(pos, 0) > 0
    ])

    metrics_html = render_metrics({
        "Words": (m["total_words"], "Total alphabetic word tokens."),
        "Content words": (m["content_words"],
            "Nouns, verbs, adjectives, adverbs — carry the meaning."),
        "Function words": (m["function_words"],
            "Determiners, prepositions, conjunctions, pronouns — grammatical glue."),
        "Lexical density": (m["lexical_density"],
            "Content ÷ total.  Higher = more information packed per word."),
        "TTR (content)": (m["ttr_content"],
            "Type-token ratio over content words.  Higher = more vocabulary "
            "variety (less repetition)."),
    })

    note = (
        '<p style="color:#666; font-size:12px; margin:6px 0;">'
        'Each sentence has a proportional POS-distribution bar above it.  '
        'Click any POS chip to highlight only that class in the text.</p>'
    )

    return render_page(
        "Dimension 5 — Grammatical Density and Diversity",
        legend,
        metrics_html,
        chips_html + note + body_html + _TOGGLE_JS,
    )
