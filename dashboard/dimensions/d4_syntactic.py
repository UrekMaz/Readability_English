"""Dimension 4 — Syntactic Complexity.

Per-token clause-depth shading, plus a per-sentence dependency-parse
popup (spaCy displaCy SVG, rendered server-side in :func:`analyze` so
the DOM stays light).  Sentences whose word-length exceeds the document
mean + 1 SD are flagged with a small red ``⚠ long`` badge at their
start so the teacher can spot run-ons quickly.
"""
from __future__ import annotations
from html import escape
from statistics import mean, pstdev
from typing import Optional

from ..nlp import get_spacy
from ..utils.color import lerp
from ..render import render_legend, render_metrics, render_page


CLAUSE_DEPS = {
    "ccomp", "xcomp", "advcl", "acl", "relcl",
    "csubj", "csubjpass", "parataxis",
}

_DEPTH_LIGHT = "#eef5ff"
_DEPTH_DARK = "#3b5998"
_MAX_DEPTH_FOR_GRADIENT = 4

# Badge colour gradient: near-white → medium-dark gray (higher = more complex).
# Red is reserved exclusively for the ⚠ LONG badge.
_BADGE_LIGHT = "#f5f5f5"   # near-white for depth+clauses ≈ 1
_BADGE_DARK  = "#4a4a4a"   # medium-dark gray for depth+clauses ≥ 8
_MAX_BADGE_SCORE = 8.0


def _is_root(tok) -> bool:
    return tok.head.i == tok.i


def _clause_head(tok):
    cur = tok
    while True:
        if cur.dep_ == "ROOT" or cur.dep_ in CLAUSE_DEPS:
            return cur
        if _is_root(cur):
            return cur
        cur = cur.head


def _depth_from_root(head) -> int:
    depth = 0
    cur = head
    while not _is_root(cur):
        if cur.dep_ in CLAUSE_DEPS:
            depth += 1
        cur = cur.head
    return depth


def _render_parse_svg(sent) -> str:
    """Use spaCy displaCy to render the dependency tree as inline SVG.

    displaCy reserves a fixed slab of vertical headroom above the words
    so that the longest arc on the canvas has room to curve.  For most
    sentences the actual arc heights are far smaller and that headroom
    shows up as awkward empty space at the top.  After rendering, we
    measure the topmost arc with a regex sweep over the SVG and
    re-target the viewBox so the empty band gets cropped out.
    """
    try:
        from spacy import displacy
        svg = displacy.render(
            sent.as_doc(), style="dep", jupyter=False,
            options={"compact": True, "distance": 90, "word_spacing": 22,
                     "arrow_spacing": 16, "fine_grained": False,
                     "offset_x": 30,
                     "bg": "#fff", "color": "#222",
                     "font": "-apple-system, sans-serif"},
        )
        svg = _crop_displacy_svg_top(svg)
        return f'<div style="overflow-x:auto; max-width:100%;">{svg}</div>'
    except Exception as e:
        return (f'<p style="color:#c0392b; font-size:12px;">'
                f'Parse-tree rendering failed: {escape(str(e))}</p>')


def _crop_displacy_svg_top(svg: str) -> str:
    """Tighten the top whitespace in a displaCy dep-parse SVG.

    displaCy emits the SVG with a generous top slab so the highest arc
    has room to curve, but in practice that slab is mostly empty.  We
    sweep the SVG for the smallest Y coordinate actually drawn (text
    anchors *and* every path coordinate, including arc apex control
    points), then inject a ``viewBox`` that starts ~8 px above it and
    shrink the outer ``height`` to match.
    """
    import re
    width_m  = re.search(r'\bwidth="([\d.]+)"', svg)
    height_m = re.search(r'\bheight="([\d.]+)"', svg)
    if not (width_m and height_m):
        return svg
    width  = float(width_m.group(1))
    height = float(height_m.group(1))

    ys: list[float] = []
    # text anchors and circle/line endpoints
    for m in re.finditer(r'\b(?:y|cy|y1|y2)="([\d.\-]+)"', svg):
        try: ys.append(float(m.group(1)))
        except ValueError: pass
    # every Y inside a path d="..." (covers M, L, C, Q apex control points)
    for d in re.finditer(r'\bd="([^"]+)"', svg):
        for pair in re.finditer(r'[\d.\-]+\s*,\s*([\d.\-]+)', d.group(1)):
            try: ys.append(float(pair.group(1)))
            except ValueError: pass
    if not ys:
        return svg

    top_padding = 8
    min_y = max(min(ys) - top_padding, 0)
    if min_y < 25:                        # already tight enough
        return svg

    new_height = max(60.0, height - min_y)
    viewbox = f'viewBox="0 {min_y:g} {width:g} {new_height:g}"'

    # Inject viewBox right after the opening <svg ...> tag (displaCy
    # doesn't emit one by default).
    if 'viewBox=' in svg:
        svg = re.sub(r'\bviewBox="[^"]*"', viewbox, svg, count=1)
    else:
        svg = re.sub(r'(<svg\b)', r'\1 ' + viewbox, svg, count=1)

    # Shrink the outer height attribute + inline-style height so the
    # page reflows around the cropped figure.
    svg = re.sub(r'\bheight="([\d.]+)"',
                 f'height="{new_height:g}"', svg, count=1)
    svg = re.sub(r'height:\s*[\d.]+px',
                 f'height: {new_height:g}px', svg, count=1)
    return svg


def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)

    sentences: list[dict] = []
    sent_word_counts: list[int] = []

    for sent in doc.sents:
        clause_heads: dict[int, int] = {}
        per_token: list[dict] = []
        word_count = 0
        for tok in sent:
            head = _clause_head(tok)
            if head.i not in clause_heads:
                clause_heads[head.i] = _depth_from_root(head)
            d = clause_heads[head.i]
            if not tok.is_punct and not tok.is_space:
                word_count += 1
            per_token.append({
                "text": tok.text, "ws": tok.whitespace_,
                "is_space": tok.is_space, "is_punct": tok.is_punct,
                "depth": d, "dep": tok.dep_, "pos": tok.pos_,
                "head_text": tok.head.text,
            })
        sentences.append({
            "tokens": per_token,
            "max_depth": max(clause_heads.values()) if clause_heads else 0,
            "n_clauses": len(clause_heads),
            "n_words": word_count,
            "parse_svg": _render_parse_svg(sent),
            "raw_text": sent.text.strip(),
        })
        sent_word_counts.append(word_count)

    # Sentence-length distribution: mean + 2 × (population) SD over word counts.
    sent_mean = mean(sent_word_counts) if sent_word_counts else 0.0
    sent_sd = pstdev(sent_word_counts) if len(sent_word_counts) > 1 else 0.0
    long_threshold = sent_mean + 2 * sent_sd    # mean + 2 SD (top ~2.5% tail)

    # Per-sentence "is long" flag (only when we have a meaningful SD).
    for s, wc in zip(sentences, sent_word_counts):
        s["is_long"] = bool(sent_sd > 0 and wc > long_threshold)

    metrics = {
        "sentences": len(sentences),
        "max_depth": max((s["max_depth"] for s in sentences), default=0),
        "mean_sent_length": round(sent_mean, 2),
        "sd_sent_length":   round(sent_sd, 2),
        "long_sent_threshold": round(long_threshold, 2),
        "mean_clauses_per_sentence": round(
            mean([s["n_clauses"] for s in sentences]) if sentences else 0.0, 2),
        "max_clauses_in_sentence": max((s["n_clauses"] for s in sentences), default=0),
        "long_sentences": sum(1 for s in sentences if s.get("is_long")),
    }
    return {"sentences": sentences, "metrics": metrics}


# ─── rendering ──────────────────────────────────────────────────────────────


def _depth_color(depth: int) -> str:
    t = min(1.0, depth / _MAX_DEPTH_FOR_GRADIENT)
    return lerp(_DEPTH_LIGHT, _DEPTH_DARK, t)


def _depth_text_color(depth: int) -> str:
    return "#fff" if depth >= 3 else "#222"


def _badge_colors(max_depth: int, n_clauses: int) -> tuple[str, str]:
    """Background and text color for the depth/clause badge.

    Combined score = max_depth + n_clauses.  Ranges from ~1 (single-clause
    root-only sentence) upward; mapped to a light-pink → vivid-red gradient
    so the eye immediately spots the most syntactically loaded sentences.
    """
    score = max_depth + n_clauses
    t = min(1.0, max(0.0, (score - 1) / (_MAX_BADGE_SCORE - 1)))
    bg = lerp(_BADGE_LIGHT, _BADGE_DARK, t)
    # Switch to white text when background is dark enough.
    fg = "#fff" if t > 0.50 else "#4a4a4a"
    return bg, fg


def _render_token(tok: dict) -> str:
    if tok["is_space"]:
        return escape(tok["text"])
    if tok["is_punct"]:
        return escape(tok["text"]) + escape(tok.get("ws", ""))
    bg = _depth_color(tok["depth"])
    fg = _depth_text_color(tok["depth"])
    title = (f"depth={tok['depth']}; dep={tok['dep']}; "
             f"head={tok['head_text']}")
    return (
        f'<span title="{escape(title)}" '
        f'style="background:{bg}; color:{fg}; padding:1px 3px; '
        f'margin:0 1px; border-radius:3px;">'
        f'{escape(tok["text"])}</span>{escape(tok.get("ws", ""))}'
    )


def _render_sentence(idx: int, sent: dict) -> str:
    body = "".join(_render_token(t) for t in sent["tokens"])

    long_flag = (
        f'<span title="long sentence ({sent["n_words"]} words; above mean + 2 SD)" '
        f'style="display:inline-block; margin-right:6px; padding:0 5px; '
        f'border-radius:3px; background:#c0392b; color:#fff; '
        f'font-size:10px; font-weight:700; letter-spacing:.5px;">'
        f'⚠ LONG ({sent["n_words"]}w)</span>'
        if sent.get("is_long") else ""
    )

    # Badge: gradient from light pink → vivid red as depth+clauses grows.
    badge_bg, badge_fg = _badge_colors(sent["max_depth"], sent["n_clauses"])
    n_cl = sent["n_clauses"]
    badge = (
        f'<span title="depth {sent["max_depth"]}, {n_cl} clause(s) — '
        f'complexity score {sent["max_depth"] + n_cl}" '
        f'style="display:inline-block; margin-left:4px; padding:1px 7px; '
        f'border-radius:10px; background:{badge_bg}; color:{badge_fg}; '
        f'font-size:11px; font-weight:600; border:1px solid rgba(0,0,0,0.08);">'
        f'depth {sent["max_depth"]} · {n_cl} clause'
        f'{"s" if n_cl != 1 else ""}</span>'
    )

    parse_pop = (
        f'<div class="d4-parse" id="d4-parse-{idx}" '
        f'style="display:none; margin:6px 0 12px 0; padding:6px 10px; '
        f'background:#fff; border:1px solid #ccc; border-radius:6px;">'
        f'<div style="font-size:11px; color:#888; margin-bottom:4px;">'
        f'Dependency parse — click sentence to pin/unpin.</div>'
        f'{sent["parse_svg"]}'
        f'</div>'
    )

    raw = escape(sent.get("raw_text", ""))
    return (
        f'<div class="d4-sentence" data-sent-idx="{idx}" '
        f'data-hlt-text="{raw}" '
        f'style="display:block; line-height:2.4; margin-bottom:2px; '
        f'cursor:pointer;">{long_flag}{body}{badge}</div>{parse_pop}'
    )


_PARSE_JS = """
<script>
(function() {
  const root = document.currentScript.parentElement;
  root.querySelectorAll('.d4-sentence').forEach(s => {
    const idx = s.dataset.sentIdx;
    const pop = root.querySelector('#d4-parse-' + idx);
    if (!pop) return;
    let pinned = false;
    s.addEventListener('mouseenter', () => { if (!pinned) pop.style.display = 'block'; });
    s.addEventListener('mouseleave', () => { if (!pinned) pop.style.display = 'none'; });
    s.addEventListener('click', () => {
      // Highlight matching sentence in the textarea (item 15).
      if (s.dataset.hltText && window.highlightInTextarea) {
        window.highlightInTextarea(s.dataset.hltText);
      }
      pinned = !pinned;
      pop.style.display = pinned ? 'block' : 'none';
      s.style.background = pinned ? 'rgba(59,89,152,0.06)' : '';
    });
  });
})();
</script>
"""


def render(text: str, analysis: Optional[dict] = None) -> str:
    if analysis is None:
        analysis = analyze(text)

    body_html = "".join(_render_sentence(i, s)
                        for i, s in enumerate(analysis["sentences"]))

    legend = render_legend([
        (f"background:{_depth_color(0)};", "Main clause", "depth 0"),
        (f"background:{_depth_color(1)};", "1 level subord", "depth 1"),
        (f"background:{_depth_color(2)};", "2 levels", "depth 2"),
        (f"background:{_depth_color(3)}; color:#fff;", "3+ levels", "deeply nested"),
    ])

    m = analysis["metrics"]
    metrics_html = render_metrics({
        "Sentences": (m["sentences"], "Total sentence count."),
        "Mean sentence length (words)": (m["mean_sent_length"],
            "Average words per sentence."),
        "SD of sentence length": (m["sd_sent_length"],
            "Standard deviation — how varied sentence lengths are."),
        "Long-sentence threshold (mean + 2 SD)": (m["long_sent_threshold"],
            "Sentences above this word count are flagged in red."),
        "Long sentences flagged": (m["long_sentences"],
            "Count of sentences exceeding the mean + 2 SD threshold."),
        "Max clause depth": (m["max_depth"],
            "Deepest level of clause nesting found in any sentence."),
        "Mean clauses/sent": (m["mean_clauses_per_sentence"],
            "Average number of clauses per sentence (root + subordinates)."),
        "Max clauses/sent": (m["max_clauses_in_sentence"],
            "Most clauses found in a single sentence."),
    })

    note = (
        '<p style="color:#666; font-size:12px; margin:6px 0;">'
        '<b>Hover</b> over a sentence to see its dependency parse, or '
        '<b>click</b> to pin it open.  Sentences whose word count is above '
        f'<b>{m["long_sent_threshold"]:.1f}</b> (mean + 2 SD) are flagged in '
        '<span style="color:#c0392b; font-weight:700;">red</span>.'
        '</p>'
    )

    return render_page(
        "Dimension 4 — Syntactic Complexity",
        legend,
        metrics_html,
        note + body_html + _PARSE_JS,
    )
