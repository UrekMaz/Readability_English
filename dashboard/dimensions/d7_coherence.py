"""Dimension 7 — Coherence.

We embed every sentence with a sentence-transformer (all-MiniLM-L6-v2,
~80MB, fully local after first download) and compute cosine similarity
between adjacent sentences.

Visualization:
  * Each sentence gets a background that encodes its **transition from
    the previous sentence**:
      - high similarity (continuation)  → green tint
      - low similarity (topic break)    → red tint
  * Between consecutive sentences we render a small "transition meter"
    showing the cosine similarity number, so the teacher can see exactly
    where the flow breaks.

The first sentence has no predecessor and is shown neutral.
"""
from __future__ import annotations
from html import escape
from statistics import mean
from typing import Optional

from ..nlp import get_spacy, get_sentence_transformer
from ..utils.color import lerp
from ..utils.synonyms import syn_data_attrs
from ..render import render_legend, render_metrics, render_page


# Linear gradient endpoints — punchier than before so adjacent sentences
# with different similarity levels are visually distinguishable.
# 0.0 (saturated red, hard break) → 1.0 (saturated green, strong continuation)
_BREAK_BG = "#f5b3b3"   # red
_FLOW_BG  = "#9fd8a4"   # green
_NEUTRAL_BG = "#f4f4f4"

_LOW_THRESHOLD = 0.35   # below → flagged as a topic break
_HIGH_THRESHOLD = 0.65  # above → strong continuation


def _sparkline_svg(values: list[float], width: int = 520,
                   height: int = 64, low: float = 0.0,
                   high: float = 1.0,
                   low_threshold: Optional[float] = None) -> str:
    """Compact inline-SVG sparkline of *values* (∈ [low, high]).

    A dashed baseline marks the low-threshold cut-off, and points that
    fall below it are highlighted in red.  Static (non-interactive) —
    used as a fallback when no sentence anchors are available.
    """
    if not values:
        return ""
    n = len(values)
    pad_x, pad_y = 18, 8
    inner_w = width - 2 * pad_x
    inner_h = height - 2 * pad_y
    rng = max(high - low, 1e-9)

    def x_at(i):  # 0..n-1 → x
        return pad_x + (inner_w * (i / max(n - 1, 1)))

    def y_at(v):  # value → y (top = high)
        t = (v - low) / rng
        t = max(0.0, min(1.0, t))
        return pad_y + (1 - t) * inner_h

    pts = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(values))
    poly = (f'<polyline fill="none" stroke="#3b5998" stroke-width="1.6" '
            f'stroke-linejoin="round" points="{pts}" />')

    # Threshold line (dashed) + below-threshold dots in red.
    thresh_html = ""
    dots: list[str] = []
    if low_threshold is not None:
        ty = y_at(low_threshold)
        thresh_html = (f'<line x1="{pad_x}" x2="{pad_x + inner_w}" '
                       f'y1="{ty:.1f}" y2="{ty:.1f}" stroke="#c0392b" '
                       f'stroke-width="0.8" stroke-dasharray="4 3" />')
        for i, v in enumerate(values):
            if v < low_threshold:
                dots.append(f'<circle cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" '
                            f'r="2.5" fill="#c0392b" />')

    # Min/max ticks at right edge.
    label = (f'<text x="{pad_x - 4}" y="{pad_y + 4}" font-size="9" '
             f'fill="#888" text-anchor="end">{high:.1f}</text>'
             f'<text x="{pad_x - 4}" y="{pad_y + inner_h}" font-size="9" '
             f'fill="#888" text-anchor="end">{low:.1f}</text>')

    return (
        f'<svg viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" '
        f'style="display:block; width:100%; height:{height}px; '
        f'background:#fff; border:1px solid #e0e0e0; border-radius:4px;">'
        f'{thresh_html}{poly}{"".join(dots)}{label}'
        f'</svg>'
    )


def _interactive_sparkline(
    values: list[float],
    sentence_indices: list[int],
    anchor_prefix: str,
    container_id: str,
    width: int = 720,
    height: int = 110,
    low: float = 0.0,
    high: float = 1.0,
    low_threshold: Optional[float] = None,
    draggable_threshold: bool = False,
    value_label_fmt: str = "{:.2f}",
    count_label: str = "below threshold",
) -> str:
    """Interactive sparkline.

    * Every point is rendered as a clickable ``<circle>``: clicking it
      scrolls the element ``#{anchor_prefix}{sentence_indices[i]}`` into
      view.
    * If ``draggable_threshold`` is True, a horizontal threshold line is
      drawn and can be dragged with the mouse; the red-dot set and the
      running below-threshold count update live.
    """
    if not values:
        return ""
    n = len(values)
    pad_x, pad_y = 30, 14
    inner_w = width - 2 * pad_x
    inner_h = height - 2 * pad_y
    rng = max(high - low, 1e-9)

    def x_at(i):
        return pad_x + (inner_w * (i / max(n - 1, 1)))

    def y_at(v):
        t = (v - low) / rng
        t = max(0.0, min(1.0, t))
        return pad_y + (1 - t) * inner_h

    pts = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(values))
    poly = (f'<polyline fill="none" stroke="#3b5998" stroke-width="1.6" '
            f'stroke-linejoin="round" points="{pts}" />')

    # All dots clickable; default color = polyline blue.  JS may recolor
    # to red when below the (possibly-moving) threshold.
    circles: list[str] = []
    for i, v in enumerate(values):
        below = (low_threshold is not None) and (v < low_threshold)
        fill = "#c0392b" if below else "#3b5998"
        sent_idx = sentence_indices[i]
        circles.append(
            f'<circle class="isl-pt" cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" '
            f'r="4" fill="{fill}" stroke="#fff" stroke-width="1.2" '
            f'data-value="{v:.4f}" data-sent="{sent_idx}" '
            f'style="cursor:pointer;"><title>'
            f'sentence {sent_idx + 1} · {value_label_fmt.format(v)}'
            f'</title></circle>'
        )

    # Threshold line — either fixed (dashed) or draggable (solid + handle).
    thresh_html = ""
    if low_threshold is not None:
        ty = y_at(low_threshold)
        if draggable_threshold:
            # The interactive group: line + handle pill + label.  Cursor
            # is ns-resize on hover.  An invisible wider "hit-line" makes
            # it easy to grab on touch devices.
            thresh_html = (
                f'<g class="isl-thresh-group" style="cursor:ns-resize;">'
                f'<line class="isl-thresh-hit" x1="{pad_x}" '
                f'x2="{pad_x + inner_w}" y1="{ty:.1f}" y2="{ty:.1f}" '
                f'stroke="transparent" stroke-width="14" />'
                f'<line class="isl-thresh-line" x1="{pad_x}" '
                f'x2="{pad_x + inner_w}" y1="{ty:.1f}" y2="{ty:.1f}" '
                f'stroke="#c0392b" stroke-width="1.6" '
                f'stroke-dasharray="5 3" />'
                f'<rect class="isl-thresh-handle" '
                f'x="{pad_x + inner_w - 38:.1f}" y="{ty - 8:.1f}" '
                f'width="46" height="16" rx="4" ry="4" '
                f'fill="#c0392b" />'
                f'<text class="isl-thresh-label" '
                f'x="{pad_x + inner_w - 15:.1f}" y="{ty + 3:.1f}" '
                f'fill="#fff" font-size="10" text-anchor="middle" '
                f'font-family="-apple-system,sans-serif" '
                f'style="pointer-events:none;">'
                f'{low_threshold:.2f}</text>'
                f'</g>'
            )
        else:
            thresh_html = (
                f'<line class="isl-thresh-line" x1="{pad_x}" '
                f'x2="{pad_x + inner_w}" y1="{ty:.1f}" y2="{ty:.1f}" '
                f'stroke="#c0392b" stroke-width="0.8" '
                f'stroke-dasharray="4 3" />'
            )

    # Min/max ticks.
    ticks = (f'<text x="{pad_x - 6}" y="{pad_y + 4}" font-size="10" '
             f'fill="#888" text-anchor="end">{high:.1f}</text>'
             f'<text x="{pad_x - 6}" y="{pad_y + inner_h + 3}" '
             f'font-size="10" fill="#888" text-anchor="end">'
             f'{low:.1f}</text>')

    below_count = (sum(1 for v in values if v < low_threshold)
                   if low_threshold is not None else 0)

    live_count_html = ""
    if low_threshold is not None:
        live_count_html = (
            f'<div class="isl-count" style="font-size:11px; color:#555; '
            f'margin-top:4px;">'
            f'<span class="isl-count-num" style="color:#c0392b; '
            f'font-weight:600;">{below_count}</span> '
            f'<span>{escape(count_label)}</span> · '
            f'<span style="color:#888;">threshold = </span>'
            f'<span class="isl-count-thresh" style="font-variant-numeric:tabular-nums;">'
            f'{low_threshold:.2f}</span></div>'
        )

    svg = (
        f'<svg id="{container_id}-svg" class="isl-svg" '
        f'viewBox="0 0 {width} {height}" preserveAspectRatio="none" '
        f'style="display:block; width:100%; height:{height}px; '
        f'background:#fff; border:1px solid #e0e0e0; border-radius:4px;" '
        f'data-pad-x="{pad_x}" data-pad-y="{pad_y}" '
        f'data-inner-w="{inner_w}" data-inner-h="{inner_h}" '
        f'data-low="{low}" data-high="{high}" '
        f'data-anchor-prefix="{escape(anchor_prefix)}">'
        f'{poly}{thresh_html}{"".join(circles)}{ticks}'
        f'</svg>'
    )

    script = f"""
<script>
(function() {{
  const root = document.getElementById({container_id!r});
  if (!root) return;
  const svg = root.querySelector('.isl-svg');
  if (!svg) return;
  const padY     = parseFloat(svg.dataset.padY);
  const innerH   = parseFloat(svg.dataset.innerH);
  const low      = parseFloat(svg.dataset.low);
  const high     = parseFloat(svg.dataset.high);
  const prefix   = svg.dataset.anchorPrefix;
  const rng      = Math.max(high - low, 1e-9);

  function yToValue(y) {{
    const t = 1 - Math.max(0, Math.min(1, (y - padY) / innerH));
    return low + t * rng;
  }}
  function valueToY(v) {{
    const t = Math.max(0, Math.min(1, (v - low) / rng));
    return padY + (1 - t) * innerH;
  }}
  // Map a clientY to SVG-internal Y given the SVG's actual rendered height.
  function clientYtoSvgY(clientY) {{
    const rect = svg.getBoundingClientRect();
    const scale = rect.height > 0 ? ({height} / rect.height) : 1;
    return (clientY - rect.top) * scale;
  }}

  // Click-to-scroll on every point.
  svg.querySelectorAll('.isl-pt').forEach(pt => {{
    pt.addEventListener('click', (e) => {{
      e.stopPropagation();
      const idx = pt.dataset.sent;
      // Look for the anchor inside the same dimension subtree.
      const host = root.closest('div') || document;
      const target = (host.ownerDocument || document)
        .getElementById(prefix + idx);
      if (target) {{
        target.scrollIntoView({{behavior:'smooth', block:'center'}});
        target.classList.add('isl-flash');
        setTimeout(() => target.classList.remove('isl-flash'), 1200);
      }}
    }});
  }});

  // Threshold dragging — only present when draggable_threshold=True.
  const group  = svg.querySelector('.isl-thresh-group');
  const numEl  = root.querySelector('.isl-count-num');
  const thrEl  = root.querySelector('.isl-count-thresh');
  if (group) {{
    const hit    = group.querySelector('.isl-thresh-hit');
    const line   = group.querySelector('.isl-thresh-line');
    const handle = group.querySelector('.isl-thresh-handle');
    const lbl    = group.querySelector('.isl-thresh-label');
    let dragging = false;
    function setThreshold(v) {{
      v = Math.max(low, Math.min(high, v));
      const y = valueToY(v);
      hit.setAttribute('y1', y); hit.setAttribute('y2', y);
      line.setAttribute('y1', y); line.setAttribute('y2', y);
      handle.setAttribute('y', y - 8);
      lbl.setAttribute('y', y + 3);
      lbl.textContent = v.toFixed(2);
      // Re-colour points.
      let below = 0;
      svg.querySelectorAll('.isl-pt').forEach(pt => {{
        const pv = parseFloat(pt.dataset.value);
        const isBelow = pv < v;
        pt.setAttribute('fill', isBelow ? '#c0392b' : '#3b5998');
        if (isBelow) below++;
      }});
      if (numEl) numEl.textContent = below;
      if (thrEl) thrEl.textContent = v.toFixed(2);
    }}
    function onMove(ev) {{
      if (!dragging) return;
      ev.preventDefault();
      const clientY = ev.touches ? ev.touches[0].clientY : ev.clientY;
      const svgY = clientYtoSvgY(clientY);
      setThreshold(yToValue(svgY));
    }}
    function onUp()   {{ dragging = false; document.body.style.userSelect = ''; }}
    function onDown(ev) {{
      ev.preventDefault();
      dragging = true;
      document.body.style.userSelect = 'none';
      onMove(ev);
    }}
    [hit, line, handle, lbl].forEach(el => {{
      el.addEventListener('mousedown', onDown);
      el.addEventListener('touchstart', onDown, {{passive:false}});
    }});
    document.addEventListener('mousemove', onMove);
    document.addEventListener('touchmove', onMove, {{passive:false}});
    document.addEventListener('mouseup', onUp);
    document.addEventListener('touchend', onUp);
  }}
}})();
</script>
""".strip()

    # A wrapping <div> with the container_id; the script targets it via id.
    return (
        f'<div id="{container_id}" class="isl-host" style="position:relative;">'
        f'{svg}{live_count_html}{script}'
        f'</div>'
    )


# Shared styling: a brief background flash when a sentence anchor is
# scrolled into view by a sparkline click.
_ISL_FLASH_CSS = """
<style>
.isl-flash { animation: islflash 1.2s ease-out; }
@keyframes islflash {
  0%   { box-shadow: 0 0 0 3px rgba(192,57,43,0.55); }
  100% { box-shadow: 0 0 0 0   rgba(192,57,43,0);    }
}
</style>
""".strip()


def _cosine(a, b) -> float:
    import numpy as np
    a = np.asarray(a)
    b = np.asarray(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    return float(np.dot(a, b) / denom)


def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)
    sent_objs = [s for s in doc.sents if s.text.strip()]
    sentences = [s.text.strip() for s in sent_objs]
    if not sentences:
        return {"sentences": [], "metrics": {
            "n_sentences": 0, "mean_adjacent_sim": 0.0,
            "min_adjacent_sim": 0.0, "topic_breaks": 0,
        }}

    model = get_sentence_transformer()
    embeddings = model.encode(sentences, show_progress_bar=False,
                              normalize_embeddings=True)

    sims: list[Optional[float]] = [None]
    for i in range(1, len(sentences)):
        sims.append(_cosine(embeddings[i - 1], embeddings[i]))

    # Keep per-token info per sentence so the condensed render can emit
    # per-content-word spans for the synonym popup (no extra spaCy pass).
    sentence_blocks = []
    for i, sent in enumerate(sent_objs):
        sent_str = sent.text.strip()
        toks = []
        for t in sent:
            if t.is_space:
                toks.append({"kind": "space", "text": t.text_with_ws})
            elif t.is_alpha:
                toks.append({"kind": "word",
                             "text":  t.text,
                             "lemma": t.lemma_,
                             "pos":   t.pos_,
                             "ws":    t.whitespace_,
                             "sentence": sent_str})
            else:
                toks.append({"kind": "punct",
                             "text": t.text,
                             "ws":   t.whitespace_})
        sentence_blocks.append({
            "text":        sent_str,
            "sim_to_prev": sims[i],
            "tokens":      toks,
        })

    real_sims = [s for s in sims if s is not None]
    metrics = {
        "n_sentences": len(sentences),
        "mean_adjacent_sim": round(mean(real_sims), 3) if real_sims else 0.0,
        "min_adjacent_sim": round(min(real_sims), 3) if real_sims else 0.0,
        "topic_breaks": sum(1 for s in real_sims if s < _LOW_THRESHOLD),
        "low_threshold": _LOW_THRESHOLD,
        "high_threshold": _HIGH_THRESHOLD,
    }
    return {"sentences": sentence_blocks, "metrics": metrics}


# ─── rendering ──────────────────────────────────────────────────────────────


def _bg_for_sim(sim: Optional[float]) -> str:
    if sim is None:
        return _NEUTRAL_BG
    s = max(0.0, min(1.0, sim))
    return lerp(_BREAK_BG, _FLOW_BG, s)


def _meter(sim: float) -> str:
    label = "break" if sim < _LOW_THRESHOLD else ("flow" if sim > _HIGH_THRESHOLD else "mid")
    bg = _bg_for_sim(sim)
    return (f'<div style="display:flex; align-items:center; '
            f'gap:6px; margin:6px 0; font-size:11px; color:#555;">'
            f'<div style="width:80px; height:6px; background:#eee; border-radius:3px; '
            f'overflow:hidden;"><div style="width:{int(max(0,min(1,sim))*100)}%; '
            f'height:100%; background:{bg};"></div></div>'
            f'<span>cos sim = {sim:.2f} ({label})</span></div>')


def _render_sentence_inline(sent: dict, with_synonyms: bool) -> str:
    """Render the sentence text — either as plain escaped text (default)
    or as per-token spans with content-word synonym popups (condensed).
    Falls back to plain text if the per-token info is missing (e.g. when
    re-rendering an older analysis result)."""
    tokens = sent.get("tokens")
    if not (with_synonyms and tokens):
        return escape(sent["text"])
    out: list[str] = []
    for t in tokens:
        kind = t.get("kind")
        if kind == "word":
            attrs = syn_data_attrs(t["text"], lemma=t.get("lemma", ""),
                                   pos_tag=t.get("pos", ""),
                                   sentence=t.get("sentence", ""))
            if attrs:
                out.append(f'<span{attrs}>{escape(t["text"])}</span>'
                           f'{escape(t.get("ws", ""))}')
            else:
                # Non-content word: still add data-hlt-text for click-to-highlight.
                out.append(f'<span data-hlt-text="{escape(t["text"])}">'
                           f'{escape(t["text"])}</span>'
                           f'{escape(t.get("ws", ""))}')
        elif kind == "punct":
            out.append(escape(t["text"]) + escape(t.get("ws", "")))
        else:
            out.append(escape(t.get("text", "")))
    return "".join(out)


def render(text: str, analysis: Optional[dict] = None,
           condensed: bool = False) -> str:
    if analysis is None:
        analysis = analyze(text)

    # Each render() pair (curated + reference) needs its own DOM IDs so
    # the threshold-drag + click-to-scroll wiring in _interactive_sparkline
    # finds the right container in dual-pane mode.  spam-resistant 8-hex
    # suffix is plenty.
    import uuid
    nonce = uuid.uuid4().hex[:8]
    anchor_prefix = f"d7-s-{nonce}-"
    container_id  = f"d7-coh-spark-{nonce}"

    # Coherence sparkline: per-pair cosine across the whole story.  Dots
    # are clickable (scroll to the corresponding sentence) and the
    # topic-break threshold is a horizontal line the teacher can drag
    # vertically — the red dots and the break count update live.
    sim_values: list[float] = []
    sim_sentence_indices: list[int] = []
    for i, s in enumerate(analysis["sentences"]):
        if s["sim_to_prev"] is not None:
            sim_values.append(float(s["sim_to_prev"]))
            # sim_to_prev is the transition *into* sentence i — clicking
            # the dot should jump to that sentence.
            sim_sentence_indices.append(i)
    sparkline_html = ""
    if len(sim_values) >= 2:
        spark = _interactive_sparkline(
            sim_values, sim_sentence_indices,
            anchor_prefix=anchor_prefix,
            container_id=container_id,
            low=0.0, high=1.0,
            low_threshold=_LOW_THRESHOLD,
            draggable_threshold=True,
            count_label="topic breaks",
        )
        sparkline_html = (
            '<div style="margin:6px 0 14px 0;">'
            '<div style="font-size:11px; color:#6e7681; letter-spacing:.5px; '
            'text-transform:uppercase; margin-bottom:4px;">'
            'Coherence trace · adjacent-sentence cosine similarity'
            '</div>'
            f'{spark}'
            '<div style="font-size:11px; color:#888; margin-top:3px;">'
            'Drag the red threshold line up/down to redefine "topic break".  '
            'Click any dot to jump to that sentence.'
            '</div></div>'
        )

    parts = []
    for i, sent in enumerate(analysis["sentences"]):
        if i > 0 and sent["sim_to_prev"] is not None:
            parts.append(_meter(sent["sim_to_prev"]))
        bg = _bg_for_sim(sent["sim_to_prev"])
        sent_html = _render_sentence_inline(sent, with_synonyms=condensed)
        from html import escape as _esc
        parts.append(
            f'<div id="{anchor_prefix}{i}" '
            f'data-hlt-text="{_esc(sent["text"])}" '
            f'style="background:{bg}; padding:8px 10px; '
            f'margin:4px 0; border-radius:6px; cursor:pointer;">{sent_html}</div>'
        )
    body_html = _ISL_FLASH_CSS + sparkline_html + "".join(parts)

    # Continuous gradient legend (no discrete buckets — the shading is
    # linear from break → continuation).
    legend = render_legend([
        (f"background:linear-gradient(to right, {_BREAK_BG}, "
         f"{lerp(_BREAK_BG, _FLOW_BG, 0.5)}, {_FLOW_BG}); width:60px;",
         "Coherence shading",
         f"linear · {_LOW_THRESHOLD} = break → {_HIGH_THRESHOLD} = continuation"),
    ])
    m = analysis["metrics"]
    metrics_html = render_metrics({
        "Sentences": (m["n_sentences"], "Total sentences."),
        "Mean adj. sim": (m["mean_adjacent_sim"],
            "Average cosine similarity between consecutive sentences "
            "(MiniLM embeddings).  Higher = stronger flow."),
        "Min adj. sim": (m["min_adjacent_sim"],
            "Lowest similarity in the whole story — sharpest topic break."),
        "Topic breaks": (m["topic_breaks"],
            f"Sentence pairs whose similarity falls below {_LOW_THRESHOLD} — "
            "candidates for smoother transitions."),
    })

    return render_page(
        "Dimension 7 — Coherence",
        legend,
        metrics_html,
        body_html,
    )
