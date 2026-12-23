"""Dimension 8 — Discourse Structure and Organization.

Two complementary views of how the text is organized:

1. **Entity grid** — for each entity (using spaCy NER + lemmatized noun
   chunks), we record its grammatical role in each sentence:

       S = subject     (nsubj / nsubjpass / csubj)
       O = object      (dobj / iobj / pobj / attr)
       X = other       (any other syntactic role)
       – = absent

   Rendered as a compact matrix so transitions like S→O→– (entity falls
   out of focus) become visible. This is the Barzilay & Lapata (2008)
   formulation, implemented from scratch on top of spaCy.

2. **Local semantic focus** — sentence-transformer embeddings clustered
   into k topics via KMeans (k = min(3, ⌈n/2⌉)). Each sentence is shaded
   by its topic id. The topic-distribution entropy gives a single
   "focus" score: low entropy = the text stays on one topic, high
   entropy = topic-hopping.
"""
from __future__ import annotations
from html import escape
from collections import Counter
from math import log2
from typing import Optional

from ..nlp import get_spacy_ner as get_spacy   # TRF: better NER for D8 grid
from ..nlp import get_sentence_transformer
from ..render import render_legend, render_metrics, render_page
from ..utils.ner import (collect_entities, merge_name_chains,
                         normalize_entity_text)


SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
OBJECT_DEPS = {"dobj", "iobj", "pobj", "attr", "obj"}

_TOPIC_COLORS = [
    "#cfe2f4", "#ffe1c2", "#d6f0d2", "#f4cdd7",
    "#e0d5f0", "#fff1a8",
]


# ─── entity grid ────────────────────────────────────────────────────────────


def _entity_canon(span) -> str:
    """Canonicalise an entity / noun chunk to its lemmatized head."""
    head = span.root
    return head.lemma_.lower() or span.text.lower()


def _role_of(tok) -> str:
    if tok.dep_ in SUBJECT_DEPS:
        return "S"
    if tok.dep_ in OBJECT_DEPS:
        return "O"
    return "X"


def _build_entity_grid(doc) -> tuple[list[str], list[list[str]]]:
    """Return (entities, grid). Grid is [row][col] = S/O/X/–.

    Entities come from two channels which are *unified* through the
    shared NER canonicalizer (see :mod:`..utils.ner`):

      * spaCy NER mentions — proper-noun anchors (preferred).
      * noun chunks whose head is a NOUN — common-noun referents
        (e.g.\ ``the woodcutter``, ``the well``).

    NER mentions take precedence: when a noun chunk's character span
    overlaps an NER mention in the same sentence, the chunk is folded
    into the NER row.  This prevents the grid from showing both
    ``Tom Sawyer`` and ``Sawyer`` as separate rows.
    """
    sentences = list(doc.sents)
    n_sents = len(sentences)

    # Pass 1 — collect NER spans and resolve nickname/full-name chains.
    ner_raw = list(collect_entities(doc, narrative_only=True))
    name_chain = merge_name_chains(c for _, _, c, _, _ in ner_raw)
    # Build a flat list of (sent_idx, canon, role_token, char_span).
    entity_first_seen: dict[str, int] = {}
    per_sentence_roles: dict[str, list[str]] = {}

    # Index NER spans per sentence for fast overlap lookup.
    sent_ranges = [(s.start_char, s.end_char) for s in sentences]
    def _sent_index_of(char_start: int) -> int:
        for i, (a, b) in enumerate(sent_ranges):
            if a <= char_start < b:
                return i
        return -1

    # NER mentions contribute first — they own their character spans.
    ner_char_spans: list[tuple[int, int, str]] = []  # (start, end, canon)
    for start_c, end_c, raw_canon, _label, ent in ner_raw:
        canon = name_chain.get(raw_canon, raw_canon)
        s_idx = _sent_index_of(start_c)
        if s_idx < 0:
            continue
        ner_char_spans.append((start_c, end_c, canon))
        entity_first_seen.setdefault(canon, s_idx)
        row = per_sentence_roles.setdefault(canon, ["–"] * n_sents)
        # Use the syntactic role of the head token of the entity span.
        role_tok = ent.root if hasattr(ent, "root") and ent.root is not None \
            else (ent[0] if len(ent) else None)
        if role_tok is not None:
            row[s_idx] = _merge_role(row[s_idx], _role_of(role_tok))

    # Pass 2 — noun chunks for common-noun referents that don't overlap
    # any NER mention.
    def _overlaps_ner(char_start: int, char_end: int) -> bool:
        for a, b, _ in ner_char_spans:
            if not (char_end <= a or char_start >= b):
                return True
        return False

    for s_idx, sent in enumerate(sentences):
        for chunk in sent.noun_chunks:
            if chunk.root.pos_ == "PRON":
                continue
            if _overlaps_ner(chunk.start_char, chunk.end_char):
                continue
            canon = normalize_entity_text(_entity_canon(chunk))
            if not canon or len(canon) < 2:
                continue
            entity_first_seen.setdefault(canon, s_idx)
            row = per_sentence_roles.setdefault(canon, ["–"] * n_sents)
            row[s_idx] = _merge_role(row[s_idx], _role_of(chunk.root))

    # Keep entities that appear in ≥2 sentences (transitions only).
    persistent = [(c, entity_first_seen[c]) for c in per_sentence_roles
                  if sum(1 for r in per_sentence_roles[c] if r != "–") >= 2]
    persistent.sort(key=lambda x: x[1])
    entities = [c for c, _ in persistent]
    grid = [per_sentence_roles[c] for c in entities]
    return entities, grid


def _merge_role(existing: str, incoming: str) -> str:
    # Priority: S > O > X > –
    order = {"S": 3, "O": 2, "X": 1, "–": 0}
    return existing if order[existing] >= order[incoming] else incoming


# ─── topic clustering ──────────────────────────────────────────────────────


def _cluster_sentences(sentences: list[str]) -> tuple[list[int], int]:
    """Return (labels, k). Falls back to all-zeros if too few sentences."""
    n = len(sentences)
    if n < 2:
        return [0] * n, 1
    k = max(1, min(3, (n + 1) // 2))
    if k <= 1 or n <= k:
        return [0] * n, 1
    from sklearn.cluster import KMeans
    model = get_sentence_transformer()
    embs = model.encode(sentences, show_progress_bar=False,
                        normalize_embeddings=True)
    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(embs)
    return list(km.labels_), k


def _entropy(labels: list[int]) -> float:
    if not labels:
        return 0.0
    c = Counter(labels)
    total = len(labels)
    return -sum((v / total) * log2(v / total) for v in c.values() if v)


# ─── analysis ──────────────────────────────────────────────────────────────


def _grid_aggregates(entities, grid, n_sents):
    """Per-grid aggregate metrics + simple inferences for the teacher."""
    if not entities or not grid:
        return {
            "transitions": {}, "trans_total": 0,
            "ss_rate": 0.0, "drop_rate": 0.0,
            "protagonist": "", "protagonist_coverage": 0.0,
            "salient": [], "fleeting": 0,
            "longest_ss_streak": 0,
        }

    # Transition counts pooled across all entity rows.
    trans = Counter()
    longest_streak = 0
    cur_streak = 0
    for row in grid:
        for i in range(1, len(row)):
            trans[(row[i - 1], row[i])] += 1
        # longest S→S streak for any entity
        cs = 0
        for cell in row:
            if cell == "S":
                cs += 1
                longest_streak = max(longest_streak, cs)
            else:
                cs = 0
    trans_total = sum(trans.values())
    ss_count = trans[("S", "S")]
    drop_count = (trans[("S", "–")] + trans[("O", "–")] + trans[("X", "–")])

    # Protagonist = entity with the most filled (non "–") cells.
    coverage = [(ent, sum(1 for c in row if c != "–"), row)
                for ent, row in zip(entities, grid)]
    coverage.sort(key=lambda x: -x[1])
    protagonist, prot_cov, _ = coverage[0]
    fleeting = sum(1 for _, c, _ in coverage if c == 1)

    salient = [{"entity": e, "filled": c, "coverage_pct":
                round(100 * c / n_sents, 1)}
               for e, c, _ in coverage[:3]]
    return {
        "transitions":       dict(trans),
        "trans_total":       trans_total,
        "ss_rate":           round(100 * ss_count / trans_total, 1)
                              if trans_total else 0.0,
        "drop_rate":         round(100 * drop_count / trans_total, 1)
                              if trans_total else 0.0,
        "protagonist":       protagonist,
        "protagonist_coverage": round(100 * prot_cov / n_sents, 1),
        "salient":           salient,
        "fleeting":          fleeting,
        "longest_ss_streak": longest_streak,
    }


def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)
    sentences = list(doc.sents)
    sent_texts = [s.text.strip() for s in sentences]

    entities, grid = _build_entity_grid(doc)
    topic_labels, k = _cluster_sentences(sent_texts)
    focus_entropy = round(_entropy(topic_labels), 3)
    focus_score = round(1.0 - focus_entropy / log2(max(2, k)), 3) if k > 1 else 1.0

    grid_agg = _grid_aggregates(entities, grid, len(sentences))

    metrics = {
        "sentences": len(sentences),
        "tracked_entities": len(entities),
        "topics": k,
        "focus_score": focus_score,
        "topic_entropy": focus_entropy,
        "ss_continuity_pct": grid_agg["ss_rate"],
        "entity_drop_pct":   grid_agg["drop_rate"],
        "fleeting_entities": grid_agg["fleeting"],
        "longest_ss_streak": grid_agg["longest_ss_streak"],
    }
    return {
        "sentences": sent_texts,
        "topic_labels": topic_labels,
        "entities": entities,
        "grid": grid,
        "grid_agg": grid_agg,
        "metrics": metrics,
    }


# ─── rendering ─────────────────────────────────────────────────────────────


def _topic_color(idx: int) -> str:
    return _TOPIC_COLORS[idx % len(_TOPIC_COLORS)]


_RIBBON_COLORS = [
    "#3b82f6", "#16a34a", "#d97706", "#dc2626",
    "#7c3aed", "#0891b2", "#be185d", "#65a30d",
    "#9333ea", "#0ea5e9", "#ca8a04", "#475569",
]
# Per-role ribbon thickness (1.0 = full ribbon height).
_ROLE_THICKNESS = {"S": 1.0, "O": 0.55, "X": 0.28, "–": 0.05}


def _entity_ribbon_svg(entities: list[str], grid: list[list[str]],
                       n_sents: int) -> str:
    """Render an entity-flow ribbon chart (Sankey-flavoured).

    One horizontal lane per entity; lane height is fixed; ribbon
    thickness within each sentence-column encodes the entity's role
    (S = full, O = ~half, X = thin, absent = near-zero).  At a glance:
    long fat ribbons = persistent protagonists; thin ribbons that fade
    = lexical churn.
    """
    if not entities or not grid or not n_sents:
        return ('<div style="color:#888; font-style:italic; font-size:13px;">'
                '(no entities to draw ribbons for)</div>')

    # Limit to top-12 most-present entities (keeps SVG readable).
    pairs = sorted(
        ((e, row, sum(_ROLE_THICKNESS.get(c, 0) for c in row))
         for e, row in zip(entities, grid)),
        key=lambda x: -x[2]
    )[:12]
    if not pairs:
        return ""
    ents = [p[0] for p in pairs]
    rows = [p[1] for p in pairs]

    n_e = len(ents)
    lane_h    = 26
    label_w   = 130
    pad       = 8
    body_w    = 760
    height    = lane_h * n_e + 2 * pad + 18    # +18 for x-axis ticks
    width     = label_w + body_w + pad

    col_w = body_w / max(n_sents, 1)
    svg: list[str] = []

    # Background lanes.
    for i, ent in enumerate(ents):
        y = pad + i * lane_h
        svg.append(
            f'<rect x="{label_w}" y="{y + 2}" width="{body_w}" '
            f'height="{lane_h - 4}" fill="#fafafa" stroke="#eee" '
            f'stroke-width="0.5" />'
        )
        svg.append(
            f'<text x="{label_w - 6}" y="{y + lane_h / 2 + 4}" font-size="12" '
            f'fill="#222" text-anchor="end" '
            f'font-family="-apple-system,sans-serif">{ent}</text>'
        )

    # Sentence index ticks at the bottom (every ~5 sentences).
    step = max(1, n_sents // 10)
    for s in range(0, n_sents, step):
        x = label_w + s * col_w + col_w / 2
        svg.append(
            f'<text x="{x:.1f}" y="{height - 4}" font-size="9" fill="#888" '
            f'text-anchor="middle">S{s + 1}</text>'
        )

    # Ribbons.
    for i, (ent, row) in enumerate(zip(ents, rows)):
        color = _RIBBON_COLORS[i % len(_RIBBON_COLORS)]
        y_mid = pad + i * lane_h + lane_h / 2
        for s, role in enumerate(row):
            t = _ROLE_THICKNESS.get(role, 0)
            if t < 0.1:
                continue
            h = (lane_h - 6) * t
            x = label_w + s * col_w + 0.5
            y = y_mid - h / 2
            svg.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{col_w - 1:.1f}" '
                f'height="{h:.1f}" fill="{color}" opacity="0.85" rx="1.5">'
                f'<title>{ent} · S{s + 1} · role {role}</title></rect>'
            )

    return (
        '<div style="margin:6px 0 14px 0; padding:8px; background:#fff; '
        'border:1px solid #d0d7de; border-radius:8px;">'
        '<div style="font-size:11px; color:#6e7681; letter-spacing:.5px; '
        'text-transform:uppercase; margin-bottom:4px;">'
        'Entity-flow ribbons '
        '<span style="color:#888; text-transform:none; letter-spacing:0;">'
        '— ribbon thickness = role weight (S thick, O medium, X thin)'
        '</span></div>'
        f'<svg viewBox="0 0 {width} {height}" '
        f'style="display:block; width:100%; height:auto;">'
        + "".join(svg) +
        '</svg>'
        '<div style="font-size:11px; color:#888; margin-top:4px;">'
        'Fat continuous ribbons = persistent protagonists.  Short or '
        'fading ribbons = lexical churn / fleeting referents.  '
        'Showing top 12 most-present entities; full S/O/X grid below.'
        '</div></div>'
    )


def _entity_grid_insights_html(analysis) -> str:
    """Aggregates + plain-language inferences drawn from the entity grid."""
    g = analysis.get("grid_agg", {})
    n_sents = analysis["metrics"]["sentences"]
    if not g or not g.get("salient"):
        return ('<div style="margin:8px 0 12px 0; padding:10px 14px; '
                'background:#fff; border:1px solid #d0d7de; border-radius:8px; '
                'font-size:13px; color:#666;">'
                '<i>No persistent entities tracked across ≥2 sentences.</i>'
                '</div>')

    salient_rows = "".join(
        f'<tr><td style="padding:2px 8px 2px 0; color:#3b82f6;">'
        f'<b>{escape(e["entity"])}</b></td>'
        f'<td style="padding:2px 8px;">{e["filled"]}/{n_sents} sentences '
        f'({e["coverage_pct"]}%)</td></tr>'
        for e in g["salient"]
    )

    notes: list[str] = []
    if g["ss_rate"] >= 25:
        notes.append(
            f"<b>Stable focus.</b>  {g['ss_rate']}% of entity transitions are "
            "Subject→Subject — the same referent stays the grammatical "
            "subject across consecutive sentences (repetitive, easy to follow)."
        )
    elif g["ss_rate"] <= 5:
        notes.append(
            f"<b>Shifting focus.</b>  Only {g['ss_rate']}% S→S transitions — "
            "subjects change sentence-to-sentence; readers must track many "
            "shifts."
        )
    if g["drop_rate"] >= 50:
        notes.append(
            f"<b style=\"color:#c0392b;\">High lexical churn.</b>  "
            f"{g['drop_rate']}% of transitions are *entity → absent* "
            "— most referents appear briefly and disappear.  Consider "
            "trimming or re-introducing entities for cohesion."
        )
    if g["fleeting"] >= 3:
        notes.append(
            f"{g['fleeting']} entities appear in only one sentence — "
            "incidental mentions, may be removable noise."
        )
    if g["longest_ss_streak"] >= 4:
        notes.append(
            f"Longest unbroken subject streak: {g['longest_ss_streak']} "
            "sentences — a clear protagonist arc."
        )
    if g["protagonist_coverage"] >= 40:
        notes.append(
            f"<b>Protagonist:</b> "
            f"<span style=\"color:#3b82f6;\">{escape(g['protagonist'])}</span> "
            f"appears in {g['protagonist_coverage']}% of sentences."
        )

    if not notes:
        notes.append(
            "<i>No specific discourse concerns flagged.</i>  Entity "
            "introductions and continuations look balanced."
        )

    items = "".join(f"<li style=\"margin:4px 0;\">{n}</li>" for n in notes)
    return (
        '<div style="margin:8px 0 14px 0; padding:10px 14px; '
        'background:#fff; border:1px solid #d0d7de; border-radius:8px;">'
        '<div style="font-size:11px; color:#6e7681; letter-spacing:.5px; '
        'text-transform:uppercase; margin-bottom:6px;">'
        'Entity-grid insights</div>'
        '<table style="font-size:12px; color:#333; margin:0 0 8px 0; '
        'border-collapse:collapse;">' + salient_rows + '</table>'
        f'<ul style="margin:6px 0 2px 18px; padding:0; font-size:13px; '
        f'color:#222;">{items}</ul>'
        '</div>'
    )


def _grid_html(entities: list[str], grid: list[list[str]], n_sents: int) -> str:
    if not entities:
        return ('<div style="color:#888; font-style:italic;">'
                '(no entity recurs across ≥2 sentences)</div>')

    role_bg = {"S": "#cfe2f4", "O": "#ffe1c2", "X": "#eeeeee", "–": "#fafafa"}
    role_fg = {"S": "#0b3d6b", "O": "#7a3a00", "X": "#555", "–": "#bbb"}

    head_cells = "".join(
        f'<th style="padding:3px 6px; font-size:11px; color:#666; '
        f'background:#f4f4f4; border-bottom:1px solid #ddd;">S{i + 1}</th>'
        for i in range(n_sents)
    )
    rows = []
    for ent, row in zip(entities, grid):
        cells = "".join(
            f'<td style="text-align:center; padding:2px 6px; '
            f'background:{role_bg[r]}; color:{role_fg[r]}; '
            f'font-weight:600; font-size:12px; border:1px solid #fff;">{r}</td>'
            for r in row
        )
        rows.append(
            f'<tr><th style="text-align:left; padding:3px 8px; font-size:12px; '
            f'background:#fafafa; color:#333; border-right:1px solid #ddd;">'
            f'{escape(ent)}</th>{cells}</tr>'
        )

    return (
        f'<div style="margin:8px 0;"><table style="border-collapse:collapse; '
        f'background:#fff; border:1px solid #ddd; border-radius:6px; '
        f'overflow:hidden;">'
        f'<tr><th style="background:#f4f4f4;"></th>{head_cells}</tr>'
        + "".join(rows) +
        f'</table></div>'
    )


def render(text: str, analysis: Optional[dict] = None) -> str:
    if analysis is None:
        analysis = analyze(text)

    sentences = analysis["sentences"]
    labels = analysis["topic_labels"]

    sentence_blocks = []
    for sent_text, lbl in zip(sentences, labels):
        bg = _topic_color(lbl)
        sentence_blocks.append(
            f'<div style="background:{bg}; padding:8px 10px; margin:4px 0; '
            f'border-radius:6px;" title="topic {lbl}">'
            f'{escape(sent_text)}</div>'
        )

    grid_html = _grid_html(analysis["entities"], analysis["grid"], len(sentences))

    body_html = (
        _entity_grid_insights_html(analysis) +
        '<h4 style="margin:14px 0 4px 0;">Entity-flow ribbons '
        '<span style="color:#888; font-weight:400;">'
        '— at-a-glance view; full grid follows for drill-down'
        '</span></h4>' +
        _entity_ribbon_svg(analysis["entities"], analysis["grid"],
                           len(analysis["sentences"])) +
        '<h4 style="margin:14px 0 4px 0;">Topic flow</h4>' +
        "".join(sentence_blocks) +
        '<h4 style="margin:18px 0 4px 0;">Entity grid '
        '<span style="color:#888; font-weight:400;">'
        '— drill-down (rows = entities, columns = sentences)'
        '</span></h4>' +
        '<div style="font-size:12px; color:#555; margin-bottom:6px;">'
        'S = subject, O = object, X = other, – = absent.</div>' +
        grid_html
    )

    legend = render_legend([
        (f"background:{_topic_color(0)};", "Topic 0", ""),
        (f"background:{_topic_color(1)};", "Topic 1", ""),
        (f"background:{_topic_color(2)};", "Topic 2", ""),
        ("background:#cfe2f4;", "Subject (S)", "in entity grid"),
        ("background:#ffe1c2;", "Object (O)", "in entity grid"),
    ])
    m = analysis["metrics"]
    metrics_html = render_metrics({
        "Sentences": (m["sentences"], "Total sentences."),
        "Tracked entities": (m["tracked_entities"],
            "Entities that recur across ≥2 sentences (rows of the grid)."),
        "Topics": (m["topics"],
            "Topic clusters detected by KMeans over sentence embeddings."),
        "Focus score": (m["focus_score"],
            "1 - normalised topic entropy.  1.0 = single topic throughout; "
            "0.0 = topic-hopping."),
        "Topic entropy": (m["topic_entropy"],
            "Shannon entropy over topic-cluster assignments. Lower = more focused."),
        "S→S continuity %": (m.get("ss_continuity_pct", 0),
            "Share of entity transitions that keep the same Subject — "
            "high values mean a stable protagonist."),
        "Entity drop %": (m.get("entity_drop_pct", 0),
            "Share of transitions where an entity disappears — high values "
            "mean lexical churn."),
        "Fleeting entities": (m.get("fleeting_entities", 0),
            "Entities that appear in only one sentence (incidental noise)."),
        "Longest S→S streak": (m.get("longest_ss_streak", 0),
            "Longest run of consecutive sentences where one entity stays "
            "the subject — clear protagonist signal."),
    })

    return render_page(
        "Dimension 8 — Discourse Structure",
        legend,
        metrics_html,
        body_html,
    )
