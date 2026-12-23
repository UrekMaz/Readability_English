"""Dimension 9 — Semantics and Pragmatics.

Three sub-features rolled into one view:

1. **Concreteness/abstractness per sentence** — Brysbaert et al. (2014)
   gives a 1–5 concreteness rating for ~40k English lemmas. We average
   over content lemmas in each sentence and color it on a brown→teal
   gradient (brown = abstract, teal = concrete).

2. **Figurative language** — flagged via robust syntactic patterns,
   not a hand-coded idiom list:
     * **Simile** — "X like Y" (NOUN|VERB + LIKE-as-prep + NOUN|VERB),
       and "as ADJ as Y".
     * **Highly-abstract sentences** — concreteness < 2.5 over ≥3
       content words also picks up bookish / metaphor-prone passages.

3. **Concept graph** — noun chunks become nodes (sized by document
   frequency); edges are added when two concepts co-occur in the same
   sentence OR exceed a sentence-transformer cosine-similarity
   threshold. Causal-connective edges (`because`, `so`, `therefore`,
   `leads to`…) are drawn as directed edges to surface implications.
   Rendered with matplotlib + networkx and embedded as a base64 PNG.
"""
from __future__ import annotations
from html import escape
from io import BytesIO
import base64
from statistics import mean
from typing import Optional

from ..nlp import get_spacy, get_sentence_transformer
from ..utils.color import lerp
from ..utils.concreteness import lookup as concreteness_lookup
from ..utils.figurative import (
    find_similes, find_idioms, find_metaphors,
    get_indian_entity_lexicon, find_cultural_entities,
    get_idiom_matcher, get_metaphor_pipe,
)
from ..utils.connectives import CONNECTIVES_BY_CATEGORY
from ..render import render_legend, render_metrics, render_page


# Concrete sentences = teal; abstract = brown.
# Linear gradient endpoints for sentence concreteness.  Punchier than
# before — the previous soft pastels collapsed into one washed-out tone
# in practice.
_ABSTRACT_BG = "#d6a36b"   # warm brown — abstract
_CONCRETE_BG = "#6ec4a8"   # teal — concrete

CAUSAL_CONN = set(CONNECTIVES_BY_CATEGORY.get("causal", []))


# ─── concreteness ──────────────────────────────────────────────────────────


def _sentence_concreteness(sent) -> tuple[Optional[float], int]:
    scores = []
    for tok in sent:
        if tok.pos_ in {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}:
            v = concreteness_lookup(tok.lemma_) or concreteness_lookup(tok.text)
            if v is not None:
                scores.append(v)
    if not scores:
        return None, 0
    return mean(scores), len(scores)


# ─── figurative ────────────────────────────────────────────────────────────


def _detect_figurative(sent) -> list[dict]:
    flags = []
    toks = list(sent)
    # "as ADJ as ..." simile
    for i, t in enumerate(toks):
        if (t.text.lower() == "as" and i + 2 < len(toks)
                and toks[i + 1].pos_ == "ADJ"
                and toks[i + 2].text.lower() == "as"):
            flags.append({
                "kind": "simile",
                "start": t.idx,
                "end": toks[i + 2].idx + len(toks[i + 2]),
                "note": f'"as {toks[i+1].text} as ..." simile',
            })
        # "like" as preposition between content words
        if (t.text.lower() == "like" and t.pos_ in {"ADP", "SCONJ", "INTJ"}):
            left = toks[i - 1] if i > 0 else None
            right = toks[i + 1] if i + 1 < len(toks) else None
            if (left and right
                    and left.pos_ in {"NOUN", "PROPN", "VERB", "PRON"}
                    and right.pos_ in {"NOUN", "PROPN", "DET", "ADJ"}):
                flags.append({
                    "kind": "simile",
                    "start": t.idx,
                    "end": t.idx + len(t),
                    "note": f'"{left.text} like {right.text}" simile',
                })
    return flags


# ─── concept graph ─────────────────────────────────────────────────────────

# Phrases below this token length are kept as-is; longer ones are
# truncated for legibility on the canvas (full text still in the tooltip
# of the hover, but the PNG just shows the truncated label).
_MAX_LABEL_TOKENS = 4

# Two phrases are merged into one node when their cosine similarity is
# above this threshold (covers "the red ball" / "red ball" / "his ball").
_MERGE_SIM = 0.82

# Edge thickness mapping. Edges are drawn only when sim ≥ DRAW_SIM or
# the two phrases co-occurred in a sentence.
_DRAW_SIM = 0.30
_MAX_PHRASES = 14


def _phrase_span_no_det(chunk):
    """Trim only the leading DET / possessive tokens; return a spaCy
    Span so .text preserves original spacing (so 'chlorophyll-rich
    leaves' stays unchanged)."""
    keep_start = chunk.start
    while keep_start < chunk.end:
        t = chunk.doc[keep_start]
        if t.pos_ == "DET" or t.dep_ == "poss":
            keep_start += 1
        else:
            break
    if keep_start >= chunk.end:
        keep_start = chunk.start
    return chunk.doc[keep_start:chunk.end]


def _phrase_text(chunk) -> str:
    return _phrase_span_no_det(chunk).text.strip()


def _phrase_canon(chunk) -> str:
    """Lowercased lemma sequence (used only for deduping, not display)."""
    span = _phrase_span_no_det(chunk)
    return " ".join(t.lemma_.lower() for t in span if not t.is_space).strip()


def _truncate_label(text: str) -> str:
    parts = text.split()
    if len(parts) <= _MAX_LABEL_TOKENS:
        return text
    return " ".join(parts[:_MAX_LABEL_TOKENS]) + "…"


def _extract_phrases(doc):
    """Yield {canon, label, head_lemma, sent_idx, char_start} per chunk."""
    sent_starts = {s.start: i for i, s in enumerate(doc.sents)}
    sent_idx_map: dict[int, int] = {}
    cur_idx = -1
    for i, sent in enumerate(doc.sents):
        for tok in sent:
            sent_idx_map[tok.i] = i

    out = []
    for chunk in doc.noun_chunks:
        if chunk.root.pos_ == "PRON":
            continue
        if len(chunk.root.lemma_) < 2:
            continue
        canon = _phrase_canon(chunk)
        if not canon:
            continue
        out.append({
            "canon": canon,
            "label": _truncate_label(_phrase_text(chunk)),
            "full": _phrase_text(chunk),
            "head_lemma": chunk.root.lemma_.lower(),
            "sent_idx": sent_idx_map.get(chunk.root.i, 0),
            "char_start": chunk.start_char,
        })
    return out


def _merge_phrases_by_similarity(phrases, embeddings, sim_threshold: float):
    """Greedy merge: walk phrases in document order, merge each into an
    existing canonical when cosine ≥ threshold AND head lemma matches.
    Returns (canon_to_node_id, node_data list, embedding-of-each-node)."""
    import numpy as np
    canon_to_node: dict[str, int] = {}
    node_data: list[dict] = []
    node_embs: list = []

    for ph, emb in zip(phrases, embeddings):
        # exact-canon hit
        if ph["canon"] in canon_to_node:
            nid = canon_to_node[ph["canon"]]
            node_data[nid]["count"] += 1
            node_data[nid]["sentences"].add(ph["sent_idx"])
            continue

        # similarity merge: must share the same head lemma to avoid
        # collapsing "the red ball" with "the blue ball" of the same domain.
        merged_into = None
        for nid, ndata in enumerate(node_data):
            if ndata["head_lemma"] != ph["head_lemma"]:
                continue
            sim = float(np.dot(node_embs[nid], emb))
            if sim >= sim_threshold:
                merged_into = nid
                break
        if merged_into is not None:
            ndata = node_data[merged_into]
            ndata["count"] += 1
            ndata["sentences"].add(ph["sent_idx"])
            # prefer the longest label as the displayed one
            if len(ph["full"]) > len(ndata["label_full"]):
                ndata["label"] = ph["label"]
                ndata["label_full"] = ph["full"]
            canon_to_node[ph["canon"]] = merged_into
            continue

        # new node
        nid = len(node_data)
        node_data.append({
            "id": nid,
            "label": ph["label"],
            "label_full": ph["full"],
            "head_lemma": ph["head_lemma"],
            "count": 1,
            "sentences": {ph["sent_idx"]},
            "canons": {ph["canon"]},
        })
        node_embs.append(emb)
        canon_to_node[ph["canon"]] = nid
    return canon_to_node, node_data, node_embs


def _causal_edges_phrases(doc, canon_to_node) -> list[tuple[int, int]]:
    """Detect causal connectives sitting between phrases in the same
    sentence; emit directed edges from any left-of-connective phrase
    node to any right-of-connective phrase node.

    Connective matches are word-boundary-aligned (using spaCy's token
    offsets) so 'so' won't match inside 'adviSOr'."""
    edges: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for sent in doc.sents:
        # Word-boundary offsets for this sentence (relative to sent start).
        boundaries = set()
        for tok in sent:
            rel_start = tok.idx - sent.start_char
            boundaries.add(rel_start)
            boundaries.add(rel_start + len(tok))
        sent_text_lower = sent.text.lower()
        for conn in CAUSAL_CONN:
            start = 0
            while True:
                idx = sent_text_lower.find(conn, start)
                if idx == -1:
                    break
                end = idx + len(conn)
                if idx in boundaries and end in boundaries:
                    left, right = set(), set()
                    for chunk in sent.noun_chunks:
                        if chunk.root.pos_ == "PRON":
                            continue
                        canon = _phrase_canon(chunk)
                        node_id = canon_to_node.get(canon)
                        if node_id is None:
                            continue
                        relative_pos = chunk.start_char - sent.start_char
                        (left if relative_pos < idx else right).add(node_id)
                    for a in left:
                        for b in right:
                            if a != b and (a, b) not in seen:
                                seen.add((a, b))
                                edges.append((a, b))
                start = idx + 1
    return edges


def _cluster_nodes(node_embs, sim_threshold: float = 0.55) -> list[int]:
    """Agglomerative clustering on cosine distance. Returns one cluster
    label per node. Falls back to all-zeros for tiny graphs."""
    n = len(node_embs)
    if n <= 2:
        return [0] * n
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering
    embs = np.asarray(node_embs)
    dist = 1.0 - (embs @ embs.T)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, 2.0)
    try:
        ac = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1.0 - sim_threshold,
            metric="precomputed",
            linkage="average",
        )
        labels = ac.fit_predict(dist)
    except Exception:
        return [0] * n
    return list(labels)


_CLUSTER_PALETTE = [
    "#cfe2f4", "#ffe1c2", "#d6f0d2", "#f4cdd7",
    "#e0d5f0", "#fff1a8", "#cce8e3", "#f0d4be",
]


def _build_graph_image(doc) -> str:
    """Render the concept graph as a base64 PNG data URI."""
    phrases = _extract_phrases(doc)
    if not phrases:
        return ""

    model = get_sentence_transformer()
    import numpy as np
    embeddings = model.encode(
        [p["full"] for p in phrases],
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    canon_to_node, node_data, node_embs = _merge_phrases_by_similarity(
        phrases, embeddings, _MERGE_SIM,
    )
    if not node_data:
        return ""

    # Keep the most frequent / talkative phrases on the canvas.
    node_data.sort(key=lambda n: (-n["count"], -len(n["sentences"])))
    if len(node_data) > _MAX_PHRASES:
        keep_ids = {n["id"] for n in node_data[:_MAX_PHRASES]}
    else:
        keep_ids = {n["id"] for n in node_data}

    keep_node_data = [n for n in node_data if n["id"] in keep_ids]
    id_to_idx = {n["id"]: i for i, n in enumerate(keep_node_data)}
    keep_embs = [node_embs[n["id"]] for n in keep_node_data]
    cluster_labels = _cluster_nodes(keep_embs)

    import networkx as nx
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    G = nx.DiGraph()
    for i, nd in enumerate(keep_node_data):
        G.add_node(i, label=nd["label"], count=nd["count"])

    embs_arr = np.asarray(keep_embs)
    sim_matrix = embs_arr @ embs_arr.T

    # Co-occurrence edges (sentence-level).
    cooccur = set()
    for sent in doc.sents:
        present_local: list[int] = []
        for chunk in sent.noun_chunks:
            if chunk.root.pos_ == "PRON":
                continue
            nid = canon_to_node.get(_phrase_canon(chunk))
            if nid is None or nid not in id_to_idx:
                continue
            local = id_to_idx[nid]
            if local not in present_local:
                present_local.append(local)
        for i, a in enumerate(present_local):
            for b in present_local[i + 1:]:
                if a == b:
                    continue
                cooccur.add((min(a, b), max(a, b)))

    # Build edges with sim-based thickness. Co-occurring pairs always
    # draw; other pairs draw if sim ≥ _DRAW_SIM.
    n = len(keep_node_data)
    edge_list = []  # (u, v, sim, is_cooccur)
    for u in range(n):
        for v in range(u + 1, n):
            sim = float(sim_matrix[u, v])
            is_co = (u, v) in cooccur
            if is_co or sim >= _DRAW_SIM:
                edge_list.append((u, v, sim, is_co))

    # Directed causal edges → drawn on top, override default style.
    causal_pairs_global = _causal_edges_phrases(doc, canon_to_node)
    causal_local = []
    for a, b in causal_pairs_global:
        if a in id_to_idx and b in id_to_idx:
            causal_local.append((id_to_idx[a], id_to_idx[b]))

    # Layout — keep only the strongest cohesion edges as attractors so
    # tightly-related nodes still cluster, but don't pile every edge in
    # (otherwise highly-similar nodes collapse onto each other and the
    # causal arrows have no room to render). For each node we keep at
    # most its top-2 strongest incident edges in the layout graph.
    Glayout = nx.Graph()
    Glayout.add_nodes_from(range(n))
    per_node_edges: dict[int, list[tuple[int, float]]] = {i: [] for i in range(n)}
    for u, v, sim, _is_co in edge_list:
        per_node_edges[u].append((v, sim))
        per_node_edges[v].append((u, sim))
    kept_pairs: set[tuple[int, int]] = set()
    for u, neighbours in per_node_edges.items():
        neighbours.sort(key=lambda x: -x[1])
        for v, _sim in neighbours[:2]:
            kept_pairs.add((min(u, v), max(u, v)))
    Glayout.add_edges_from(kept_pairs)
    pos = nx.spring_layout(
        Glayout, seed=42, k=1.8, iterations=400, scale=1.6,
    )

    fig, ax = plt.subplots(figsize=(11.5, 7.5), dpi=120)

    # Edge thickness encodes semantic overlap. We rescale per-document
    # so the strongest edge always reads at full thickness (otherwise
    # texts with uniformly-modest similarities look identically thin).
    if edge_list:
        sims = [s for _, _, s, _ in edge_list]
        max_sim = max(sims) or 1e-6
        min_sim = min(sims)
        sim_range = max(0.05, max_sim - min_sim)
    else:
        max_sim = 1.0
        min_sim = 0.0
        sim_range = 1.0

    for u, v, sim, is_co in edge_list:
        norm = (sim - min_sim) / sim_range
        width = 0.6 + 6.5 * norm
        alpha = 0.30 + 0.60 * norm
        color = "#3b82f6" if is_co else "#9aa5b1"
        ax.plot(
            [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
            linewidth=width, color=color, alpha=alpha, zorder=1,
        )

    # Nodes: size by frequency, color by cluster.
    max_count = max(nd["count"] for nd in keep_node_data) or 1
    sizes = [
        260 + (nd["count"] / max_count) * 1100
        for nd in keep_node_data
    ]
    palette = _CLUSTER_PALETTE
    node_colors = [palette[cluster_labels[i] % len(palette)] for i in range(n)]
    node_id_to_size = {i: sizes[i] for i in range(n)}
    nodes_only = nx.Graph()
    nodes_only.add_nodes_from(range(n))
    nx.draw_networkx_nodes(
        nodes_only, pos, node_size=sizes, node_color=node_colors,
        edgecolors="#3b5998", linewidths=1.2, ax=ax,
    )

    # Directed causal arrows — drawn ABOVE the nodes so the arrowheads
    # are visible (their middles get hidden inside the target node, but
    # the head pokes out). Curved so multiple parallel arrows fan out.
    if causal_local:
        Gd = nx.DiGraph()
        Gd.add_nodes_from(range(n))
        Gd.add_edges_from(causal_local)
        nx.draw_networkx_edges(
            Gd, pos, ax=ax, edgelist=causal_local,
            edge_color="#c0392b", arrows=True, arrowstyle="-|>",
            arrowsize=22, width=2.4, alpha=0.95,
            connectionstyle="arc3,rad=0.22",
            node_size=[node_id_to_size[i] for i in range(n)],
        )

    # Labels: the trimmed phrase text.
    for i, nd in enumerate(keep_node_data):
        ax.text(
            pos[i][0], pos[i][1], nd["label"],
            ha="center", va="center", fontsize=8.5,
            color="#222", zorder=3,
        )

    ax.set_axis_off()
    ax.set_title(
        "Concept graph — phrases as nodes · size = frequency · "
        "edge thickness = semantic overlap · red = causal",
        fontsize=10, color="#444",
    )
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# ─── analysis ──────────────────────────────────────────────────────────────


def _concept_timeline(phrases):
    """Return per-sentence concept introductions.

    [{ sent_idx, new: [labels], revisits: [(label, intro_sent_idx)] }, ...]

    A concept's "introduction sentence" is the first sentence it appears
    in (by canonical form).  Subsequent appearances are revisits, with a
    pointer back to the introduction sentence so the timeline can draw a
    'returned to S<n>' note.
    """
    first_seen: dict[str, int] = {}
    first_label: dict[str, str] = {}
    # Sort phrases in document order.
    phrases = sorted(phrases, key=lambda p: (p["sent_idx"], p["char_start"]))
    timeline: dict[int, dict] = {}
    for p in phrases:
        canon = p["canon"]
        s_idx = p["sent_idx"]
        bucket = timeline.setdefault(s_idx, {"new": [], "revisits": []})
        if canon not in first_seen:
            first_seen[canon] = s_idx
            first_label[canon] = p["label"]
            bucket["new"].append(p["label"])
        else:
            intro = first_seen[canon]
            if intro != s_idx:
                # Don't double-record the same canonical inside one sentence.
                already = {r[0] for r in bucket["revisits"]}
                if first_label[canon] not in already:
                    bucket["revisits"].append((first_label[canon], intro))
    return timeline


def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)

    sentences_data = []
    all_concs = []
    figurative_flags = []
    sent_ranges = []
    for sent in doc.sents:
        conc, n_content = _sentence_concreteness(sent)
        figs = _detect_figurative(sent)
        if conc is not None:
            all_concs.append(conc)
        sentences_data.append({
            "text": sent.text.strip(),
            "concreteness": conc,
            "n_content": n_content,
            "figurative": figs,
            "char_start": sent.start_char,
            "char_end":   sent.end_char,
        })
        sent_ranges.append((sent.start_char, sent.end_char))
        figurative_flags.extend(figs)

    phrases = _extract_phrases(doc)
    timeline = _concept_timeline(phrases)

    # ── figurative-language spans (similes / idioms / metaphors) ────────
    simile_spans   = find_similes(doc)             # cheap, always on
    idiom_spans    = find_idioms(doc)              # ~4s first time
    metaphor_spans = find_metaphors(text)          # opt-in (XLM-R)

    # ── cultural-entity spans (Bhasha-Wiki-Indic) ───────────────────────
    indian_lex = get_indian_entity_lexicon()
    cultural_spans = find_cultural_entities(doc, indian_lex)

    # ── concept-introduction-rate sparkline data ────────────────────────
    intro_rate = []
    for i in range(len(sentences_data)):
        intro_rate.append(len(timeline.get(i, {}).get("new", [])))

    # Whether the heavy resources were available, for the metrics panel.
    capability = {
        "idiom_matcher":      get_idiom_matcher() is not None,
        "metaphor_model":     get_metaphor_pipe() is not None,
        "indian_entity_lex":  indian_lex is not None,
    }

    metrics = {
        "sentences": len(sentences_data),
        "mean_concreteness": round(mean(all_concs), 2) if all_concs else 0.0,
        "min_concreteness": round(min(all_concs), 2) if all_concs else 0.0,
        "figurative_flags": len(figurative_flags),
        "similes":          len(simile_spans),
        "idioms":           len(idiom_spans),
        "metaphors":        len(metaphor_spans),
        "cultural_entities": len(cultural_spans),
        "concepts": len(set(p["canon"] for p in phrases)),
    }
    return {
        "sentences": sentences_data,
        "concept_timeline": timeline,
        "intro_rate": intro_rate,
        "simile_spans":   simile_spans,
        "idiom_spans":    idiom_spans,
        "metaphor_spans": metaphor_spans,
        "cultural_spans": cultural_spans,
        "capability":     capability,
        "metrics": metrics,
        "_text": text,
    }


# ─── rendering ─────────────────────────────────────────────────────────────


def _bg_for_conc(c: Optional[float]) -> str:
    if c is None:
        return "#f5f5f5"
    # Map 1.0 → abstract, 5.0 → concrete.
    t = max(0.0, min(1.0, (c - 1.0) / 4.0))
    return lerp(_ABSTRACT_BG, _CONCRETE_BG, t)


def _concept_timeline_html(sentences, timeline) -> str:
    """Vertical, sentence-by-sentence reveal of concepts.

    Each row shows the sentence index + sentence text on the left, and
    on the right two clusters of pill-chips:
      - "NEW" — concepts introduced for the first time here
      - "↺ from S<n>" — concepts revisited from earlier sentence n
    """
    if not timeline:
        return ('<div style="color:#888; font-style:italic;">'
                '(no concepts extracted)</div>')

    rows: list[str] = []
    new_pill = ("display:inline-block; padding:2px 8px; margin:2px 4px 2px 0; "
                "border-radius:10px; background:#2c9e63; color:#fff; "
                "font-size:11px; font-weight:600;")
    revisit_pill = ("display:inline-block; padding:2px 8px; margin:2px 4px 2px 0; "
                    "border-radius:10px; background:#fff; color:#3b5998; "
                    "border:1px solid #3b5998; font-size:11px;")

    for i, sent in enumerate(sentences):
        bucket = timeline.get(i, {"new": [], "revisits": []})
        new_chips = "".join(
            f'<span style="{new_pill}" title="introduced at sentence {i+1}">'
            f'{escape(c)}</span>'
            for c in bucket["new"]
        )
        revisit_chips = "".join(
            f'<span style="{revisit_pill}" '
            f'title="first introduced at sentence {intro+1}">'
            f'↺ {escape(label)} <span style="opacity:.7;">'
            f'(from S{intro+1})</span></span>'
            for label, intro in bucket["revisits"]
        )
        if not new_chips and not revisit_chips:
            chips_html = ('<span style="color:#999; font-size:11px; '
                          'font-style:italic;">no new concepts</span>')
        else:
            chips_html = new_chips + revisit_chips

        rows.append(
            f'<div id="d9-s{i}" '
            'style="display:grid; grid-template-columns:36px 1fr 1.1fr; '
            'gap:10px; padding:8px 6px; border-bottom:1px solid #eee;">'
            f'<div style="color:#888; font-size:11px; padding-top:4px; '
            f'text-align:right;">S{i+1}</div>'
            f'<div style="font-size:13px; color:#222; line-height:1.5;">'
            f'{escape(sent["text"])}</div>'
            f'<div style="padding-top:2px;">{chips_html}</div>'
            '</div>'
        )

    return (
        '<div style="margin:6px 0 14px 0; border:1px solid #d0d7de; '
        'border-radius:8px; background:#fff;">'
        '<div style="display:grid; grid-template-columns:36px 1fr 1.1fr; '
        'gap:10px; padding:6px 6px; background:#f4f4f4; '
        'border-bottom:1px solid #ddd; font-size:11px; color:#666; '
        'letter-spacing:.5px; text-transform:uppercase;">'
        '<div style="text-align:right;">#</div>'
        '<div>Sentence</div>'
        '<div>Concepts introduced / revisited</div>'
        '</div>'
        + "".join(rows) +
        '</div>'
    )


def _overlay_spans(text: str, spans: list[tuple[int, int, str, str]]
                   ) -> str:
    """Render *text* with character-range overlay spans applied.

    Each span is ``(start_char, end_char, css, title)``.  Overlapping
    spans are resolved by *first-wins* (a token sits inside the earliest
    span listed).  The text outside any span is HTML-escaped as plain.
    """
    if not spans:
        return escape(text)
    # Stable order: by start, then longer-first so a contained span
    # doesn't preempt its container.
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    out: list[str] = []
    i = 0
    for s, e, css, title in spans:
        if s < i or s >= len(text) or e <= s:
            continue
        # Plain text from i .. s
        out.append(escape(text[i:s]))
        out.append(
            f'<span title="{escape(title)}" style="{css}">'
            f'{escape(text[s:min(e, len(text))])}</span>'
        )
        i = min(e, len(text))
    out.append(escape(text[i:]))
    return "".join(out)


_FIG_CSS = {
    "simile":   "background:#fff1a8; border-bottom:2px dashed #b08900; "
                "padding:0 2px;",
    "idiom":    "background:#ffd6a8; border-bottom:2px solid #c46a14; "
                "padding:0 2px;",
    "metaphor": "background:#f5c2e7; border-bottom:2px solid #b53185; "
                "padding:0 2px;",
    "cultural": "background:#cfe0ff; border-bottom:2px dotted #3b5998; "
                "padding:0 2px;",
}


def _figurative_chip(label: str, count: int, bg: str, fg: str = "#222"
                     ) -> str:
    return (f'<span style="display:inline-block; margin:0 6px 0 0; '
            f'padding:2px 8px; border-radius:10px; background:{bg}; '
            f'color:{fg}; font-size:11px; font-weight:600;">'
            f'{escape(label)} · {count}</span>')


def render(text: str, analysis: Optional[dict] = None) -> str:
    if analysis is None:
        analysis = analyze(text)

    full_text = analysis.get("_text", text)

    # ── Combine the figurative-language + cultural-entity spans into a
    #    single list of (start_char, end_char, css, title) tuples that we
    #    overlay on the raw sentence text.
    overlay: list[tuple[int, int, str, str]] = []
    for s, e in analysis.get("simile_spans", []):
        overlay.append((s, e, _FIG_CSS["simile"], "simile"))
    for s, e, lbl in analysis.get("idiom_spans", []):
        overlay.append((s, e, _FIG_CSS["idiom"], f"idiom · {lbl}"))
    for s, e in analysis.get("metaphor_spans", []):
        overlay.append((s, e, _FIG_CSS["metaphor"], "metaphor (XLM-R)"))
    for s, e, lab in analysis.get("cultural_spans", []):
        overlay.append((s, e, _FIG_CSS["cultural"],
                        f"cultural entity ({lab})"))

    # ── Per-sentence rendering, with concreteness shading and the
    #    overlay applied to the sentence's slice of the full text.
    blocks = []
    for sent in analysis["sentences"]:
        c = sent["concreteness"]
        bg = _bg_for_conc(c)
        if c is not None:
            c_label = (f"concreteness {c:.2f} "
                       f"(n={sent['n_content']} content words)")
            badge = (
                f'<span style="float:right; font-size:10px; color:#555; '
                f'background:#fff; padding:1px 6px; border-radius:10px; '
                f'border:1px solid #ddd; margin-left:8px;">'
                f'concreteness {c:.2f}</span>'
            )
        else:
            c_label = "no concreteness data (insufficient content words)"
            badge = ""

        sent_start = sent["char_start"]
        sent_end   = sent["char_end"]
        sent_text  = full_text[sent_start:sent_end]
        # Localise overlay spans to this sentence's coordinate frame.
        local_spans = [(s - sent_start, e - sent_start, css, title)
                       for (s, e, css, title) in overlay
                       if s >= sent_start and e <= sent_end]
        sent_html = _overlay_spans(sent_text, local_spans)

        blocks.append(
            f'<div title="{escape(c_label)}" '
            f'style="background:{bg}; padding:8px 10px; margin:4px 0; '
            f'border-radius:6px; line-height:1.55;">'
            f'{badge}{sent_html}</div>'
        )
    sentences_html = "".join(blocks)

    # ── Concept-introduction-rate sparkline ─────────────────────────────
    # Goes above the timeline.  Each step = 1 sentence; value = number of
    # new concepts introduced in that sentence.  Dots are clickable —
    # they scroll the timeline row for that sentence into view.
    intro_rate = analysis.get("intro_rate") or []
    sparkline_html = ""
    if len(intro_rate) >= 2:
        from .d7_coherence import _interactive_sparkline, _ISL_FLASH_CSS
        peak = max(intro_rate) or 1
        spark = _interactive_sparkline(
            [float(v) for v in intro_rate],
            list(range(len(intro_rate))),
            anchor_prefix="d9-s",
            container_id="d9-intro-spark",
            low=0.0, high=float(peak),
            value_label_fmt="{:.0f} new",
        )
        sparkline_html = (
            _ISL_FLASH_CSS +
            '<div style="margin:6px 0 14px 0;">'
            '<div style="font-size:11px; color:#6e7681; letter-spacing:.5px; '
            'text-transform:uppercase; margin-bottom:4px;">'
            'Concept-introduction rate · new concepts per sentence'
            '</div>'
            f'{spark}'
            '<div style="font-size:11px; color:#888; margin-top:3px;">'
            'Flat = consolidating; tall spikes = information overload.  '
            'Click any dot to jump to that sentence in the timeline below.'
            '</div></div>'
        )

    timeline_html = _concept_timeline_html(
        analysis["sentences"], analysis.get("concept_timeline", {})
    )

    # ── Figurative summary chips (counts + capability notice) ───────────
    m = analysis["metrics"]
    cap = analysis.get("capability", {})
    fig_chips = [
        _figurative_chip("Similes",  m.get("similes", 0),  "#fff1a8"),
        _figurative_chip("Idioms",   m.get("idioms", 0),   "#ffd6a8"),
        _figurative_chip("Metaphors", m.get("metaphors", 0), "#f5c2e7"),
        _figurative_chip("Cultural entities",
                         m.get("cultural_entities", 0), "#cfe0ff"),
    ]
    cap_notes: list[str] = []
    if not cap.get("idiom_matcher"):
        cap_notes.append("idiomatch unavailable")
    if not cap.get("metaphor_model"):
        cap_notes.append(
            "metaphor model (lwachowiak/Metaphor-Detection-XLMR) not cached"
        )
    if not cap.get("indian_entity_lex"):
        cap_notes.append(
            "Bhasha-Wiki-Indic entity lexicon not built "
            "(run `python -m dashboard.utils.figurative "
            "--build-indian-entities`)"
        )
    cap_html = ""
    if cap_notes:
        cap_html = ('<div style="font-size:11px; color:#a05a00; '
                    'margin:4px 0 0 0;">⚠ '
                    + "; ".join(escape(c) for c in cap_notes) + '</div>')

    fig_panel_html = (
        '<div style="margin:6px 0 14px 0; padding:8px 12px; '
        'background:#fff; border:1px solid #d0d7de; border-radius:8px;">'
        '<div style="font-size:11px; color:#6e7681; letter-spacing:.5px; '
        'text-transform:uppercase; margin-bottom:6px;">'
        'Figurative language &amp; cultural entities'
        '</div>'
        + "".join(fig_chips)
        + cap_html
        + '</div>'
    )

    body_html = (
        fig_panel_html +
        '<h4 style="margin:14px 0 4px 0;">Sentences '
        '<span style="color:#888; font-weight:400;">'
        '— shaded linearly from brown (abstract) to teal (concrete)</span></h4>'
        '<div style="font-size:12px; color:#777; margin-bottom:6px;">'
        'Sentence background = concreteness (1.0 → 5.0).  '
        'Inline highlights mark similes (yellow dashed), idioms '
        '(orange solid), metaphors (pink) and Indian cultural entities '
        '(blue dotted).'
        '</div>'
        + sentences_html +
        '<h4 style="margin:18px 0 4px 0;">Concept timeline '
        '<span style="color:#888; font-weight:400;">'
        '— each sentence shows what it introduces vs. revisits</span></h4>'
        + sparkline_html
        + timeline_html
    )

    legend = render_legend([
        (f"background:linear-gradient(to right, {_ABSTRACT_BG}, "
         f"{lerp(_ABSTRACT_BG, _CONCRETE_BG, 0.5)}, {_CONCRETE_BG}); "
         f"width:60px;",
         "Concreteness", "linear: 1.0 abstract → 5.0 concrete"),
        (_FIG_CSS["simile"],
         "Simile", "like X / as ADJ as"),
        (_FIG_CSS["idiom"],
         "Idiom", "idiomatch · SLIDE inventory"),
        (_FIG_CSS["metaphor"],
         "Metaphor", "XLM-R VUA token-level"),
        (_FIG_CSS["cultural"],
         "Cultural entity", "Bhasha-Wiki-Indic"),
        ("background:#2c9e63; color:#fff;", "New concept",
         "first introduction in the passage"),
        ("background:#fff; color:#3b5998; border:1px solid #3b5998;",
         "Revisited", "concept returns from an earlier sentence"),
    ])
    metrics_html = render_metrics({
        "Sentences": (m["sentences"], "Total sentences in the passage."),
        "Mean concreteness": (m["mean_concreteness"],
            "Brysbaert concreteness norm (1.0 = fully abstract → 5.0 = "
            "fully concrete) averaged over content words."),
        "Min concreteness": (m["min_concreteness"],
            "Most-abstract sentence's mean Brysbaert score — flags "
            "abstract bottlenecks."),
        "Similes": (m["similes"],
            "Direct comparisons matched on patterns 'like X' / "
            "'as ADJ as' / 'resembles'."),
        "Idioms": (m["idioms"],
            "Phrasal idioms matched by idiomatch against the SLIDE "
            "inventory (4961 patterns)."),
        "Metaphors": (m["metaphors"],
            "Token-level metaphor predictions from the XLM-R VUA model "
            "(0 if the model isn't cached locally)."),
        "Cultural entities": (m["cultural_entities"],
            "NER spans whose canonical form appears in the Bhasha-Wiki-"
            "Indic Indian-entity lexicon (cultural references requiring "
            "background knowledge)."),
        "Distinct concepts": (m["concepts"],
            "Unique noun-phrase heads encountered across the passage."),
    })

    return render_page(
        "Dimension 9 — Semantics and Pragmatics",
        legend,
        metrics_html,
        body_html,
    )
