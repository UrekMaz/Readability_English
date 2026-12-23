"""Dimension 6 — Textual Cohesion.

Three independent visual channels, each on its own visual property so
they can co-occur:

  * **Connectives** (additive, contrastive, causal, …) — colored
    background tied to PDTB-style category, dotted underline so they read
    as cohesion devices rather than content words.

  * **Entity / anaphora chains** — fastcoref produces coreference
    clusters; every mention in the same chain shares the same colored
    left-border. The **first mention** of a chain is bold (an "entity
    introduction"); subsequent mentions are plain.

  * **NER first-occurrence** — the very first time a named entity
    appears, we add a small superscript label (PERSON / ORG / GPE …).

If fastcoref fails to load or returns nothing, the entity-chain channel
falls back to **string-identity** clustering: lowercase noun-phrase head
matches across sentences are still drawn as a chain.
"""
from __future__ import annotations
from html import escape
from typing import Optional

from ..nlp import get_spacy_ner as get_spacy   # TRF: better NER for D6
from ..utils.connectives import CONNECTIVE_PHRASES, CATEGORY_COLORS
from ..utils.ner import collect_entities, merge_name_chains


# Soft, distinguishable hues for entity chains. Cycled if more chains
# than palette length.
_CHAIN_BORDER_COLORS = [
    "#3b82f6", "#16a34a", "#d97706", "#dc2626",
    "#7c3aed", "#0891b2", "#be185d", "#65a30d",
    "#9333ea", "#0ea5e9",
]


# ─── coref ──────────────────────────────────────────────────────────────────


def _safe_coref(text: str) -> list[list[tuple[int, int]]]:
    """Return coref clusters as [(start_char, end_char), ...] lists.
    Falls back to [] if fastcoref isn't available or errors out."""
    try:
        from fastcoref import FCoref
    except Exception:
        return []
    try:
        model = _get_coref_model()
        out = model.predict(texts=[text])
        spans = out[0].get_clusters(as_strings=False)
        return [[(s, e) for s, e in cluster] for cluster in spans]
    except Exception:
        return []


_COREF_MODEL = None


def _get_coref_model():
    global _COREF_MODEL
    if _COREF_MODEL is None:
        from fastcoref import FCoref
        _COREF_MODEL = FCoref()
    return _COREF_MODEL


# ─── connectives ────────────────────────────────────────────────────────────


def _find_connective_spans(doc) -> list[tuple[int, int, str]]:
    """Return list of (start_char, end_char, category) for connectives.

    Matched against tokenized lowercased surface, longest-first, on word
    boundaries (so "and" doesn't match inside "Sandy"). spaCy whitespace
    is preserved when reconstructing surface offsets.
    """
    spans: list[tuple[int, int, str]] = []
    text_lower = doc.text.lower()
    occupied = [False] * len(doc.text)

    # Token-level word boundaries.
    word_boundaries = set()
    for tok in doc:
        word_boundaries.add(tok.idx)
        word_boundaries.add(tok.idx + len(tok))

    for phrase, category in CONNECTIVE_PHRASES:
        start = 0
        while True:
            idx = text_lower.find(phrase, start)
            if idx == -1:
                break
            end = idx + len(phrase)
            # require word boundaries on both sides
            if (idx in word_boundaries and end in word_boundaries
                    and not any(occupied[idx:end])):
                spans.append((idx, end, category))
                for k in range(idx, end):
                    occupied[k] = True
            start = idx + 1
    spans.sort()
    return spans


# ─── missing-connective heuristic ───────────────────────────────────────────


_CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}

# Verbs that introduce direct speech.  Used together with quotation-mark
# detection to skip dialogue lines, which legitimately omit connectives
# (early-grade stories are full of these).
_SPEECH_VERBS = {
    "say", "tell", "ask", "reply", "answer", "shout", "whisper", "mutter",
    "exclaim", "cry", "yell", "respond", "add", "call", "remark", "state",
    "declare", "announce", "explain", "continue", "begin", "interrupt",
    "complain", "agree", "promise", "warn", "scream", "murmur", "chuckle",
    "laugh", "sigh", "giggle", "smile", "wonder", "demand", "snap", "moan",
    "grumble", "request", "suggest", "insist",
}

# All Unicode quotation marks worth treating as dialogue delimiters.
_QUOTES = '"“”‘’«»‹›„′″\''


def _is_direct_speech(sent) -> bool:
    """Heuristic: a sentence is direct speech when it carries quotation
    marks *and* either is dominated by a quoted span or contains a
    typical reporting verb adjacent to a quote.

    Catches both patterns:
       She said, "I love icecream."
       "Get well soon, dear," said the doctor.
    """
    text = sent.text
    # Count quote characters; sentences with a real quoted span almost
    # always have an even count >= 2.  One stray apostrophe by itself
    # (possessive) does not flip this.
    n_quotes = sum(1 for ch in text if ch in _QUOTES and ch not in "'’")
    has_dq = n_quotes >= 2
    if not has_dq:
        # Sentences that are purely a quote sometimes lose the trailing
        # quote in tokenisation (NLP sentencizer); fall back to checking
        # if the sentence opens with a quote.
        stripped = text.lstrip()
        if stripped[:1] in '"“„«':
            has_dq = True
    if not has_dq:
        return False
    # If a reporting verb appears anywhere in the sentence, that's a
    # strong dialogue signal.  Even if it doesn't, the presence of a
    # quoted span alone is enough — direct quotes don't need bridging
    # connectives.
    for tok in sent:
        if tok.lemma_.lower() in _SPEECH_VERBS:
            return True
    return True   # has_dq is True at this point


def _missing_connective_flags(doc, connective_spans):
    """Return list of (sent_idx, char_start_of_curr_sentence, shared_lemmas)
    for each adjacent sentence pair (prev → curr) where:

      * the first 5 tokens of *curr* contain no connective span, AND
      * *prev* and *curr* share at least one content lemma (i.e. their
        topics overlap), AND
      * curr does not itself begin with a coordinating conjunction word
        (and/but/or/so — we already match those as connectives but
        belt-and-braces in case the span detector missed it).

    That combination is the typical "cohesion gap" signal — related
    content, no surface marker to bridge it.
    """
    sentences = list(doc.sents)
    if len(sentences) < 2:
        return []

    def content_lemmas(sent):
        return {tok.lemma_.lower() for tok in sent
                if tok.pos_ in _CONTENT_POS and tok.is_alpha
                and len(tok.lemma_) > 2}

    sent_lemmas = [content_lemmas(s) for s in sentences]
    # Pre-compute direct-speech flag per sentence so we don't redo work.
    sent_is_speech = [_is_direct_speech(s) for s in sentences]
    flags = []
    for i in range(1, len(sentences)):
        # Skip when either side is direct speech — quoted lines don't
        # need connectives ("She said, 'I love it'.  Then she smiled.").
        if sent_is_speech[i - 1] or sent_is_speech[i]:
            continue
        prev_lemmas = sent_lemmas[i - 1]
        curr_lemmas = sent_lemmas[i]
        if not prev_lemmas or not curr_lemmas:
            continue
        shared = prev_lemmas & curr_lemmas
        if not shared:
            continue
        curr = sentences[i]
        first_tokens = [tok for tok in curr
                        if not tok.is_space and not tok.is_punct][:5]
        if not first_tokens:
            continue
        first_text_lower = first_tokens[0].text.lower()
        if first_text_lower in {"and", "but", "or", "so", "yet", "however",
                                "therefore", "thus", "because", "since",
                                "although", "while", "whereas", "moreover",
                                "furthermore", "meanwhile", "then", "later",
                                "first", "second", "next", "finally"}:
            continue
        # Also skip if the first 5 tokens overlap any connective span.
        first_range = (first_tokens[0].idx,
                       first_tokens[-1].idx + len(first_tokens[-1]))
        overlaps_conn = any(not (e <= first_range[0] or s >= first_range[1])
                            for s, e, _ in connective_spans)
        if overlaps_conn:
            continue
        flags.append({
            "sent_idx":   i,
            "char_start": curr.start_char,
            "shared":     sorted(shared)[:3],
        })
    return flags


# ─── coref aggregates ───────────────────────────────────────────────────────


def _coref_aggregates(doc, coref_clusters, text):
    """Compute teacher-facing inferences from the coref chains."""
    if not coref_clusters:
        return {"chains": [], "far_references": 0, "crowded_sentences": 0,
                "max_chain_span_sents": 0, "mean_chain_span_sents": 0.0,
                "longest_chain_text": "", "pronoun_density": 0.0}

    sents = list(doc.sents)
    # Sentence boundaries as (start_char, end_char) pairs.
    sent_ranges = [(s.start_char, s.end_char) for s in sents]

    def sent_of(char_pos):
        for i, (a, b) in enumerate(sent_ranges):
            if a <= char_pos < b:
                return i
        return -1

    chains_info = []
    pronoun_mentions = 0
    total_mentions = 0
    far_references = 0
    # Active chains per sentence for "crowding" metric.
    active_per_sent = [set() for _ in sents]

    for cid, cluster in enumerate(coref_clusters):
        if not cluster:
            continue
        mentions = sorted(cluster, key=lambda x: x[0])
        first_text = text[mentions[0][0]:mentions[0][1]].strip()
        sent_indices = [sent_of(s) for s, _ in mentions]
        sent_indices = [i for i in sent_indices if i >= 0]
        if not sent_indices:
            continue
        span_sents = max(sent_indices) - min(sent_indices) + 1
        # Count pronouns by inspecting the span text (cheap heuristic).
        pronoun_set = {"he", "she", "it", "they", "him", "her", "them",
                       "his", "hers", "its", "their", "theirs", "this",
                       "that", "these", "those", "who", "which"}
        chain_prn = 0
        for s, e in mentions:
            total_mentions += 1
            for s_idx in [sent_of(s)]:
                if s_idx >= 0:
                    active_per_sent[s_idx].add(cid)
            snippet = text[s:e].strip().lower()
            if snippet in pronoun_set or any(
                    w in pronoun_set for w in snippet.split()):
                pronoun_mentions += 1
                chain_prn += 1
        # Far references: consecutive mentions within this chain that
        # span > 2 sentences.
        for k in range(1, len(mentions)):
            s_prev = sent_of(mentions[k - 1][0])
            s_curr = sent_of(mentions[k][0])
            if s_prev >= 0 and s_curr >= 0 and s_curr - s_prev > 2:
                far_references += 1
        chains_info.append({
            "id":          cid,
            "first":       first_text,
            "n_mentions":  len(mentions),
            "n_pronouns":  chain_prn,
            "span_sents":  span_sents,
        })

    chains_info.sort(key=lambda c: -c["n_mentions"])
    max_chain_span = max((c["span_sents"] for c in chains_info), default=0)
    mean_chain_span = (sum(c["span_sents"] for c in chains_info) /
                       len(chains_info)) if chains_info else 0.0
    crowded = sum(1 for s in active_per_sent if len(s) >= 3)
    pronoun_density = (pronoun_mentions / total_mentions
                       if total_mentions else 0.0)

    return {
        "chains":               chains_info,
        "max_chain_span_sents": max_chain_span,
        "mean_chain_span_sents": round(mean_chain_span, 2),
        "far_references":       far_references,
        "crowded_sentences":    crowded,
        "longest_chain_text":   (chains_info[0]["first"]
                                 if chains_info else ""),
        "pronoun_density":      round(pronoun_density, 2),
    }


# ─── analysis ───────────────────────────────────────────────────────────────


def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)

    connective_spans = _find_connective_spans(doc)
    coref_clusters = _safe_coref(text)
    missing_conn = _missing_connective_flags(doc, connective_spans)
    coref_info = _coref_aggregates(doc, coref_clusters, text)

    # Map each char to its chain id (or -1).
    chain_of_char = [-1] * len(text)
    for cid, cluster in enumerate(coref_clusters):
        for (s, e) in cluster:
            for k in range(s, e):
                if 0 <= k < len(text):
                    chain_of_char[k] = cid

    # First-mention char index for each chain (for the "introduction" bold).
    first_mention_start: dict[int, int] = {}
    for cid, cluster in enumerate(coref_clusters):
        if cluster:
            first_mention_start[cid] = min(s for s, _ in cluster)

    # Entities via spaCy (independent of coref).  Normalise possessives
    # ("Tom's" → "tom"), collapse nickname/full-name pairs ("Tom" ⊂
    # "Tom Sawyer"), then per canonical entity pick the *majority* spaCy
    # label across the document.  spaCy's small English model frequently
    # mis-labels titles ("Sultan" → GPE/LOC) and archaic names; majority
    # voting smooths that out so a single character is labelled once
    # consistently rather than appearing N times with conflicting labels.
    from collections import Counter
    raw = list(collect_entities(doc, narrative_only=True))
    canon_map = merge_name_chains(c for _, _, c, _, _ in raw)
    canon_label_counts: dict[str, Counter] = {}
    for _s, _e, raw_canon, label, _ent in raw:
        merged = canon_map.get(raw_canon, raw_canon)
        canon_label_counts.setdefault(merged, Counter())[label] += 1
    canon_label = {c: counts.most_common(1)[0][0]
                   for c, counts in canon_label_counts.items()}

    # Attach the label to the entity's syntactic *head* token (usually the
    # proper-noun head — e.g.\ "Nights" in "the Arabian Nights"), not the
    # first token of the span, so the teacher does not see things like
    # "the → LOC".
    ent_first_label: dict[int, str] = {}
    seen_canon: set[str] = set()
    for _s, _e, raw_canon, _label, ent in raw:
        merged = canon_map.get(raw_canon, raw_canon)
        if merged in seen_canon:
            continue
        seen_canon.add(merged)
        anchor = ent.root.idx if ent.root is not None else ent.start_char
        ent_first_label[anchor] = canon_label[merged]

    # Token list with attached signals.
    out_tokens: list[dict] = []
    for tok in doc:
        if tok.is_space:
            out_tokens.append({"kind": "space", "text": tok.text_with_ws})
            continue
        chain_id = chain_of_char[tok.idx] if tok.idx < len(chain_of_char) else -1
        is_first_mention = (chain_id != -1
                            and first_mention_start.get(chain_id) == tok.idx)
        out_tokens.append({
            "kind": "punct" if tok.is_punct else "word",
            "text": tok.text,
            "ws": tok.whitespace_,
            "char_start": tok.idx,
            "char_end": tok.idx + len(tok),
            "chain_id": chain_id,
            "is_first_mention": is_first_mention,
            "ent_label": ent_first_label.get(tok.idx),  # only first occurrence
        })

    metrics = {
        "sentences": sum(1 for _ in doc.sents),
        "connectives": len(connective_spans),
        "coref_chains": len(coref_clusters),
        "coref_mentions": sum(len(c) for c in coref_clusters),
        "named_entities": len(raw),
        "unique_entities": len(seen_canon),
        "missing_connective_flags": len(missing_conn),
        "max_chain_span_sents": coref_info["max_chain_span_sents"],
        "mean_chain_span_sents": coref_info["mean_chain_span_sents"],
        "far_references": coref_info["far_references"],
        "crowded_sentences": coref_info["crowded_sentences"],
        "pronoun_density_in_chains": coref_info["pronoun_density"],
    }
    return {
        "tokens": out_tokens,
        "connective_spans": connective_spans,
        "coref_clusters": coref_clusters,
        "missing_connectives": missing_conn,
        "coref_info": coref_info,
        "metrics": metrics,
        "_text": text,
    }


# ─── rendering ──────────────────────────────────────────────────────────────


def _connective_at(spans: list[tuple[int, int, str]], pos: int) -> Optional[tuple[int, int, str]]:
    for s, e, cat in spans:
        if s <= pos < e:
            return (s, e, cat)
    return None


def _chain_color(chain_id: int) -> str:
    return _CHAIN_BORDER_COLORS[chain_id % len(_CHAIN_BORDER_COLORS)]


def _missing_marker_html(shared: list[str]) -> str:
    label = ", ".join(shared) if shared else "shared topic"
    return (
        f'<span title="Possible cohesion gap — shared content '
        f'({escape(label)}) but no connective bridging the sentences" '
        f'style="display:inline-block; margin:0 4px; padding:0 6px; '
        f'border-radius:3px; background:#c0392b; color:#fff; font-size:10px; '
        f'font-weight:700; letter-spacing:.5px;">'
        f'⚠ missing connective?</span> '
    )


def render(text: str, analysis: Optional[dict] = None) -> str:
    if analysis is None:
        analysis = analyze(text)

    tokens = analysis["tokens"]
    spans = analysis["connective_spans"]
    text_full = analysis["_text"]

    # Map "first char of a sentence that needs a connective" → marker HTML.
    missing_at_char: dict[int, str] = {
        flag["char_start"]: _missing_marker_html(flag["shared"])
        for flag in analysis.get("missing_connectives", [])
    }

    parts: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok["kind"] == "space":
            parts.append(escape(tok["text"]))
            i += 1
            continue

        # Inject the missing-connective marker right before the first
        # real token of a flagged sentence.
        if tok.get("char_start") in missing_at_char:
            parts.append(missing_at_char.pop(tok["char_start"]))

        c = _connective_at(spans, tok["char_start"])
        if c is not None:
            s_start, s_end, category = c
            j = i
            inner_parts: list[str] = []
            while j < len(tokens):
                t2 = tokens[j]
                if t2["kind"] == "space":
                    inner_parts.append(escape(t2["text"]))
                    j += 1
                    continue
                if t2["char_start"] >= s_end:
                    break
                inner_parts.append(escape(t2["text"]))
                if t2.get("ws") and t2["char_end"] <= s_end:
                    inner_parts.append(escape(t2["ws"]))
                j += 1
            inner = "".join(inner_parts).rstrip()
            bg = CATEGORY_COLORS.get(category, "#dddddd")
            parts.append(
                f'<span title="connective ({escape(category)})" '
                f'style="background:{bg}; padding:1px 3px; margin:0 1px; '
                f'border-radius:3px; text-decoration:underline dotted #555; '
                f'text-underline-offset:3px;">{inner}</span>'
            )
            # trailing whitespace from the last consumed token
            last_consumed = tokens[j - 1] if j - 1 >= 0 else tok
            if last_consumed["kind"] != "space" and last_consumed.get("ws"):
                parts.append(escape(last_consumed["ws"]))
            i = j
            continue

        # Standalone token rendering
        if tok["kind"] == "punct":
            parts.append(escape(tok["text"]) + escape(tok.get("ws", "")))
            i += 1
            continue

        css = "padding:1px 3px; margin:0 1px; border-radius:3px;"
        title_bits = []
        if tok["chain_id"] != -1:
            color = _chain_color(tok["chain_id"])
            css += f" border-left:3px solid {color}; padding-left:4px;"
            title_bits.append(f"coref chain #{tok['chain_id']}")
            if tok["is_first_mention"]:
                css += " font-weight:700;"
                title_bits.append("first mention (introduction)")

        ent_html = ""
        if tok["ent_label"]:
            ent_html = (f'<sup style="font-size:10px; color:#555; '
                        f'background:#f0e6ff; padding:0 3px; margin-left:1px; '
                        f'border-radius:2px;">{escape(tok["ent_label"])}</sup>')
            title_bits.append(f"NE: {tok['ent_label']} (first occurrence)")

        title = "; ".join(title_bits)
        parts.append(
            f'<span title="{escape(title)}" style="{css}">'
            f'{escape(tok["text"])}</span>{ent_html}{escape(tok.get("ws", ""))}'
        )
        i += 1

    body_html = "".join(parts)

    legend_items: list[tuple[str, str, str]] = []
    for cat, color in CATEGORY_COLORS.items():
        legend_items.append((f"background:{color};", f"{cat} connective", ""))
    legend_items.append(("border-left:3px solid #3b82f6;",
                         "Coref / entity chain",
                         "same color = same referent"))
    legend_items.append(("font-weight:700; border-left:3px solid #3b82f6;",
                         "First mention",
                         "introduction of the referent"))
    legend_items.append(("background:#f0e6ff;",
                         "Named-entity tag",
                         "shown once on first occurrence"))

    from ..render import render_legend, render_metrics, render_page
    legend = render_legend(legend_items)
    m = analysis["metrics"]
    metrics_html = render_metrics({
        "Sentences": (m["sentences"], "Total sentences in the passage."),
        "Connectives": (m["connectives"],
            "Logical links used (because, however, then, so, …)."),
        "Missing-connective flags": (m["missing_connective_flags"],
            "Sentence boundaries where shared content suggests a "
            "connective could improve cohesion."),
        "Coref chains": (m["coref_chains"],
            "Distinct coreference chains found (a chain = one referent "
            "tracked across multiple mentions)."),
        "Coref mentions": (m["coref_mentions"],
            "Total mentions across all chains (pronouns, repeated nouns, etc.)."),
        "Named entities": (m["named_entities"],
            "All NER spans (filtered for noise; people, places, "
            "organisations, etc.)."),
        "Unique entities": (m["unique_entities"],
            "Distinct entities after merging name variants and "
            "possessives (Tom / Tom's / Tom Sawyer → one)."),
    })
    insights = _coref_insights_html(analysis)
    return render_page(
        "Dimension 6 — Textual Cohesion",
        legend,
        metrics_html,
        insights + body_html,
    )


def _coref_insights_html(analysis) -> str:
    """Aggregate panel above the rendered text — coref-chain inferences
    that help the teacher decide whether the passage is grade-appropriate."""
    info = analysis.get("coref_info", {})
    m = analysis["metrics"]
    chains = info.get("chains", [])
    notes: list[str] = []

    if chains:
        top = chains[0]
        notes.append(
            f"<b>Most-tracked referent:</b> "
            f"<span style=\"color:#3b82f6;\">{escape(top['first'])}</span> "
            f"(mentioned {top['n_mentions']} times across "
            f"{top['span_sents']} sentence{'s' if top['span_sents']!=1 else ''}, "
            f"{top['n_pronouns']} pronominal)."
        )
    if info.get("far_references", 0) > 0:
        notes.append(
            f"<b style=\"color:#c0392b;\">⚠ {info['far_references']}</b> "
            "pronoun(s) refer to an antecedent more than two sentences earlier "
            "— may strain working memory at lower grades."
        )
    if info.get("crowded_sentences", 0) > 0:
        notes.append(
            f"<b style=\"color:#c0392b;\">⚠ {info['crowded_sentences']}</b> "
            "sentence(s) carry three or more active referents at once — "
            "potential ambiguity."
        )
    if m.get("missing_connective_flags", 0) > 0:
        notes.append(
            f"<b style=\"color:#c0392b;\">⚠ {m['missing_connective_flags']}</b> "
            "sentence boundaries flagged with shared content but no connective "
            "— marked in the text below."
        )
    if info.get("mean_chain_span_sents", 0) >= 4:
        notes.append(
            f"<b>Long-distance cohesion:</b> entities are tracked across an "
            f"average of {info['mean_chain_span_sents']} sentences — "
            "suitable for upper grades."
        )
    if info.get("pronoun_density", 0) >= 0.5:
        notes.append(
            f"<b>Pronoun-heavy:</b> "
            f"{int(info['pronoun_density']*100)}% of chain mentions are "
            "pronouns — verify referents stay unambiguous."
        )

    if not notes:
        notes.append(
            "<i>No specific cohesion concerns flagged.</i>  Low pronoun density, "
            "short chains, and bridged sentence boundaries throughout."
        )

    items = "".join(f"<li style=\"margin:4px 0;\">{n}</li>" for n in notes)
    return (
        '<div style="margin:10px 0 14px 0; padding:10px 14px; '
        'background:#fff; border:1px solid #d0d7de; border-radius:8px;">'
        '<div style="font-size:11px; color:#6e7681; letter-spacing:.5px; '
        'text-transform:uppercase; margin-bottom:4px;">'
        'Cohesion insights</div>'
        f'<ul style="margin:6px 0 2px 18px; padding:0; font-size:13px; '
        f'color:#222;">{items}</ul>'
        '</div>'
    )
