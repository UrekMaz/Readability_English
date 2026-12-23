"""Dimension 3 — Lexical Sophistication.

Per word we surface three independent channels:

  1. **CEFR level** (cefrpy, lemma+POS)   A1 → C2.
  2. **Difficult Words** — Age-of-Acquisition shading (Kuperman 2012 +
     Brysbaert 2017 norms, normalised 0–1).  Words with AoA **above** the
     threshold are shaded; sliding the threshold right shows only the
     hardest words, sliding left reveals more.  Function words ("a",
     "the", "because") are learned early (AoA ≈ 0.05–0.20) and never
     flagged at typical thresholds.
  3. **Vocabulary band** Oxford 3000 / 5000 / off-list.

The web frontend lets the teacher *toggle* which CEFR level(s) and which
band(s) to highlight, instead of firing all colours at once.  We expose
the raw per-token labels in the analyze() output and provide three
``view modes`` for the rendered HTML:

    view="cefr"             (default) — colour by CEFR with chip toggles
    view="difficult_words"            — AoA shading, hard words above threshold
    view="band"                       — Oxford 3000 / 5000 / off-list bands

Named entities (spaCy NER) are always shown bold-italic, since they
aren't on any of the three scales.
"""
from __future__ import annotations
from html import escape
from statistics import mean
from typing import Optional

from ..nlp import get_spacy_ner as get_spacy   # TRF: cleaner entity skip + POS for CEFR
from ..nlp import get_cefr_analyzer
from ..utils.wordlists import get_oxford_vocab, in_dale_chall_3000
from ..utils.color import lerp
from ..utils.indic_lexicon import is_indic_word
from ..utils.aoa_norms import aoa_for_word, availability as aoa_availability
from ..render import render_legend, render_metrics, render_page


# Dale-Chall view palette: easy words → soft green; off-Dale-Chall → red.
BAND_DC_EASY = "#d6f5d6"
BAND_DC_OFF  = "#ffd6d6"


# ─── palettes ───────────────────────────────────────────────────────────────

CEFR_COLORS = {
    "A1": "#d6f5d6",
    "A2": "#eaf6cf",
    "B1": "#fff5cc",
    "B2": "#ffe2c2",
    "C1": "#f7d0d0",
    "C2": "#ecbfd6",
}
NO_CEFR_BG = "#ffd6d6"
NER_BG = "#ece1ff"

# Oxford-band single-tone backgrounds (band view).
BAND_3000 = "#d6f5d6"
BAND_5000 = "#fff5cc"
BAND_OFF  = "#ffd6d6"

# Difficult-words continuous gradient: easy → light, hard → dark.
_DIFF_LIGHT = "#f1f5fc"
_DIFF_DARK  = "#7a4fa5"

# Default AoA highlight threshold (normalised 0–1 scale where 0 = learned
# at age ~3 and 1 = learned at age ~15+).
# Words with normalised AoA ABOVE this value are flagged as difficult.
# 0.45 ≈ age 8.4 in Kuperman norms — a reasonable mid-point for grades 3-5.
# Sliding right → higher threshold → only hardest words flagged.
# Sliding left → lower threshold → more words flagged.
DIFFICULT_WORDS_THRESHOLD = 0.45

def _resolve_threshold(target_grade: object,
                       explicit: object) -> float:
    """Return the AoA threshold for this render (0–1 normalised scale).

    Order of precedence:
      1. ``explicit`` — caller passes a number directly (test paths).
      2. ``dashboard.web.ui_config.resolve_aoa_threshold(target_grade)`` if available.
      3. ``DIFFICULT_WORDS_THRESHOLD`` module default.
    """
    if isinstance(explicit, (int, float)):
        return float(explicit)
    try:
        from ..web.ui_config import resolve_aoa_threshold
        return float(resolve_aoa_threshold(target_grade))
    except Exception:
        return float(DIFFICULT_WORDS_THRESHOLD)


# Which OntoNotes-5 entity labels actually count as "named entities"
# for the lexical-panel overlay.  spaCy's transformer (en_core_web_trf)
# reports the full schema — including DATE / TIME / CARDINAL / ORDINAL
# / QUANTITY / MONEY / PERCENT — but those temporal and numeric spans
# are not what a teacher means by "skip this from the vocab heuristic":
# expressions like ``many decades``, ``One spring``, ``twelve-year-old``,
# ``every afternoon``, ``That evening`` end up bold-italic in the panel
# and visually drown out the real proper-noun signal (Nandpur, Priya).
# We restrict the overlay to true name categories and let temporal /
# numeric tokens flow through the regular AoA / Dale-Chall / CEFR
# pipeline.
NER_DISPLAY_LABELS = frozenset({
    "PERSON", "GPE", "LOC", "ORG", "NORP", "FAC",
    "EVENT", "WORK_OF_ART", "PRODUCT", "LANGUAGE", "LAW",
})


# ─── Difficult-word lookup (AoA) ─────────────────────────────────────────────
#
# Per-word difficulty uses Age-of-Acquisition norms (Kuperman 2012 +
# Brysbaert 2017), normalised to [0, 1].  AoA is the right metric here
# because function words ("a", "the", "because") are learned at age 3-4
# (AoA ≈ 0.05–0.20) and are NEVER flagged at typical thresholds, while
# genuinely difficult content words ("enterprise", "crucial",
# "contractor") sit at 0.55–0.80 and are cleanly highlighted.
# Concreteness, by contrast, is low for ALL abstract words including
# function words, causing them to be flagged as "difficult" incorrectly.

from functools import lru_cache


@lru_cache(maxsize=1)
def _wordfreq_zipf():
    try:
        from wordfreq import zipf_frequency
        return zipf_frequency
    except Exception:
        return None


def _aoa_score(lemma: str, surface: str) -> Optional[tuple[float, str]]:
    """Return ``(normalised AoA in [0,1], source_label)`` or ``None``.

    Indic-context words are excluded (they'd be mis-scored by US/UK norms).
    Falls back to a Zipf-based proxy for words absent from both tables.
    """
    hit = aoa_for_word(lemma, surface)
    if hit is not None:
        return hit
    zipf = _wordfreq_zipf()
    if zipf is None:
        return None
    z = zipf((lemma or "").lower(), "en") or zipf((surface or "").lower(), "en") or 0.0
    norm = max(0.0, min(1.0, 1.0 - (z / 7.0)))
    return norm, f"Zipf ≈ {z:.1f} (frequency-based proxy)"


# ─── synonym lookup ─────────────────────────────────────────────────────────
#
# We no longer pre-compute synonyms.  Instead each content-word span is
# tagged with `data-syn-lookup="1"` plus the lemma + spaCy POS; the popup
# JS hits the Datamuse API on click (cached client-side) and renders the
# results inline.  This keeps `analyze()` fast and removes the WordNet /
# NLTK dependency from the hot path.


# spaCy fine-grained POS → Datamuse POS filter (n / v / adj / adv).
# Function words / DET / AUX / etc. don't get a lookup at all.
_DM_POS_MAP = {
    "NN": "n", "NNS": "n", "NNP": "n", "NNPS": "n",
    "VB": "v", "VBD": "v", "VBG": "v", "VBN": "v", "VBP": "v", "VBZ": "v",
    "JJ": "adj", "JJR": "adj", "JJS": "adj",
    "RB": "adv", "RBR": "adv", "RBS": "adv",
}


# ─── analysis ───────────────────────────────────────────────────────────────


def analyze(text: str) -> dict:
    nlp = get_spacy()
    oxf = get_oxford_vocab()
    cefr = get_cefr_analyzer()

    doc = nlp(text)
    # Only true-name labels participate in the overlay; see
    # NER_DISPLAY_LABELS above for the rationale.  Temporal and numeric
    # spans flow through as regular tokens.
    ent_token_ids = {
        t.i: ent.label_
        for ent in doc.ents
        if ent.label_ in NER_DISPLAY_LABELS
        for t in ent
    }
    # Sentence text for each token index (used by Lesk WSD in the synonym
    # popup — the sentence is passed as context to /api/synonyms).
    sent_text: dict[int, str] = {}
    try:
        for sent in doc.sents:
            s = sent.text.strip()
            for tok in sent:
                sent_text[tok.i] = s
    except Exception:
        pass  # sentence boundaries not available — Lesk will skip context

    tokens: list[dict] = []
    counts = {
        "total_words": 0,
        "named_entities": 0,
        "in_oxford_3000": 0,
        "in_oxford_5000": 0,
        "off_oxford_5000": 0,
        "in_dale_chall_3000": 0,
        "off_dale_chall_3000": 0,
        "no_cefr": 0,
        "cefr_hits": 0,
        "aoa_hits": 0,
    }
    cefr_dist = {l: 0 for l in CEFR_COLORS}
    aoa_values: list[float] = []

    for tok in doc:
        if tok.is_space:
            tokens.append({"kind": "space", "text": tok.text_with_ws})
            continue
        if not tok.is_alpha:
            tokens.append({"kind": "punct", "text": tok.text, "ws": tok.whitespace_})
            continue

        counts["total_words"] += 1
        ent_label = ent_token_ids.get(tok.i)
        is_entity = ent_label is not None

        in_3000 = oxf.in_3000(tok.lemma_) or oxf.in_3000(tok.text)
        in_5000 = oxf.in_5000(tok.lemma_) or oxf.in_5000(tok.text)
        # Indic-context loanwords get a free pass on the "rare/unknown"
        # heuristics — Kuperman/Brysbaert norms were collected on US/UK
        # adults, so panchayat / banyan / mango etc. would otherwise be
        # flagged as late-acquired and off-Dale-Chall despite being
        # everyday vocabulary in Indian English.
        is_indic = (not ent_token_ids.get(tok.i)) and is_indic_word(
            tok.lemma_, tok.text
        )

        cefr_level: Optional[str] = None
        if not is_entity:
            pos = tok.tag_ or None
            try:
                lvl = cefr.get_word_pos_level_CEFR(tok.lemma_.lower(), pos) if pos else None
                if lvl is None and pos:
                    lvl = cefr.get_word_pos_level_CEFR(tok.text.lower(), pos)
                if lvl is None:
                    lvl = cefr.get_average_word_level_CEFR(tok.lemma_.lower())
                if lvl is None:
                    lvl = cefr.get_average_word_level_CEFR(tok.text.lower())
                cefr_level = str(lvl) if lvl is not None else None
                if cefr_level and cefr_level not in CEFR_COLORS:
                    cefr_level = cefr_level.split(".")[-1]
                    if cefr_level not in CEFR_COLORS:
                        cefr_level = None
            except Exception:
                cefr_level = None

        aoa: Optional[tuple] = None
        if not is_entity and not is_indic:
            aoa = _aoa_score(tok.lemma_, tok.text)
            if aoa is not None:
                aoa_values.append(aoa[0])
                counts["aoa_hits"] += 1

        if is_entity:
            counts["named_entities"] += 1
        else:
            if in_3000:  counts["in_oxford_3000"] += 1
            if in_5000:  counts["in_oxford_5000"] += 1
            if not in_5000: counts["off_oxford_5000"] += 1
            if cefr_level is None: counts["no_cefr"] += 1
            else:
                counts["cefr_hits"] += 1
                cefr_dist[cefr_level] += 1
            # in_dc_3000 is computed below — count it here using a local
            # variable so we don't need to re-lookup.  Indic-context
            # loanwords count as "in list" since they are familiar
            # vocabulary in Indian English even though the US-derived
            # Dale-Chall list doesn't include them.
            if (is_indic
                    or in_dale_chall_3000(tok.lemma_)
                    or in_dale_chall_3000(tok.text)):
                counts["in_dale_chall_3000"] += 1
            else:
                counts["off_dale_chall_3000"] += 1

        # Content-word marker: the popup JS uses this to decide whether
        # to issue a Datamuse synonym fetch on click.
        dm_pos = _DM_POS_MAP.get(tok.tag_ or "")
        has_syn_lookup = bool(dm_pos) and not is_entity

        from wordfreq import zipf_frequency
        self_zipf = (zipf_frequency(tok.lemma_.lower(), "en")
                     if tok.is_alpha else 0.0)

        in_dc_3000 = False
        if not is_entity:
            in_dc_3000 = (
                is_indic
                or in_dale_chall_3000(tok.lemma_)
                or in_dale_chall_3000(tok.text)
            )

        tokens.append({
            "kind": "word",
            "text": tok.text,
            "ws": tok.whitespace_,
            "lemma": tok.lemma_,
            "pos": tok.tag_,
            "dm_pos": dm_pos,
            "is_entity": is_entity,
            "ent_label": ent_label,
            "is_indic": is_indic,
            "in_oxford_3000": in_3000,
            "in_oxford_5000": in_5000,
            "in_dale_chall_3000": in_dc_3000,
            "cefr": cefr_level,
            "aoa_norm": aoa[0] if aoa is not None else None,
            "aoa_note": aoa[1] if aoa is not None else None,
            "zipf": round(float(self_zipf), 2),
            "has_syn_lookup": has_syn_lookup,
            # Containing sentence — passed as context for Lesk WSD.
            "sentence": sent_text.get(tok.i, ""),
        })

    non_ent = max(1, counts["total_words"] - counts["named_entities"])
    metrics = {
        **counts,
        "off_oxford_5000_pct": round(100 * counts["off_oxford_5000"] / non_ent, 1),
        "oxford_5000_coverage_pct": round(100 * counts["in_oxford_5000"] / non_ent, 1),
        "dale_chall_3000_coverage_pct": round(100 * counts["in_dale_chall_3000"] / non_ent, 1),
        "off_dale_chall_3000_pct": round(100 * counts["off_dale_chall_3000"] / non_ent, 1),
        "no_cefr_pct": round(100 * counts["no_cefr"] / non_ent, 1),
        "cefr_distribution": cefr_dist,
        "mean_aoa_norm": round(mean(aoa_values), 3) if aoa_values else None,
    }
    return {"tokens": tokens, "metrics": metrics}


# ─── rendering ──────────────────────────────────────────────────────────────


def _syn_attrs(tok: dict) -> str:
    """Return the data-attrs that the click-popup JS reads.  Emitted on
    all content words (NOUN/VERB/ADJ/ADV); the popup itself fetches
    synonyms lazily on click, passing the sentence as Lesk WSD context."""
    if not tok.get("has_syn_lookup") or tok.get("is_entity"):
        return ""
    # Sentence is passed as context to /api/synonyms for Lesk WSD.
    # Limit to 300 chars here to keep the HTML compact; the server also
    # trims to 300.
    ctx = escape((tok.get("sentence") or "")[:300])
    return (f' data-syn-lookup="1"'
            f' data-word="{escape(tok["text"])}"'
            f' data-lemma="{escape(tok.get("lemma", ""))}"'
            f' data-pos="{escape(tok.get("pos", ""))}"'
            f' data-dm-pos="{escape(tok.get("dm_pos", ""))}"'
            f' data-zipf="{tok.get("zipf", 0):.2f}"'
            f' data-context="{ctx}"')


_SYN_POPUP_CSS = (
    "position:absolute; z-index:9999; background:#fff; "
    "border:1px solid #999; border-radius:8px; padding:8px 10px; "
    "box-shadow:0 4px 12px rgba(0,0,0,0.12); font-size:12px; color:#222; "
    "max-width:280px; line-height:1.45;"
)

_SYN_POPUP_JS = """
<script>
(function() {
  const root = document.currentScript.parentElement;
  // One floating popup per dimension render.
  let popup = root.querySelector('.d3-syn-popup');
  if (!popup) {
    popup = document.createElement('div');
    popup.className = 'd3-syn-popup';
    popup.style.cssText = '__POPUP_CSS__';
    popup.style.display = 'none';
    root.appendChild(popup);
  }
  function close() { popup.style.display = 'none'; }
  function zipfHue(z) {
    // 5 = very common = green; 2 = rare = red.
    if (z >= 5)   return '#2c9e63';
    if (z >= 4)   return '#7c9c2c';
    if (z >= 3)   return '#d9a514';
    return '#c45c14';
  }
  // Tiny client-side cache so re-opening a word is instant.
  // Cache values: { synonyms: [...], lesk_used: bool, lesk_definition: str }
  const cache = (window.__d3SynCache = window.__d3SynCache || {});

  // Server-side WordNet + Lesk WSD lookup (see /api/synonyms in dashboard/web/app.py).
  // When `context` (the containing sentence) is provided, the server runs
  // NLTK Lesk to select the contextually appropriate WordNet synset before
  // pulling synonym candidates.
  function fetchSyns(word, dmPos, context) {
    // Cap context length for the cache key to avoid huge keys.
    const ctxKey = (context || '').slice(0, 60).replace(/\\s+/g, ' ');
    const key = (word + '|' + dmPos + '|' + ctxKey).toLowerCase();
    if (cache[key]) return Promise.resolve(cache[key]);
    return fetch('/api/synonyms', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ word: word, dm_pos: dmPos, max: 10,
                                context: context || '' }),
    })
      .then(r => r.ok ? r.json() : { synonyms: [] })
      .then(j => {
        const result = {
          synonyms:            (j && j.synonyms)            || [],
          lesk_used:           !!(j && j.lesk_used),
          lesk_definition:     (j && j.lesk_definition)     || '',
          primary_definition:  (j && j.primary_definition)  || '',
        };
        cache[key] = result;
        return result;
      })
      .catch(() => {
        const result = {
          synonyms: [], lesk_used: false,
          lesk_definition: '', primary_definition: '',
        };
        cache[key] = result;
        return result;
      });
  }

  function header(word, lemma, pos, zipf) {
    return '<div style="display:flex; justify-content:space-between; '
      + 'align-items:center; margin-bottom:6px; border-bottom:1px solid #eee; '
      + 'padding-bottom:4px;">'
      + '<b>' + word + '</b>'
      + '<span style="color:#888; font-size:11px;">'
      + (lemma && lemma !== word ? lemma + ' · ' : '')
      + pos + ' · Zipf ' + zipf + '</span></div>';
  }
  function rowsHtml(syns) {
    if (!syns.length) {
      return '<div style="color:#888; font-style:italic;">'
        + 'no synonyms found in WordNet</div>';
    }
    return syns.map(s => {
      const z = (typeof s.zipf === 'number') ? s.zipf : 0;
      const band = s.in_oxford_3000
        ? '<span style="background:#d6f5d6; padding:0 4px; border-radius:3px; font-size:10px; margin-right:4px;">3K</span>'
        : (s.in_oxford_5000
            ? '<span style="background:#fff5cc; padding:0 4px; border-radius:3px; font-size:10px; margin-right:4px;">5K</span>'
            : '');
      const indic = s.is_indic
        ? '<span style="background:#ece1ff; padding:0 4px; border-radius:3px; font-size:10px; margin-right:4px;" title="Indian-context (Bhasha-Wiki-Indic)">IN</span>'
        : '';
      return '<div style="display:flex; justify-content:space-between; gap:10px; '
        + 'padding:1px 0;"><span>' + band + indic + s.word + '</span>'
        + '<span style="color:' + zipfHue(z) + '; font-variant-numeric:tabular-nums;">'
        + (z > 0
            ? ('Zipf ' + z.toFixed(2))
            : '<span style="color:#aaa;">—</span>')
        + '</span></div>';
    }).join('');
  }
  function positionPopup(target) {
    const rect = target.getBoundingClientRect();
    const rootRect = root.getBoundingClientRect();
    popup.style.display = 'block';
    popup.style.left = (rect.left - rootRect.left) + 'px';
    popup.style.top  = (rect.bottom - rootRect.top + 4) + 'px';
  }
  function open(target) {
    const word    = target.dataset.word    || '';
    const lemma   = target.dataset.lemma   || '';
    const pos     = target.dataset.pos     || '';
    const dmPos   = target.dataset.dmPos   || '';
    const zipf    = target.dataset.zipf    || '';
    const context = target.dataset.context || '';
    const lookupWord = (lemma || word).toLowerCase();
    popup.innerHTML = header(word, lemma, pos, zipf)
      + '<div style="color:#888; font-size:11px; padding:4px 0;">'
      + '<span style="display:inline-block; width:10px; height:10px; '
      + 'border:2px solid #ccc; border-top-color:#3b5998; border-radius:50%; '
      + 'animation:d3spin .8s linear infinite; margin-right:6px; '
      + 'vertical-align:-1px;"></span>'
      + 'fetching synonyms…</div>';
    positionPopup(target);
    fetchSyns(lookupWord, dmPos, context).then(result => {
      // Sense block — context-matched (Lesk) takes priority;
      // falls back to the most common WordNet sense so every content
      // word always shows some sense context.
      const senseDef = result.lesk_used
        ? result.lesk_definition
        : result.primary_definition;
      const senseLabel = result.lesk_used
        ? '<b>Sense matched:</b> '
        : '<b>Most common sense:</b> ';
      const senseNote = senseDef
        ? '<div style="font-size:10px; color:#555; background:#f5f5f5; '
          + 'border-radius:4px; padding:4px 6px; margin:5px 0 2px 0; '
          + 'border-left:3px solid ' + (result.lesk_used ? '#3b5998' : '#aaa') + ';">'
          + senseLabel + senseDef
          + '</div>'
        : '';
      const sourceNote = '<div style="font-size:10px; color:#888; margin-top:4px;">'
        + (result.lesk_used ? '🔍 Context-aware (Lesk WSD) · ' : '')
        + 'WordNet · Zipf + Indic ranking.</div>';
      popup.innerHTML = header(word, lemma, pos, zipf)
        + senseNote
        + rowsHtml(result.synonyms)
        + sourceNote;
    });
  }
  // Inject keyframes for the spinner once.
  if (!document.getElementById('d3-spin-keyframes')) {
    const s = document.createElement('style');
    s.id = 'd3-spin-keyframes';
    s.textContent = '@keyframes d3spin { to { transform: rotate(360deg); } }';
    document.head.appendChild(s);
  }
  root.querySelectorAll('[data-syn-lookup]').forEach(el => {
    el.style.cursor = 'pointer';
    el.style.borderBottom = '1px dotted rgba(0,0,0,0.25)';
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      if (window.highlightInTextarea) {
        window.highlightInTextarea(el.dataset.word || el.textContent.trim());
      }
      open(el);
    });
  });
  // Click-to-highlight for non-syn-lookup word spans (function words,
  // entity labels, etc.) that carry data-hlt-text but not data-syn-lookup.
  root.querySelectorAll('[data-hlt-text]:not([data-syn-lookup])').forEach(el => {
    el.style.cursor = 'pointer';
    el.addEventListener('click', () => {
      if (window.highlightInTextarea) window.highlightInTextarea(el.dataset.hltText);
    });
  });
  document.addEventListener('click', close);
})();
</script>
""".replace("__POPUP_CSS__", _SYN_POPUP_CSS)


def _hlt_attr(tok: dict) -> str:
    """``data-hlt-text`` attribute for click-to-highlight-in-textarea."""
    return f' data-hlt-text="{escape(tok["text"])}"'


def _render_word_cefr(tok: dict) -> str:
    css_parts = ["padding:1px 3px; margin:0 1px; border-radius:3px;"]
    title_bits = [f"lemma={tok['lemma']}", f"POS={tok['pos']}"]
    if tok["is_entity"]:
        css_parts.append(f"background:{NER_BG};")
        css_parts.append("font-weight:700; font-style:italic;")
        title_bits.append(f"NE: {tok['ent_label']}")
    else:
        level = tok["cefr"] or "NONE"
        css_parts.append(
            f"background:{CEFR_COLORS.get(level, NO_CEFR_BG)};"
        )
        title_bits.append(f"CEFR {tok['cefr']}" if tok['cefr'] else "no CEFR entry")
        if not tok["in_oxford_5000"]:
            css_parts.append(
                "text-decoration:underline wavy #b34141;"
                " text-decoration-thickness:2px; text-underline-offset:3px;"
            )
            title_bits.append("not in Oxford 5000")
        elif tok["in_oxford_3000"]:
            title_bits.append("in Oxford 3000")
        else:
            title_bits.append("in Oxford 5000")
    cls = (f'd3-cefr d3-cefr-{tok["cefr"]}' if tok.get("cefr")
           else 'd3-cefr d3-cefr-NONE')
    if tok["is_entity"]:
        cls = "d3-cefr d3-cefr-NER"
    if not tok.get("is_entity") and not tok.get("in_oxford_5000"):
        cls += " d3-off-5000"
    return (
        f'<span class="{cls}"{_syn_attrs(tok)}{_hlt_attr(tok)} '
        f'title="{escape("; ".join(title_bits))}" '
        f'style="{" ".join(css_parts)}">{escape(tok["text"])}</span>'
        f'{escape(tok.get("ws", ""))}'
    )


def _render_word_difficult(tok: dict, threshold: float) -> str:
    """Shade difficult words (aoa_norm >= threshold) so the teacher sees
    which words were acquired late.  ``data-diff`` is always emitted so
    the client-side slider can recompute colours without a round-trip.

    Gradient: easy (below threshold) → transparent; hard (high AoA) →
    _DIFF_DARK.  Moving the slider right raises the threshold, hiding
    mildly-hard words and showing only the hardest.
    """
    aoa_norm = tok.get("aoa_norm")
    aoa_note = tok.get("aoa_note", "")
    diff_attr = f' data-diff="{aoa_norm:.4f}"' if aoa_norm is not None else ""
    if tok["is_entity"]:
        bg = NER_BG
        title = f"NE: {tok['ent_label']}"
        weight = "font-weight:700; font-style:italic;"
        fg = "#222"
    elif aoa_norm is None:
        bg = "transparent"
        title = "Difficult words: no AoA data"
        weight = ""
        fg = "#222"
    elif aoa_norm < threshold:
        bg = "transparent"
        title = f"AoA {aoa_norm:.2f} — below threshold, easy ({aoa_note})"
        weight = ""
        fg = "#222"
    else:
        span = max(1e-6, 1.0 - threshold)
        rel  = min(1.0, (aoa_norm - threshold) / span)
        bg   = lerp(_DIFF_LIGHT, _DIFF_DARK, rel)
        title = f"AoA {aoa_norm:.2f} — difficult ({aoa_note})"
        weight = ""
        fg = "#fff" if rel >= 0.55 else "#222"
    return (
        f'<span{_syn_attrs(tok)}{diff_attr}{_hlt_attr(tok)} title="{escape(title)}" '
        f'style="background:{bg}; color:{fg}; padding:1px 3px; margin:0 1px; '
        f'border-radius:3px; {weight}">{escape(tok["text"])}</span>'
        f'{escape(tok.get("ws", ""))}'
    )


def _render_word_dale_chall(tok: dict) -> str:
    if tok["is_entity"]:
        bg, title = NER_BG, f"NE: {tok['ent_label']}"
        extra = "font-weight:700; font-style:italic;"
    elif tok["in_dale_chall_3000"]:
        bg, title, extra = BAND_DC_EASY, "in Dale-Chall 3000", ""
    else:
        bg, title, extra = (BAND_DC_OFF, "off Dale-Chall 3000 (may be hard)",
                            "text-decoration:underline wavy #b34141; "
                            "text-decoration-thickness:2px; "
                            "text-underline-offset:3px;")
    return (
        f'<span{_syn_attrs(tok)}{_hlt_attr(tok)} title="{escape(title)}" '
        f'style="background:{bg}; padding:1px 3px; margin:0 1px; '
        f'border-radius:3px; {extra}">{escape(tok["text"])}</span>'
        f'{escape(tok.get("ws", ""))}'
    )


def _render_word_band(tok: dict) -> str:
    if tok["is_entity"]:
        bg, title = NER_BG, f"NE: {tok['ent_label']}"
        extra = "font-weight:700; font-style:italic;"
    elif tok["in_oxford_3000"]:
        bg, title, extra = BAND_3000, "Oxford 3000", ""
    elif tok["in_oxford_5000"]:
        bg, title, extra = BAND_5000, "Oxford 5000 (additional)", ""
    else:
        bg, title, extra = BAND_OFF, "Off Oxford 5000", ""
    return (
        f'<span{_syn_attrs(tok)}{_hlt_attr(tok)} title="{escape(title)}" '
        f'style="background:{bg}; padding:1px 3px; margin:0 1px; '
        f'border-radius:3px; {extra}">{escape(tok["text"])}</span>'
        f'{escape(tok.get("ws", ""))}'
    )


def _render_body(analysis: dict, view: str, threshold: float) -> str:
    """``threshold`` is only consumed by the difficult-words renderer; other
    views ignore it (they branch on CEFR / Oxford / Dale-Chall instead)."""
    parts = []
    diff = lambda tok: _render_word_difficult(tok, threshold)
    renderer = {
        "cefr":            _render_word_cefr,
        "difficult_words": diff,
        "band":            _render_word_band,
        "dale_chall":      _render_word_dale_chall,
    }.get(view, _render_word_cefr)

    for tok in analysis["tokens"]:
        if tok["kind"] == "word":
            parts.append(renderer(tok))
        elif tok["kind"] == "punct":
            parts.append(escape(tok["text"]) + escape(tok.get("ws", "")))
        else:
            parts.append(escape(tok["text"]))
    return "".join(parts)


# Toggle chips: rendered above the text for the CEFR view. Vanilla JS in
# the page itself hides/shows tokens whose span class matches.
_TOGGLE_JS = """
<script>
(function() {
  const root = document.currentScript.parentElement;
  function styleChip(c) {
    const on = c.classList.contains('is-on');
    c.style.opacity     = on ? '1' : '0.35';
    c.style.filter      = on ? 'none' : 'grayscale(70%)';
    c.style.borderWidth = on ? '2px' : '1px';
    c.style.borderColor = on ? '#1f2933' : '#bbb';
    c.style.boxShadow   = on
      ? 'inset 0 0 0 1px rgba(0,0,0,0.05)' : 'none';
  }
  function refresh() {
    const lvls = new Set(
      Array.from(root.querySelectorAll('.d3-chip.is-on'))
        .map(c => c.dataset.level));
    const offOnly = root.querySelector('.d3-off-toggle.is-on');
    root.querySelectorAll('.d3-cefr').forEach(span => {
      let visible = true;
      const c = Array.from(span.classList).find(c => c.startsWith('d3-cefr-'));
      const level = c ? c.replace('d3-cefr-', '') : 'NONE';
      if (!lvls.has(level)) visible = false;
      if (offOnly && !span.classList.contains('d3-off-5000')) visible = false;
      span.style.background = visible
        ? span.dataset.bg || span.style.background : 'transparent';
      span.style.textDecoration = visible
        ? (span.classList.contains('d3-off-5000')
            ? 'underline wavy #b34141' : 'none')
        : 'none';
    });
    root.querySelectorAll('.d3-chip, .d3-off-toggle').forEach(styleChip);
  }
  root.querySelectorAll('.d3-cefr').forEach(s => {
    s.dataset.bg = s.style.background;
  });
  root.querySelectorAll('.d3-chip').forEach(c => {
    c.addEventListener('click', () => {
      c.classList.toggle('is-on'); refresh();
    });
  });
  const off = root.querySelector('.d3-off-toggle');
  if (off) off.addEventListener('click', () => {
    off.classList.toggle('is-on'); refresh();
  });
  refresh();   // paint initial active-state look
})();
</script>
"""


def _toggle_chips(metrics: dict) -> str:
    cefr_dist = metrics["cefr_distribution"]
    chips = []
    for lvl in ["A1", "A2", "B1", "B2", "C1", "C2"]:
        n = cefr_dist.get(lvl, 0)
        chips.append(
            f'<button class="d3-chip is-on" data-level="{lvl}" '
            f'style="background:{CEFR_COLORS[lvl]}; border:1px solid #999; '
            f'padding:3px 8px; margin:0 4px 0 0; border-radius:14px; '
            f'cursor:pointer; font-size:12px;">'
            f'<b>{lvl}</b> · {n}</button>'
        )
    chips.append(
        f'<button class="d3-chip is-on" data-level="NONE" '
        f'style="background:{NO_CEFR_BG}; border:1px solid #999; '
        f'padding:3px 8px; margin:0 4px 0 0; border-radius:14px; '
        f'cursor:pointer; font-size:12px;">no CEFR · {metrics["no_cefr"]}</button>'
    )
    chips.append(
        f'<button class="d3-chip is-on" data-level="NER" '
        f'style="background:{NER_BG}; border:1px solid #999; '
        f'padding:3px 8px; margin:0 4px 0 0; border-radius:14px; '
        f'cursor:pointer; font-size:12px;">NER · {metrics["named_entities"]}</button>'
    )
    chips.append(
        f'<button class="d3-off-toggle" '
        f'style="background:#fff; border:1px solid #999; '
        f'padding:3px 8px; margin:0 4px 0 12px; border-radius:14px; '
        f'cursor:pointer; font-size:12px;">only off-Oxford 5000 '
        f'({metrics["off_oxford_5000"]})</button>'
    )
    return (
        '<div style="margin:8px 0;">'
        '<span style="font-size:12px; color:#666; margin-right:8px;">'
        'Toggle levels →</span>'
        + "".join(chips) +
        '</div>'
    )


def _difficult_words_slider_html(threshold: float) -> str:
    """Inline slider + JS for the Difficult Words AoA threshold.

    Words with ``aoa_norm >= threshold`` are flagged.  Moving the slider
    RIGHT raises the threshold → fewer words (only the hardest).
    Moving LEFT lowers the threshold → more words flagged.
    """
    return f"""
<div style="display:flex; align-items:center; gap:10px; margin:8px 0;
            padding:8px 10px; background:#f7f7f7; border:1px solid #e0e0e0;
            border-radius:8px; flex-wrap:wrap;">
  <label style="font-size:12px; color:#555; white-space:nowrap;">
    <b>Flag difficult words above:</b>
  </label>
  <input type="range" id="d3-diff-slider"
         min="0" max="1" step="0.01" value="{threshold:.2f}"
         data-default="{threshold:.2f}"
         style="flex:1; min-width:120px; accent-color:{_DIFF_DARK};">
  <span id="d3-diff-slider-val"
        style="font-size:12px; color:#555; min-width:36px;">{threshold:.2f}</span>
  <button id="d3-diff-reset"
          style="font-size:11px; padding:2px 8px; border:1px solid #ccc;
                 border-radius:4px; cursor:pointer; background:#fff;">Reset</button>
  <span id="d3-diff-count"
        style="font-size:11px; color:#888;"></span>
</div>
<script>
(function() {{
  const root = document.currentScript.parentElement;
  const slider    = root.querySelector('#d3-diff-slider');
  const valDisp   = root.querySelector('#d3-diff-slider-val');
  const countDisp = root.querySelector('#d3-diff-count');
  const resetBtn  = root.querySelector('#d3-diff-reset');
  const LIGHT = '{_DIFF_LIGHT}', DARK = '{_DIFF_DARK}';

  function hexRgb(h) {{
    return [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)];
  }}
  function lerpColor(h1, h2, t) {{
    const [r1,g1,b1]=hexRgb(h1), [r2,g2,b2]=hexRgb(h2);
    return 'rgb(' + Math.round(r1+(r2-r1)*t) + ',' +
                    Math.round(g1+(g2-g1)*t) + ',' +
                    Math.round(b1+(b2-b1)*t) + ')';
  }}
  function applyThreshold(thr) {{
    let count = 0;
    root.querySelectorAll('[data-diff]').forEach(span => {{
      const v = parseFloat(span.dataset.diff);
      if (isNaN(v) || v < thr) {{
        span.style.background = 'transparent';
        span.style.color = '#222';
      }} else {{
        const sp  = Math.max(1e-6, 1.0 - thr);
        const rel = Math.min(1.0, (v - thr) / sp);
        span.style.background = lerpColor(LIGHT, DARK, rel);
        span.style.color = rel >= 0.55 ? '#fff' : '#222';
        count++;
      }}
    }});
    if (valDisp)  valDisp.textContent  = thr.toFixed(2);
    if (countDisp) countDisp.textContent =
      count + ' word' + (count !== 1 ? 's' : '') + ' flagged';
  }}

  if (slider) {{
    slider.addEventListener('input', () => applyThreshold(parseFloat(slider.value)));
    if (resetBtn) resetBtn.addEventListener('click', () => {{
      slider.value = slider.dataset.default;
      applyThreshold(parseFloat(slider.value));
    }});
    applyThreshold(parseFloat(slider.value));
  }}
}})();
</script>
"""


def _view_switcher(current: str, options: list[tuple[str, str]]) -> str:
    """JS buttons that swap the active D3 view in place.  ``options`` is a
    list of ``(view_id, label)`` tuples — same order as the buttons."""
    def btn(view, label):
        on = view == current
        css = (
            "padding:4px 10px; margin-right:4px; border:1px solid #999;"
            "border-radius:6px; cursor:pointer; font-size:12px;"
            + (" background:#3b5998; color:white;" if on
               else " background:#fff; color:#222;")
        )
        return (
            f'<button onclick="if(window.openDimensionWithView)'
            f'{{window.openDimensionWithView(\'D3\',\'{view}\');}}'
            f'else{{location.search=\'?view={view}\';}}" '
            f'style="{css}">{label}</button>'
        )
    return (
        '<div style="margin:6px 0 10px 0;">'
        '<span style="font-size:12px; color:#666; margin-right:8px;">'
        'View →</span>'
        + "".join(btn(v, lbl) for v, lbl in options)
        + '</div>'
    )


def render(text: str, analysis: Optional[dict] = None,
           view: str = "cefr", condensed: bool = False,
           target_grade: Optional[int] = None,
           concreteness_threshold: Optional[float] = None) -> str:
    """Render the D3 lexical view.

    Parameters
    ----------
    view : str
        ``cefr`` / ``difficult_words`` / ``band`` / ``dale_chall``.
        Default depends on mode: ``cefr`` in full mode,
        ``difficult_words`` in condensed mode.
    condensed : bool
        When True, drop the CEFR + Oxford machinery and offer only
        Difficult Words + Dale-Chall.
    target_grade : int, optional
        Teacher's selected target grade (2-8); drives the AoA threshold.
    concreteness_threshold : float, optional
        Explicit override for the AoA threshold (0–1 normalised scale).
        Words with AoA norm >= this value are highlighted as difficult.
    """
    if analysis is None:
        analysis = analyze(text)
    m = analysis["metrics"]

    # Redirect stale or unsupported view names.
    if condensed and view in ("cefr", "band", "aoa", "concreteness"):
        view = "difficult_words"
    elif not condensed and view in ("aoa", "concreteness"):
        view = "difficult_words"

    threshold = _resolve_threshold(target_grade, concreteness_threshold)
    body_html = _render_body(analysis, view, threshold)
    legend_items = [
        (f"background:{NER_BG};", "Named entity", "bold + italic"),
    ]
    if view == "cefr":
        for lvl, color in CEFR_COLORS.items():
            legend_items.append((f"background:{color};", f"CEFR {lvl}", ""))
        legend_items.append((f"background:{NO_CEFR_BG};",
                             "No CEFR entry", "out of cefrpy DB"))
        legend_items.append(("background:#fff; text-decoration:underline wavy #b34141;",
                             "Not in Oxford 5000", "wavy red underline"))
    elif view == "difficult_words":
        legend_items.append(("background:transparent; border:1px dashed #bbb;",
                             "Easy / not flagged",
                             f"AoA norm < {threshold:.2f} — below threshold"))
        legend_items.append((f"background:{_DIFF_LIGHT};",
                             "Mildly difficult",
                             f"AoA norm just above {threshold:.2f} — light shade"))
        legend_items.append((f"background:{lerp(_DIFF_LIGHT, _DIFF_DARK, 0.5)};",
                             "Difficult", ""))
        legend_items.append((f"background:{_DIFF_DARK}; color:#fff;",
                             "Most difficult",
                             "AoA norm near 1.0 — learned latest — darkest shade"))
    elif view == "dale_chall":
        legend_items.append((f"background:{BAND_DC_EASY};",
                             "In Dale-Chall 3000", "common 4th-grade vocabulary"))
        legend_items.append((f"background:{BAND_DC_OFF};"
                             "text-decoration:underline wavy #b34141;",
                             "Off Dale-Chall 3000",
                             "may be unfamiliar — wavy red underline"))
    else:  # band
        legend_items.append((f"background:{BAND_3000};", "Oxford 3000", ""))
        legend_items.append((f"background:{BAND_5000};", "Oxford 5000 (additional)", ""))
        legend_items.append((f"background:{BAND_OFF};", "Off Oxford 5000", ""))

    legend = render_legend(legend_items)

    mean_aoa = m.get("mean_aoa_norm")
    aoa_hits  = m.get("aoa_hits", 0)

    if condensed:
        metrics = {
            "Words": (m["total_words"], "Total alphabetic word tokens."),
            "Named entities": (m["named_entities"],
                "Words tagged as proper-noun entities (skipped from vocab "
                "scoring since names aren't 'difficult words')."),
            "Dale-Chall 3000 coverage": (
                f"{m['dale_chall_3000_coverage_pct']}%",
                "Share of non-entity content words found in the Dale-Chall "
                "3000 — the words a 4th-grader is expected to know."),
            "Off Dale-Chall 3000": (
                f"{m['off_dale_chall_3000']} "
                f"({m['off_dale_chall_3000_pct']}%)",
                "Tokens NOT in the Dale-Chall 3000 — potentially unfamiliar "
                "vocabulary for early readers."),
            "Mean AoA (0-1)": (
                f"{mean_aoa:.3f}" if mean_aoa is not None else "—",
                "Mean normalised Age-of-Acquisition across content words "
                "(0 = learned at ~3y, 1 = learned at ~15y+). "
                "Higher values indicate later-acquired, harder vocabulary."),
            "Flag difficult words above": (
                f"{threshold:.2f}",
                "Words with AoA norm ≥ this value are highlighted as "
                "difficult.  Drag the slider right to show only the hardest "
                "words; drag left to reveal more."),
        }
    else:
        cefr_str = " | ".join(f"{l}:{m['cefr_distribution'][l]}" for l in CEFR_COLORS)
        metrics = {
            "Words": (m["total_words"], "Total alphabetic word tokens."),
            "Named entities": (m["named_entities"],
                "Words tagged as proper-noun entities (skipped from vocab "
                "scoring since names aren't 'difficult words')."),
            "Oxford-5000 coverage": (f"{m['oxford_5000_coverage_pct']}%",
                "Share of non-entity content words found in the Oxford 5000 "
                "graded list (the words a B2-level English learner is "
                "expected to know)."),
            "Off Oxford-5000": (
                f"{m['off_oxford_5000']} ({m['off_oxford_5000_pct']}%)",
                "Tokens NOT in the Oxford 5000 — beyond the typical learner "
                "vocabulary band."),
            "No CEFR entry": (f"{m['no_cefr']} ({m['no_cefr_pct']}%)",
                "Words with no CEFR (A1-C2) classification in cefrpy."),
            "CEFR distribution": (cefr_str,
                "How tokens distribute across CEFR levels A1 (easiest) to "
                "C2 (hardest)."),
            "Mean AoA (0-1)": (
                f"{mean_aoa:.3f}" if mean_aoa is not None else "—",
                "Mean normalised Age-of-Acquisition across content words "
                "(Kuperman 2012 + Brysbaert 2017)."),
            "Flag difficult words above": (
                f"{threshold:.2f}",
                "Words with AoA norm ≥ this value are highlighted as "
                "difficult (0=easy→1=hard)."),
        }
    metrics_html = render_metrics(metrics)

    # CEFR chips only make sense in the (full + cefr) view.
    chips_html = _toggle_chips(m) if (not condensed and view == "cefr") else ""

    # View switcher: fewer buttons in condensed mode.
    if condensed:
        switcher_options = [("difficult_words", "Difficult Words"),
                            ("dale_chall", "Dale-Chall 3000")]
    else:
        switcher_options = [("cefr", "CEFR"),
                            ("difficult_words", "Difficult Words"),
                            ("band", "Oxford band"),
                            ("dale_chall", "Dale-Chall 3000")]

    # Difficult-words slider: injected before the body text when in that view.
    diff_slider = _difficult_words_slider_html(threshold) if view == "difficult_words" else ""
    inner = (_view_switcher(view, switcher_options) + chips_html
             + diff_slider + body_html
             + (_TOGGLE_JS if (not condensed and view == "cefr") else "")
             + _SYN_POPUP_JS)
    wrapped = (
        '<div class="d3-syn-host" style="position:relative;">'
        + inner + '</div>'
    )
    title = ("Lexical — vocabulary difficulty"
             if condensed else "Dimension 3 — Lexical Sophistication")
    return render_page(title, legend, metrics_html, wrapped)
