"""Dimension 1 — Surface word level.

The D1 view surfaces two independent signals on each word.  We keep
them on two **disjoint visual channels** so the reader can disentangle
"this word has many syllables" from "this word is hard to decode":

  Channel 1 — syllable density (BACKGROUND, blue gradient).
      IPA-grounded syllable count via espeak-ng en-gb (vowel-phone
      count; corrects pyphen undercounts on *rhythmic*, *forest*).
      1-syllable words are nearly white; the max-syllable word in the
      document is the darkest blue.  Alternating chunk shading marks
      syllable boundaries within a word.
      Polysyllabic (count > doc mean) → bold weight.

  Channel 2 — orthographic depth / PPC (TEXT COLOUR, amber→red).
      PPC = phonemes / characters.  Low ppc means many letters map to
      few phonemes — silent letters, unusual digraphs (*knight*,
      *yacht*, *Wednesday*).  Four tiers, with text colour darkening
      as depth rises:

          ppc ≥ 0.75            → regular   (default text colour)
          0.55 ≤ ppc < 0.75     → mild      (amber)
          0.45 ≤ ppc < 0.55     → moderate  (orange)
          ppc < 0.45            → high      (red)

      Three filters keep this signal honest on function words, where
      non-rhotic ``r`` (``were``, ``your``) and silent ``e``
      (``some``, ``were``) would otherwise misfire:

          (i)   words ≤ 3 characters are skipped
          (ii)  function-POS tokens (DET / PRON / AUX / ADP / CCONJ /
                SCONJ / PART / INTJ) are skipped
          (iii) the PPC value is still shown in the tooltip for every
                word, even when it is not coloured.

This matches the metric the standalone
``features/d1_surface.py`` uses
for orthographic-depth diagnostics (see ``gpc_per_word`` there).
"""
from __future__ import annotations
from html import escape
from statistics import mean
from typing import Optional

from ..nlp import get_spacy, get_pyphen, get_phonemizer
from ..utils.color import lerp, darken
from ..utils.synonyms import syn_data_attrs
from ..render import render_legend, render_metrics, render_page


# ---- Orthographic-depth tier thresholds ------------------------------------
# The dashboard uses an INTERSECTION metric: a word is flagged only when
# both PPC (phonemes / chars) and SPC (syllables / chars) agree that it
# is deep.  Each metric has its own three-tier band; the consensus tier
# is the *less* severe of the two (min by severity), so spurious "high"
# from one metric is tempered when the other only says "mild".
PPC_REGULAR   = 0.75
PPC_MILD      = 0.55
PPC_MODERATE  = 0.45

# SPC = syllables / chars.  English averages ~0.33 (3 chars per syllable).
# Words below ~0.20 (5+ chars per syllable) typically carry silent
# letters or unusual digraphs.
SPC_REGULAR   = 0.30
SPC_MILD      = 0.22
SPC_MODERATE  = 0.17

SHORT_WORD_THRESHOLD = 3   # words ≤3 chars skipped (the, was, she, …)

# Words with Zipf >= this are treated as sight-words: they're frequent
# enough that even L2 early readers know them by shape, and the espeak-ng
# non-rhotic "r" / silent-e quirks produce false PPC flags on common
# content words ("hour", "more", "show", "four", "affair").  We still
# compute and report ppc in the tooltip, just don't colour them.
_SIGHT_WORD_ZIPF_THRESHOLD = 5.0

# Closed-class POS tags where non-rhotic-r and silent-e make PPC unreliable.
_FUNCTION_POS = {"DET", "PRON", "AUX", "ADP", "CCONJ", "SCONJ", "PART", "INTJ"}


def _is_sight_word(surface: str) -> bool:
    """Frequency-only filter; lazy-imported to avoid a hard dep when
    wordfreq is not installed."""
    try:
        from wordfreq import zipf_frequency
    except Exception:
        return False
    return zipf_frequency(surface.lower(), "en") >= _SIGHT_WORD_ZIPF_THRESHOLD

# Background (syllable-density) gradient.
_DENSITY_LIGHT = "#f1f5fc"
_DENSITY_DARK = "#7a9fe8"
_ALT_DELTA = 0.10

# Foreground (PPC tier) palette.  Default = dark gray; tiers escalate
# warm-amber → orange → red.
_TIER_COLOR = {
    None:       "#1f2933",   # default
    "mild":     "#b07a14",   # amber
    "moderate": "#c45c14",   # orange
    "high":     "#b8290f",   # red
}

# IPA vowel inventories for espeak-ng en-gb (lifted from the standalone D1).
_IPA_VOWEL_CHARS = set("iɪeɛæaɑɒɔəɜʊuʌ")
_IPA_VOWELS = set(
    "i iː ɪ e ɛ eɪ æ a aɪ aʊ ɑː "
    "ɒ ɔː ɔɪ ə əʊ ɜː ʊ "
    "uː ʌ".split()
)


def _is_vowel_phone(phone: str) -> bool:
    if phone in _IPA_VOWELS:
        return True
    return bool(phone) and phone[0] in _IPA_VOWEL_CHARS


# ---- Phonemisation (batched: one call per analyze) -------------------------

def _phonemize_words(words: list[str]) -> list[list[str]]:
    """Return per-word IPA phone lists.  Empty list per word when espeak
    is unavailable — callers then fall back to pyphen-only syllables and
    no PPC flag is produced."""
    if not words:
        return []
    phonemize, Separator = get_phonemizer()
    if phonemize is None:
        return [[] for _ in words]
    sep = Separator(phone=" ", word="")
    # A list, not joined text: phonemizer splits text on os.linesep, which breaks on Windows.
    raw = phonemize(
        list(words), language="en-gb", backend="espeak",
        strip=True, with_stress=False, separator=sep,
        language_switch="remove-flags",
    )
    out = [[p for p in line.strip().split() if p]
           for line in raw]
    while len(out) < len(words):
        out.append([])
    return out


def _ipa_syllable_count(phones: list[str]) -> int:
    """Count vowel phonemes (phonological syllable count)."""
    return max(1, sum(1 for p in phones if _is_vowel_phone(p)))


def _syllabify_orthographic(word: str) -> list[str]:
    """Pyphen-based orthographic split for visualisation chunks only."""
    if not word:
        return [word]
    pyph = get_pyphen()
    inserted = pyph.inserted(word.lower())
    return inserted.split("-") if inserted else [word]


_TIER_RANK = {None: 0, "mild": 1, "moderate": 2, "high": 3}
_RANK_TIER = {0: None, 1: "mild", 2: "moderate", 3: "high"}


def _ppc_only_tier(ppc: float) -> Optional[str]:
    if ppc >= PPC_REGULAR:    return None
    if ppc >= PPC_MILD:       return "mild"
    if ppc >= PPC_MODERATE:   return "moderate"
    return "high"


def _spc_only_tier(spc: float) -> Optional[str]:
    if spc >= SPC_REGULAR:    return None
    if spc >= SPC_MILD:       return "mild"
    if spc >= SPC_MODERATE:   return "moderate"
    return "high"


def _consensus_tier(ppc: float, spc: float, n_chars: int, pos: str,
                    surface: str) -> Optional[str]:
    """Intersection metric — a word is flagged only when BOTH PPC and SPC
    fire, and the consensus severity is the *lower* (less alarming) of
    the two tiers.  Rationale and side-by-side comparison live in the
    repo notes; in short:

      * PPC alone over-flags ``barber/talker/chatterer`` (non-rhotic-r).
      * SPC alone over-flags ``lived/ruled/folk/burst`` (regular -ed,
        short common monosyllables).
      * The intersection vetoes both kinds of noise and leaves
        consensus-true hard decoders (``knight``, ``yacht``, ``colonel``,
        ``thoroughfare``, ``Shahriar``, …).

    Suppression filters (apply before either metric runs):
      (a) words of ≤3 characters,
      (b) closed-class function-POS tokens,
      (c) very high-frequency sight words (Zipf ≥ 5).
    """
    if n_chars <= SHORT_WORD_THRESHOLD:
        return None
    if pos in _FUNCTION_POS:
        return None
    if _is_sight_word(surface):
        return None
    pt = _ppc_only_tier(ppc)
    st = _spc_only_tier(spc)
    if pt is None or st is None:
        return None
    return _RANK_TIER[min(_TIER_RANK[pt], _TIER_RANK[st])]


# ---- Analysis --------------------------------------------------------------

def analyze(text: str) -> dict:
    nlp = get_spacy()
    doc = nlp(text)

    # Sentence text per token index — passed to syn_data_attrs as Lesk
    # WSD context and used for click-to-highlight in the dashboard.
    sent_text: dict[int, str] = {}
    try:
        for sent in doc.sents:
            s = sent.text.strip()
            for tok in sent:
                sent_text[tok.i] = s
    except Exception:
        pass

    word_tokens: list = []          # the spaCy tokens that are alphabetic words
    for tok in doc:
        if tok.is_alpha and not tok.is_space:
            word_tokens.append(tok)

    phone_lists = _phonemize_words([t.text for t in word_tokens])
    phones_by_idx = {t.i: ph for t, ph in zip(word_tokens, phone_lists)}

    tokens: list[dict] = []
    syllable_counts: list[int] = []
    word_lengths: list[int] = []
    ppc_values: list[float] = []

    for tok in doc:
        if tok.is_space:
            tokens.append({"kind": "space", "text": tok.text_with_ws})
            continue
        if not tok.is_alpha:
            tokens.append({"kind": "punct", "text": tok.text,
                           "ws": tok.whitespace_})
            continue

        phones = phones_by_idx.get(tok.i, [])
        chunks = _syllabify_orthographic(tok.text)
        syll_count = (_ipa_syllable_count(phones) if phones
                      else max(1, len(chunks)))
        n_alpha = sum(1 for c in tok.text.lower() if c.isalpha())
        n_phone = len(phones)
        ppc = (n_phone / n_alpha) if (n_alpha and phones) else None
        spc = (syll_count / n_alpha) if n_alpha else None
        # Consensus tier = intersection of PPC and SPC (see _consensus_tier).
        tier = (_consensus_tier(ppc, spc, n_alpha, tok.pos_, tok.text)
                if (ppc is not None and spc is not None) else None)

        syllable_counts.append(syll_count)
        word_lengths.append(len(tok.text))
        if ppc is not None:
            ppc_values.append(ppc)

        tokens.append({
            "kind": "word",
            "text": tok.text,
            "ws": tok.whitespace_,
            "chunks": chunks,
            "syll_count": syll_count,
            "n_phonemes": n_phone,
            "n_chars": n_alpha,
            "pos": tok.pos_,
            "ppc": ppc,
            "spc": spc,
            "ppc_tier": tier,    # kept key name for backward render compat
            "sentence": sent_text.get(tok.i, ""),
        })

    avg_syll = mean(syllable_counts) if syllable_counts else 0.0
    avg_word_len = mean(word_lengths) if word_lengths else 0.0
    avg_ppc = mean(ppc_values) if ppc_values else 0.0
    max_syll = max(syllable_counts) if syllable_counts else 1
    deep_words = sum(1 for t in tokens if t.get("ppc_tier") in ("moderate", "high"))

    for t in tokens:
        if t["kind"] == "word":
            t["is_polysyllabic"] = t["syll_count"] > avg_syll
            t["density"] = ((t["syll_count"] - 1) / max(1, max_syll - 1)
                            if max_syll > 1 else 0.0)

    return {
        "tokens": tokens,
        "metrics": {
            "avg_syllables_per_word": round(avg_syll, 2),
            "avg_word_length": round(avg_word_len, 2),
            "avg_phonemes_per_char": round(avg_ppc, 3),
            "total_words": len(syllable_counts),
            "max_syllables_in_word": max_syll,
            "polysyllabic_words": sum(1 for t in tokens
                                      if t.get("is_polysyllabic")),
            "orthographically_deep_words": deep_words,
        },
    }


# ─── Rendering ──────────────────────────────────────────────────────────────


def _density_bg(density: float) -> str:
    return lerp(_DENSITY_LIGHT, _DENSITY_DARK, density)


def _render_word(tok: dict, with_synonyms: bool = False) -> str:
    # Two channels, each wrapped in its own class so the toggle JS can
    # show/hide them independently:
    #   .d1-syl-bg → background gradient + alternating chunk shading
    #   .d1-ppc-fg → text colour + (high-tier) wavy underline
    base = _density_bg(tok["density"])
    alt = darken(base, _ALT_DELTA)

    chunks = tok["chunks"]
    parts = []
    for i, ch in enumerate(chunks):
        bg = base if i % 2 == 0 else alt
        parts.append(
            f'<span class="d1-syl-bg" data-bg="{bg}" '
            f'style="background:{bg};">{escape(ch)}</span>'
        )
    inner = "".join(parts)

    tier = tok.get("ppc_tier")
    color = _TIER_COLOR[tier]
    ppc_css = f"color:{color};"
    if tier == "high":
        ppc_css += (f" text-decoration:underline wavy {color};"
                    " text-decoration-thickness:1px;"
                    " text-underline-offset:3px;")
    weight_css = " font-weight:700;" if tok.get("is_polysyllabic") else ""

    title_bits = [f"syllables={tok['syll_count']}",
                  f"pos={tok.get('pos','?')}"]
    if tok.get("ppc") is not None:
        title_bits.append(
            f"ppc={tok['ppc']:.2f} ({tok['n_phonemes']}p/{tok['n_chars']}c)")
    if tok.get("spc") is not None:
        title_bits.append(
            f"spc={tok['spc']:.2f} ({tok['syll_count']}s/{tok['n_chars']}c)")
    if tier:
        title_bits.append(f"orthographic depth (PPC∧SPC): {tier}")
    elif tok.get("pos") in _FUNCTION_POS:
        title_bits.append("function word (not flagged)")
    elif _is_sight_word(tok.get("text", "")):
        title_bits.append("high-frequency sight word (not flagged)")
    title = "; ".join(title_bits)

    # Synonym lookup attrs (condensed mode only — main D1 stays clean).
    syn_attrs = (syn_data_attrs(tok["text"], pos_tag=tok.get("pos", ""),
                               sentence=tok.get("sentence", ""))
                 if with_synonyms else "")

    # The outer span carries the PPC channel; chunks inside carry the
    # syllable channel.
    return (
        f'<span class="d1-ppc-fg" data-ppc-css="{escape(ppc_css)}"{syn_attrs} '
        f'title="{escape(title)}" '
        f'style="border-radius:3px; padding:1px 0; {ppc_css}{weight_css}">'
        f'{inner}</span>{escape(tok.get("ws", ""))}'
    )


_D1_TOGGLE_JS = """
<script>
(function() {
  const root = document.currentScript.parentElement;
  const state = { syl: true, ppc: true };
  function applySyllable() {
    root.querySelectorAll('.d1-syl-bg').forEach(el => {
      el.style.background = state.syl ? (el.dataset.bg || '') : 'transparent';
    });
  }
  function applyPpc() {
    root.querySelectorAll('.d1-ppc-fg').forEach(el => {
      if (state.ppc) {
        // restore the original PPC inline styles
        const css = el.dataset.ppcCss || '';
        el.style.cssText =
          'border-radius:3px; padding:1px 0; ' + css +
          (el.dataset.bold === '1' ? ' font-weight:700;' : '');
      } else {
        el.style.color = '';
        el.style.textDecoration = 'none';
      }
    });
  }
  // memo bold state once
  root.querySelectorAll('.d1-ppc-fg').forEach(el => {
    if (/font-weight:\\s*700/.test(el.getAttribute('style') || '')) {
      el.dataset.bold = '1';
    }
  });
  function setActive(btn, on) {
    btn.classList.toggle('is-on', on);
    btn.style.background = on ? '#3b5998' : '#fff';
    btn.style.color = on ? '#fff' : '#222';
    btn.style.borderColor = on ? '#3b5998' : '#999';
  }
  root.querySelectorAll('.d1-toggle').forEach(btn => {
    setActive(btn, true);
    btn.addEventListener('click', () => {
      const k = btn.dataset.channel;
      state[k] = !state[k];
      setActive(btn, state[k]);
      if (k === 'syl') applySyllable(); else applyPpc();
    });
  });
})();
</script>
"""


def _toggle_buttons_html() -> str:
    btn = ("padding:4px 10px; margin-right:6px; border:1px solid #999; "
           "border-radius:6px; cursor:pointer; font-size:12px;")
    return (
        '<div style="margin:6px 0 10px 0;">'
        '<span style="font-size:12px; color:#666; margin-right:8px;">'
        'Highlight channels →</span>'
        f'<button class="d1-toggle is-on" data-channel="syl" '
        f'style="{btn}">Syllable shading</button>'
        f'<button class="d1-toggle is-on" data-channel="ppc" '
        f'style="{btn}">PPC orthographic depth</button>'
        '</div>'
    )


def render(text: str, analysis: Optional[dict] = None,
           condensed: bool = False) -> str:
    """Render the D1 view.

    When ``condensed=True``, suppress the PPC orthographic-depth channel:
    no text colouring, no PPC toggle button, no PPC legend rows, and no
    "Avg phonemes/char" or "Orthographically deep" metric cards.  The
    syllable shading + polysyllabic-bold channel stays.
    """
    if analysis is None:
        analysis = analyze(text)

    # In condensed mode, neutralise the PPC channel in-place so the
    # existing _render_word path doesn't paint any text colour or
    # underline (we keep the syllable shading + bold polysyllabic).
    if condensed:
        for tok in analysis["tokens"]:
            if tok.get("kind") == "word":
                tok["ppc_tier"] = None

    body_parts = []
    for tok in analysis["tokens"]:
        if tok["kind"] == "word":
            body_parts.append(_render_word(tok, with_synonyms=condensed))
        elif tok["kind"] == "punct":
            body_parts.append(escape(tok["text"]) + escape(tok.get("ws", "")))
        else:
            body_parts.append(escape(tok["text"]))

    if condensed:
        # Just the syllable shading toggle; drop the PPC toggle.
        btn = ("padding:4px 10px; margin-right:6px; border:1px solid #999; "
               "border-radius:6px; cursor:pointer; font-size:12px;")
        toggle_html = (
            '<div style="margin:6px 0 10px 0;">'
            '<span style="font-size:12px; color:#666; margin-right:8px;">'
            'Highlight channels →</span>'
            f'<button class="d1-toggle is-on" data-channel="syl" '
            f'style="{btn}">Syllable shading</button>'
            '</div>'
        )
    else:
        toggle_html = _toggle_buttons_html()
    body_html = toggle_html + "".join(body_parts) + _D1_TOGGLE_JS

    m = analysis["metrics"]
    legend_items = [
        (f"background:{_DENSITY_LIGHT};",
         "Background · 1 syllable", "lightest blue"),
        (f"background:{lerp(_DENSITY_LIGHT, _DENSITY_DARK, 0.5)};",
         "Background · more syllables", "blue deepens with count"),
        (f"background:{_DENSITY_DARK};",
         f"Background · max ({m['max_syllables_in_word']})", "darkest"),
        ("background:#fff; font-weight:700;",
         "Polysyllabic",
         f"bold; count > doc mean ({m['avg_syllables_per_word']:.2f})"),
    ]
    if not condensed:
        legend_items.extend([
            (f"background:#fff; color:{_TIER_COLOR[None]};",
             "Text · regular", f"ppc ≥ {PPC_REGULAR:.2f}"),
            (f"background:#fff; color:{_TIER_COLOR['mild']};",
             "Text · mild depth", f"ppc in [{PPC_MILD:.2f}, {PPC_REGULAR:.2f})"),
            (f"background:#fff; color:{_TIER_COLOR['moderate']};",
             "Text · moderate", f"ppc in [{PPC_MODERATE:.2f}, {PPC_MILD:.2f})"),
            (f"background:#fff; color:{_TIER_COLOR['high']};"
             f"text-decoration:underline wavy {_TIER_COLOR['high']};",
             "Text · high depth",
             f"ppc < {PPC_MODERATE:.2f} (silent letters, digraphs)"),
        ])
    legend = render_legend(legend_items)

    metrics = {
        "Words": (m["total_words"],
                  "Total alphabetic word tokens in the passage."),
        "Avg syllables/word": (m["avg_syllables_per_word"],
            "Mean phonological syllable count per word, from espeak-ng "
            "IPA vowel-phone counts."),
        "Avg word length": (m["avg_word_length"],
            "Mean characters per word."),
        "Polysyllabic": (m["polysyllabic_words"],
            "Words whose syllable count is above the document mean."),
    }
    if not condensed:
        metrics["Avg phonemes/char"] = (m["avg_phonemes_per_char"],
            "PPC: phonemes ÷ characters.  Lower ⇒ silent letters / "
            "unusual digraphs.")
        metrics["Orthographically deep"] = (m["orthographically_deep_words"],
            "Words flagged moderate/high by the PPC∧SPC consensus — true "
            "silent-letter or unusual-spelling hard decoders.")
    metrics_html = render_metrics(metrics)

    title = ("Surface — word length & syllables" if condensed
             else "Dimension 1 — Surface Word Level")
    return render_page(title, legend, metrics_html, body_html)
