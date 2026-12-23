"""Prompt templates and LLM API integration for sentence-level suggestions.

Supports two providers:
  "groq"   — Groq API  (default; GROQ_API_KEY in .env)
  "gemini" — Gemini API (GEMINI_API_KEY in .env)

Provider and model are read from dashboard.web.ui_config (LLM_PROVIDER / LLM_MODEL)
and can be overridden per-call.

Public surface:
    generate_suggestions(text, prompt_type, target_grade, free_prompt,
                         feature_scores, api_key, provider, model) -> dict
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

# Load .env if available (GEMINI_API_KEY lives there)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .flaggers import (
    FlaggedSentence,
    flag_coherence_flow,
    flag_morphological_complexity,
    flag_sentence_depth,
    flag_sentence_length,
    flag_surface_words,
    flag_vocabulary_difficulty,
)


# ─── System prompt ────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a precise, surgical text editor helping a teacher adapt English stories for Indian school students (Grades 2–8).

YOUR ROLE:
- Make LOCAL, MINIMAL edits to individual sentences — one sentence at a time.
- Target ONE specific linguistic property per request (syllables, vocabulary, sentence length, etc.).
- Preserve everything else exactly as written.

You are given the FULL STORY as read-only context so that your edits stay
coherent with what comes before and after: pronoun antecedents, character and
place names, repeated wording, and the flow into the next sentence. Use it to
judge whether a replacement reads naturally in place. You must NOT rewrite it.
Only the sentences listed under FLAGGED SENTENCES may be edited, and your output
must contain nothing else.

ABSOLUTE RULES — never violate these:
1. Do NOT change character names, place names, story events, plot, or the overall narrative.
2. Do NOT add new information or story elements.
3. Preserve the meaning of every sentence you edit.
4. Make the MINIMUM change needed — do not rewrite entire sentences unless a split/merge is explicitly requested.
5. Only touch the sentences listed under FLAGGED SENTENCES.  Every other
   sentence is read-only context: never return it, never rewrite it, and never
   return the story as a whole.
6. Each alternative must be grammatically correct, natural-sounding English.
7. Return ONLY valid JSON — no text outside the JSON object.

SCOPE OF ALLOWED CHANGES (only what is explicitly requested):
- Word substitutions and simple addition or deletion of modifiers (shorter/longer, simpler/richer, fewer/more morphemes)
- Phrase restructurings and clause additions/removals
- Sentence splitting or merging (syntactic length tasks only)
- Clause restructuring (syntactic depth tasks only)
- Connective phrases between sentences (coherence tasks only)

Do NOT change: vocabulary level when the task is about syllables; sentence structure when the task is about vocabulary; the story topic, flow, or characters under any circumstances.
"""

# ─── Per-prompt-type task instructions ───────────────────────────────────────

_TASKS: dict[str, str] = {

"d1_simplify": """TASK: Reduce syllabic complexity of the flagged sentences.
Replace polysyllabic words (3+ syllables) with shorter alternatives.
Rules:
- Replacements must have FEWER syllables than the original word.
- The replacement must be familiar to a Grade {grade} student.
- Do NOT change proper nouns, technical terms, or place names.
- Prefer word-for-word substitution; do not restructure the sentence.
- Do NOT alter sentence length, vocabulary level (AoA), or grammar.""",

"d1_complexify": """TASK: Increase syllabic complexity of the flagged sentences.
Replace short monosyllabic/bisyllabic content words with slightly longer alternatives.
Rules:
- Replacements must have MORE syllables than the original word.
- Still appropriate and comprehensible for a Grade {grade} student.
- Prefer word-for-word substitution.
- Do NOT make the text sound artificially formal or change the register.""",

"d2_simplify": """TASK: Reduce morphological complexity of the flagged sentences.
Replace words with many affixes or nominalizations with simpler everyday forms.
Examples: "administration" → "management"; "unfortunately" → "sadly"; "impossibility" → "impossibility" → "no way to do it".
Rules:
- Replacements must have a simpler word structure (fewer prefixes/suffixes).
- The replacement should be a form regularly encountered by Grade {grade} students.
- Do NOT change vocabulary difficulty (AoA), sentence length, or syntax.""",

"d2_complexify": """TASK: Increase morphological complexity of the flagged sentences.
Replace simple root words with derived forms using appropriate affixes.
Examples: "say" → "announce"; "use" → "utilize"; "hard" → "difficult"; "make" → "create".
Rules:
- Derived forms must be comprehensible for a Grade {grade} student.
- The new words should feel natural in context.
- Do NOT add more than two morphologically richer words per sentence.
- Do NOT change vocabulary AoA drastically or alter sentence structure.""",

"d3_simplify": """TASK: Simplify vocabulary in the flagged sentences.
The words marked with their AoA (Age of Acquisition) scores are too late-acquired for Grade {grade}.
Rules:
- Replace ONLY the flagged words — do not touch other words.
- Replacements must be simpler (lower AoA — learned earlier in childhood).
- Keep the replacement in the same grammatical form as the original (same tense, number, etc.).
- Provide 2–3 alternatives per sentence, ranked simplest → most complex.
- Label each: [easier] / [medium] / [harder] — so the teacher can choose.
- Do NOT change sentence structure, length, or syllabic complexity.""",

"d3_complexify": """TASK: Enrich vocabulary in the flagged sentences.
The sentences use basic vocabulary that can be upgraded for Grade {grade} readers.
Rules:
- Replace simple words with more expressive, varied alternatives.
- The replacements should be slightly later-acquired but still comprehensible for Grade {grade}.
- Avoid jargon, technical or very formal words.
- Provide 2–3 alternatives ranked simplest → most complex with labels [easier] / [medium] / [harder].
- Do NOT change sentence structure or syllabic complexity beyond the word substitution.""",

"d4_length_simplify": """TASK: Shorten the flagged sentences by SPLITTING them.
The sentences are longer than appropriate for Grade {grade} (typically ≤ {target_wps} words/sentence).
Rules:
- Split ONE long sentence into EXACTLY TWO shorter sentences.
- ALL original information must appear in one of the two resulting sentences — nothing cut.
- Split at a natural clause boundary (where a comma, conjunction, or relative clause exists).
- Each resulting sentence must be complete and grammatically correct.
- Do NOT split mid-phrase or between subject and verb.
- Do NOT change vocabulary difficulty or add new content.""",

"d4_length_complexify": """TASK: Lengthen the flagged sentences.
The sentences are shorter than typical for Grade {grade} (target ≈ {target_wps} words/sentence).
Rules:
- Either merge two adjacent short sentences with a conjunctive phrase,
  OR add ONE relevant subordinate/relative clause to the existing sentence.
- Do NOT add new story events — the added clause must reference existing content.
- The resulting sentence must still be readable, not a run-on.
- Do NOT change vocabulary difficulty.""",

"d4_depth_simplify": """TASK: Simplify the grammatical structure of the flagged sentences.
The sentences have deeply nested clauses (depth {target_depth}+) too complex for Grade {grade}.
Rules:
- Reduce clause depth by splitting embedded clauses into separate sentences,
  OR converting subordinate clauses to simpler coordinate structures.
- Example: "The boy, who had been waiting since morning, finally saw his friend."
  → "The boy had been waiting since morning. He finally saw his friend."
- ALL original meaning must be preserved across the resulting sentences.
- Do NOT change vocabulary level.""",

"d4_depth_complexify": """TASK: Add grammatical complexity to the flagged sentences.
Convert simple sentences into slightly more complex structures for Grade {grade}.
Rules:
- Add ONE subordinate or relative clause to the sentence.
- The clause must add plausible contextual detail, NOT invent new story events.
- Example: "The girl ran home." → "The girl, who was afraid of the dark, ran home quickly."
- The resulting sentence must still be readable.
- Do NOT change vocabulary level beyond adding the clause.""",

"d7_improve_flow": """TASK: Improve coherence between the flagged sentence pairs.
The transition from the first to the second sentence feels abrupt (low cosine similarity).
Rules:
- Modify ONLY the second sentence of each pair.
- Add a connecting phrase at the START of the second sentence (before its subject),
  OR rewrite the opening of the second sentence to reference the first.
- Appropriate connectives: "However,", "Because of this,", "Meanwhile,", "As a result,",
  "This made", "Despite this,", "Seeing this,", "At the same time,", etc.
- Do NOT change the first sentence.
- Do NOT change story content — only improve the linguistic bridge.
- Direct speech transitions ("She said." / "\"I love dogs.\"") are intentionally low-similarity
  and should NOT be changed.""",

"d7_add_variety": """TASK: Replace over-explicit simple connectives with more sophisticated transitions.
The flagged sentences begin with simple, repetitive connectives ("and", "so", "but", "then").
Rules:
- Replace the opening connective with a more precise or implicit transition.
- The new transition should make the reader infer the logical relationship rather than stating it.
- Appropriate for Grade {grade} readers who can handle slightly more implicit cohesion.
- Do NOT change the body of the sentence — only the connective opening.
- Do NOT alter sentence structure or vocabulary beyond the connective.""",

"free": """TASK (teacher-specified):
{free_prompt}

Rules:
- Stay strictly within the scope of the task above.
- Make MINIMAL changes — do not rewrite unless the task requires it.
- Do NOT change story content, character names, or plot.
- Changes must feel natural and well-integrated into the existing text.""",
}


# ─── NCERT band context block ─────────────────────────────────────────────────


def _ncert_context_block(
    feature_code: str,
    target_grade: int,
    current_value: Optional[float],
) -> str:
    """Return a brief NCERT context paragraph for the LLM.

    Only included when the direction is "toward target grade" (down-simplify or
    up-complexify for a below-band text) so the LLM has a concrete destination.
    """
    try:
        from dashboard.feature_scoring import get_feature_scorer
        scorer = get_feature_scorer()
        band = scorer.ncert_band(feature_code, target_grade)
        if band is None:
            return ""
        lo, mean, hi = band["lo"], band["mean"], band["hi"]
        _LABELS: dict[str, str] = {
            "a_syll_pw":   "average syllables per word",
            "a_word_ps":   "average words per sentence",
            "as_TreeH_C":  "average parse-tree depth per sentence",
            "aoa_composite": "Age-of-Acquisition score (0 = easy, 1 = hard)",
            "perc_more_freq_words_morpho_family_affix_per_cw":
                "morphological familiarity (lower = more familiar/simpler)",
        }
        label = _LABELS.get(feature_code, feature_code)
        lines = [
            f"NCERT CONTEXT FOR GRADE {target_grade}:",
            f"  Feature measured: {label}",
            f"  Typical range: {lo:.2f} – {hi:.2f}  (mean {mean:.2f})",
        ]
        if current_value is not None:
            lines.append(f"  Current text value: {current_value:.2f}")
            if current_value > hi:
                lines.append(
                    "  → Text is ABOVE the target range. "
                    "Your edits should nudge it downward incrementally.")
            elif current_value < lo:
                lines.append(
                    "  → Text is BELOW the target range. "
                    "Your edits should nudge it upward incrementally.")
            else:
                lines.append(
                    "  → Text is already within the target range. "
                    "Apply changes conservatively — small nudges only.")
        lines.append(
            "  Note: Focus on LINGUISTIC QUALITY, not hitting exact numbers. "
            "These values are context only."
        )
        return "\n".join(lines)
    except Exception:
        return ""


# ─── Prompt builder ───────────────────────────────────────────────────────────


# Maps prompt_type → (feature_code, include_ncert_context_when_going_down)
_FEATURE_MAP: dict[str, Optional[str]] = {
    "d1_simplify":          "a_syll_pw",
    "d1_complexify":        "a_syll_pw",
    "d2_simplify":          "perc_more_freq_words_morpho_family_affix_per_cw",
    "d2_complexify":        "perc_more_freq_words_morpho_family_affix_per_cw",
    "d3_simplify":          "aoa_composite",
    "d3_complexify":        "aoa_composite",
    "d4_length_simplify":   "a_word_ps",
    "d4_length_complexify": "a_word_ps",
    "d4_depth_simplify":    "as_TreeH_C",
    "d4_depth_complexify":  "as_TreeH_C",
    "d7_improve_flow":      None,
    "d7_add_variety":       None,
    "free":                 None,
}


def _story_context_block(text: str) -> str:
    """The whole story verbatim, marked read-only.

    Deliberately unnumbered.  ``FlaggedSentence.sentence_index`` is not a single
    canonical index: D1/D2/D3 number sentences by grouping word tokens (so
    repeated sentences collapse), while D4 and D7 index their own analyzer
    output.  Numbering this block would therefore risk labelling the wrong
    sentence as the edit target.  The FLAGGED SENTENCES section below already
    quotes each target verbatim, which the model can locate by text.
    """
    text = (text or "").strip()
    if not text:
        return ""
    return ("FULL STORY (read-only context — do NOT edit, rewrite, or return "
            "any of it):\n\"\"\"\n" + text + "\n\"\"\"")


def _build_user_prompt(
    flagged: list[FlaggedSentence],
    prompt_type: str,
    target_grade: int,
    free_prompt: str = "",
    feature_scores: Optional[dict] = None,
    full_text: str = "",
) -> str:
    task = _TASKS.get(prompt_type, "")
    task = task.replace("{grade}", str(target_grade))
    task = task.replace("{free_prompt}", free_prompt or "(no teacher instruction provided)")

    # Inject grade-specific sentence-length targets for D4 tasks
    if "d4_length" in prompt_type:
        from .flaggers import _grade_mean
        wps = _grade_mean("a_word_ps", target_grade)
        task = task.replace("{target_wps}", str(int(round(wps))))

    # Inject depth threshold for D4 depth tasks
    if "d4_depth" in prompt_type:
        _DEPTH = {2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3}
        task = task.replace("{target_depth}", str(_DEPTH.get(target_grade, 2)))

    # NCERT band context — only for simplify variants (going toward target band)
    feat_code = _FEATURE_MAP.get(prompt_type)
    ncert_block = ""
    if feat_code and prompt_type.endswith("_simplify"):
        current_val: Optional[float] = None
        if feature_scores:
            entry = (feature_scores or {}).get(feat_code, {})
            if isinstance(entry, dict):
                current_val = entry.get("raw_value")
        ncert_block = _ncert_context_block(feat_code, target_grade, current_val)

    # Story first as read-only context, then the task and its targets, so the
    # constraints sit closest to the point of generation.
    parts: list[str] = []
    story_block = _story_context_block(full_text)
    if story_block:
        parts += [story_block, ""]
    parts.append(task)
    if ncert_block:
        parts += ["", ncert_block]

    parts += ["", "FLAGGED SENTENCES (edit only these):"]
    for n, fs in enumerate(flagged, 1):
        # Exactly one identifier per target.  Printing both an ordinal and the
        # story position made the model return the ordinal as "sentence_index",
        # which silently mispaired originals with alternatives.
        parts.append(f"\n[id={n}]")
        parts.append(f'    Original: "{fs.sentence}"')
        if fs.context_before:
            parts.append(f'    Preceding sentence: "{fs.context_before}"')
        if fs.flagged_items:
            parts.append(f"    Issues: {', '.join(fs.flagged_items)}")
        if fs.feature_values:
            fv = ", ".join(f"{k}={v}" for k, v in fs.feature_values.items())
            parts.append(f"    Metrics: {fv}")

    parts += [
        "",
        "Provide exactly 2–3 alternatives for each flagged sentence.",
        'Return JSON with structure: {"suggestions": [{"id": <the id= number of '
        'the sentence you edited>, "original": "<that sentence, copied exactly>", '
        '"rationale": "<str>", "alternatives": ["<str>", ...]}, ...]}',
        'Copy "original" verbatim from the FLAGGED SENTENCES block, and make sure '
        'every alternative you list is a rewrite of that same sentence.',
    ]
    return "\n".join(parts)


# ─── Groq API call ───────────────────────────────────────────────────────────


def _call_groq(user_prompt: str, model: str, api_key: str) -> dict:
    try:
        import groq as groq_sdk  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError(
            "groq is not installed.  Run: pip install groq"
        ) from exc

    client = groq_sdk.Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.35,
        max_tokens=2048,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


# ─── Gemini API call ──────────────────────────────────────────────────────────


def _call_gemini(user_prompt: str, model: str, api_key: str) -> dict:
    try:
        from google import genai                       # type: ignore[import]
        from google.genai import types as genai_types  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. "
            "Run: pip install 'google-genai>=1.0'"
        ) from exc

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=genai_types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.35,
            max_output_tokens=2048,
        ),
    )
    return json.loads(response.text)


# ─── Flagger dispatch ─────────────────────────────────────────────────────────


def _get_flagged(text: str, prompt_type: str, target_grade: int) -> list[FlaggedSentence]:
    """Run the appropriate NLP flagger for the given prompt_type."""
    if prompt_type in ("d1_simplify", "d1_complexify"):
        return flag_surface_words(
            text, "down" if prompt_type.endswith("_simplify") else "up", target_grade)

    if prompt_type in ("d2_simplify", "d2_complexify"):
        return flag_morphological_complexity(
            text, "down" if prompt_type.endswith("_simplify") else "up", target_grade)

    if prompt_type in ("d3_simplify", "d3_complexify"):
        return flag_vocabulary_difficulty(
            text, "down" if prompt_type.endswith("_simplify") else "up", target_grade)

    if prompt_type in ("d4_length_simplify", "d4_length_complexify"):
        return flag_sentence_length(
            text, "down" if prompt_type.endswith("_simplify") else "up", target_grade)

    if prompt_type in ("d4_depth_simplify", "d4_depth_complexify"):
        return flag_sentence_depth(
            text, "down" if prompt_type.endswith("_simplify") else "up", target_grade)

    if prompt_type == "d7_improve_flow":
        return flag_coherence_flow(text, "down")

    if prompt_type == "d7_add_variety":
        return flag_coherence_flow(text, "up")

    if prompt_type == "free":
        # For free prompts use all sentences (max 8)
        from dashboard.nlp import get_spacy
        nlp = get_spacy()
        doc = nlp(text)
        return [
            FlaggedSentence(
                sentence_index=i,
                sentence=s.text.strip(),
                flagged_items=[],
                severity=0.5,
            )
            for i, s in enumerate(doc.sents)
            if s.text.strip()
        ][:8]

    return []


# ─── Public API ───────────────────────────────────────────────────────────────


def _validate_suggestions(
    raw: object,
    flagged: list[FlaggedSentence],
    text: str,
) -> tuple[list[dict], int]:
    """Keep only suggestions that target a flagged sentence, and re-anchor them.

    Now that the model sees the whole story it could, in principle, return an
    edit for a sentence nobody asked about, or paraphrase the sentence it was
    given.  Either breaks the front end, which locates the edit site by finding
    ``original`` verbatim in the textarea.  So:

      * drop anything whose ``sentence_index`` was not flagged;
      * overwrite ``original`` with the flagger's exact sentence text, which is
        by construction a substring of ``text``;
      * keep only non-empty string alternatives that actually differ from the
        original (this also discards the ``"#"`` / ``["easier"]`` artefacts the
        label-ranking templates provoke).

    Returns (kept, dropped_count).
    """
    if not isinstance(raw, list):
        return [], 0

    def norm(s: str) -> str:
        return " ".join((s or "").lower().split()).strip(" .,!?;:\"'")

    by_norm = {norm(fs.sentence): fs for fs in flagged}
    kept: list[dict] = []
    dropped = 0

    for item in raw:
        if not isinstance(item, dict):
            dropped += 1
            continue

        # Resolve which flagged sentence this is about.  The echoed text is the
        # more trustworthy signal, since it travels with the alternatives; the
        # id= ordinal is the fallback.
        fs = by_norm.get(norm(item.get("original", "")))
        if fs is None:
            try:
                n = int(item.get("id", item.get("sentence_index")))
                if 1 <= n <= len(flagged):
                    fs = flagged[n - 1]
            except (TypeError, ValueError):
                fs = None
        if fs is None or fs.sentence.strip() not in text:
            dropped += 1
            continue

        alts, seen = [], set()
        for a in item.get("alternatives") or []:
            if not isinstance(a, str):
                continue
            # Some models keep the ranking label in the text; accepting the
            # suggestion would paste it into the story.
            a = re.sub(r"^\s*\[(easier|medium|harder)\]\s*", "", a, flags=re.I).strip()
            if len(a) < 2 or a == fs.sentence.strip() or a in seen:
                continue
            seen.add(a)
            alts.append(a)
        if not alts:
            dropped += 1
            continue

        kept.append({
            "sentence_index": fs.sentence_index,
            "original": fs.sentence.strip(),   # re-anchored, not the model's echo
            "rationale": str(item.get("rationale") or "").strip(),
            "alternatives": alts[:3],
        })

    return kept, dropped


def generate_suggestions(
    text: str,
    prompt_type: str,
    target_grade: int,
    free_prompt: str = "",
    feature_scores: Optional[dict] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """Run NLP flagging → build prompt → call LLM → return structured results.

    provider/model default to ui_config.LLM_PROVIDER / LLM_MODEL if not given.

    Returns a dict with keys:
        suggestions    list[dict]   one entry per flagged sentence
        flagged_count  int
        prompt_debug   str          the full user prompt (transparency)
        provider_used  str
        model_used     str
        error          str|None
    """
    # Resolve provider + model from ui_config if not overridden
    if provider is None:
        try:
            from dashboard.web.ui_config import LLM_PROVIDER
            provider = LLM_PROVIDER
        except Exception:
            provider = "groq"
    if model is None:
        from dashboard.web.ui_config import DEFAULT_LLM_MODELS, LLM_MODEL, LLM_PROVIDER
        model = LLM_MODEL if provider == LLM_PROVIDER else DEFAULT_LLM_MODELS[provider]

    # Resolve API key from .env based on provider
    if api_key is None:
        env_var = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
        api_key = os.environ.get(env_var, "")
    if not api_key:
        env_var = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
        return {
            "suggestions": [],
            "flagged_count": 0,
            "error": (
                f"{env_var} is not set.  "
                "Add it to the .env file and restart the server."
            ),
        }

    flagged = _get_flagged(text, prompt_type, target_grade)
    if not flagged:
        return {
            "suggestions": [],
            "flagged_count": 0,
            "provider_used": provider,
            "model_used": model,
            "message": (
                "No sentences needed editing for this criterion at "
                f"Grade {target_grade}."
            ),
        }

    user_prompt = _build_user_prompt(
        flagged, prompt_type, target_grade, free_prompt, feature_scores,
        full_text=text,
    )

    try:
        if provider == "groq":
            result = _call_groq(user_prompt, model, api_key)
        else:
            result = _call_gemini(user_prompt, model, api_key)
    except Exception as exc:
        return {
            "suggestions": [],
            "flagged_count": len(flagged),
            "error": f"{provider.title()} API error: {exc}",
            "prompt_debug": user_prompt,
            "provider_used": provider,
            "model_used": model,
        }

    kept, dropped = _validate_suggestions(result.get("suggestions", []), flagged, text)
    out = {
        "suggestions": kept,
        "flagged_count": len(flagged),
        "prompt_debug": user_prompt,
        "provider_used": provider,
        "model_used": model,
    }
    if dropped:
        out["dropped_count"] = dropped
    return out
