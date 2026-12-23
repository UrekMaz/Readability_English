# How edit suggestions work

The language model proposes wording. It never sees a grade decision and never assigns one: flagging and re-scoring are done by our own pipeline. After each accepted edit the interface asks again, using the updated story.

Code: `dashboard/suggest/` (flagging and prompts), `dashboard/web/static/llm_suggest.js` (browser side).

## The full pipeline

```
teacher clicks Generate (or accepts a suggestion)
        │
        ▼
  llm_suggest.js  ── POST /api/suggest ──▶  dashboard/web/app.py
        │                                        │
        │   { text, prompt_type, target_grade,   │
        │     free_prompt, feature_scores }      │
        │                                        ▼
        │                        prompts.generate_suggestions()
        │                                        │
        │              ┌─────────────────────────┤
        │              ▼                         │
        │      1. FLAGGING (local NLP)           │
        │         flaggers.py picks ≤5           │
        │         sentences — no LLM involved    │
        │              │                         │
        │              ▼                         │
        │      2. PROMPT ASSEMBLY                │
        │         system prompt (fixed)          │
        │         + task template                │
        │         + NCERT band block             │
        │         + flagged sentences            │
        │         + JSON schema                  │
        │              │                         │
        │              ▼                         │
        │      3. LLM CALL  (Groq / Gemini)      │
        │              │                         │
        │              ▼                         │
        │      4. PARSE JSON → suggestions       │
        ▼                                        │
  render cards ◀─────────────────────────────────┘
        │
   teacher accepts one
        │
        ▼
  textarea updated ──▶ back to the top (this is the new part)
        │
   teacher clicks Analyse ──▶ /api/analyze ──▶ radar + predicted grade
```

**The LLM never assigns a grade.** It receives the full story as read-only context plus the flagged sentences, and returns replacement text for those sentences only. The grade comes from the frozen classifier, on the next Analyse.

---

## Step 1 — flagging (this is where the interface, not the LLM, decides)

`flaggers.py` selects **at most 5 sentences**, ranked by how far they push their dimension from the NCERT band at the target grade. One selector per dimension, reusing the same feature code as the scoring pipeline:

| Prompt family | Selector | Signal used |
|---|---|---|
| `d1_*` | `flag_surface_words` | syllables per word |
| `d2_*` | `flag_morphological_complexity` | affix-family frequency per content word |
| `d3_*` | `flag_vocabulary_difficulty` | Kuperman/Brysbaert AoA over content words; named entities excluded |
| `d4_length_*` | `flag_sentence_length` | words per sentence vs the grade's NCERT mean |
| `d4_depth_*` | `flag_sentence_depth` | parse-tree height |
| `d7_*` | `flag_coherence_flow` | adjacent-sentence embedding similarity; sentence-initial connectives |

Direction (`_simplify` vs `_complexify`) selects which tail to flag. If nothing is out of band, the API returns a `message` and **no LLM call is made at all**.

---

## Step 2 — what is fed to the LLM

Two messages: a fixed system prompt, and an assembled user prompt.

### System prompt — identical for every request

```
You are a precise, surgical text editor helping a teacher adapt English stories
for Indian school students (Grades 2–8).

YOUR ROLE:
- Make LOCAL, MINIMAL edits to individual sentences — one sentence at a time.
- Target ONE specific linguistic property per request (syllables, vocabulary,
  sentence length, etc.).
- Preserve everything else exactly as written.

ABSOLUTE RULES — never violate these:
1. Do NOT change character names, place names, story events, plot, or the
   overall narrative.
2. Do NOT add new information or story elements.
3. Preserve the meaning of every sentence you edit.
4. Make the MINIMUM change needed — do not rewrite entire sentences unless a
   split/merge is explicitly requested.
5. Only touch the sentences listed in the request — leave all others unchanged.
6. Each alternative must be grammatically correct, natural-sounding English.
7. Return ONLY valid JSON — no text outside the JSON object.

SCOPE OF ALLOWED CHANGES (only what is explicitly requested):
- Word substitutions and simple addition or deletion of modifiers
- Phrase restructurings and clause additions/removals
- Sentence splitting or merging (syntactic length tasks only)
- Clause restructuring (syntactic depth tasks only)
- Connective phrases between sentences (coherence tasks only)

Do NOT change: vocabulary level when the task is about syllables; sentence
structure when the task is about vocabulary; the story topic, flow, or
characters under any circumstances.
```

The last paragraph is the load-bearing one for the paper's claim: it is what stops an edit aimed at one dimension from silently moving another.

### User prompt — assembled per request, in five parts

Built by `_build_user_prompt()`. Parts 2 and 5 are conditional.

**(1) Task template.** One of 13, chosen by `prompt_type`, with `{grade}` substituted. Example (`d3_simplify`):

```
TASK: Simplify vocabulary in the flagged sentences.
The words marked with their AoA (Age of Acquisition) scores are too
late-acquired for Grade 2.
Rules:
- Replace ONLY the flagged words — do not touch other words.
- Replacements must be simpler (lower AoA — learned earlier in childhood).
- Keep the replacement in the same grammatical form as the original.
- Provide 2–3 alternatives per sentence, ranked simplest → most complex.
- Label each: [easier] / [medium] / [harder]
- Do NOT change sentence structure, length, or syllabic complexity.
```

The 13: `d1_simplify/complexify`, `d2_simplify/complexify`, `d3_simplify/complexify`, `d4_length_simplify/complexify`, `d4_depth_simplify/complexify`, `d7_improve_flow`, `d7_add_variety`, `free`.

Two families get a numeric target injected: `d4_length_*` receives `{target_wps}`, the NCERT mean words-per-sentence at the target grade; `d4_depth_*` receives `{target_depth}` from a fixed grade→depth table (G2–3→1, G4–6→2, G7–8→3).

**(2) NCERT band block — only on `*_simplify`.** Gives the model a destination rather than just a direction: the feature's NCERT mean and ±1 SD interval at the target grade, plus the text's current value. Omitted for `complexify` and for `d7_*`/`free`.

**(3) Flagged sentences.** Per sentence: the text, the preceding sentence when there is one (context for coherence tasks), the specific offending items with their measured values, and the aggregate metrics. From the live server:

```
FLAGGED SENTENCES (edit only these):

[1] Sentence 1:
    Original: "The magnanimous gentleman perambulated to the marketplace."
    Issues: magnanimous (AoA=1.00, note: Kuperman+Brysbaert AoA ≈ 15.0y),
            perambulated (AoA=0.98, note: ≈ 14.8y),
            marketplace (AoA=0.49, note: ≈ 8.9y)
    Metrics: aoa_threshold_for_grade=0.37, hard_word_count=3,
             content_word_count=4
```

**(4) Free-prompt text**, if `prompt_type == "free"` — substituted into the `free` template, which keeps the same "minimal changes, no story content" constraints.

**(5) Output contract.**

```
Provide exactly 2–3 alternatives for each flagged sentence.
Return JSON with structure: {"suggestions": [{"sentence_index": <int>,
"original": "<str>", "rationale": "<str>", "alternatives": ["<str>", ...]}, ...]}
```

> The complete assembled prompt is returned in every API response as `prompt_debug` — the fastest way to see exactly what was sent for any given click.

---

## Step 3 — the call

Provider and model come from `dashboard/web/ui_config.py`: `groq` with `openai/gpt-oss-120b` by default, or Gemini. Until December 2026 the interface used `llama-3.3-70b-versatile`, which Groq no longer offers, so suggestions may read differently from earlier examples. Keys are read server-side from `.env` (`GROQ_API_KEY` / `GEMINI_API_KEY`); if the key is missing the API returns an error rather than calling out.

Note this is **not** the same model as baseline B9 in the paper (Gemma-3-4B-it). B9 measures whether a prompted LLM can *predict* grade; this is a different system that *proposes edits* under constraints. Worth keeping distinct in the writing.

---

## Step 4 — back in the UI

Each suggestion becomes a card: original sentence, rationale, 2–3 radio-selectable alternatives with a word-level diff, and Accept / Skip.

- **Accept** substitutes the chosen alternative into the textarea, then re-generates against the updated text (the new behaviour).
- **Skip** marks the card and leaves the text alone.
- Neither changes any score. The predicted grade and radar move only when the teacher presses **Analyse**, which re-runs the full feature pipeline and the frozen classifier.

That separation is the design's core claim: **the language model proposes, the classifier disposes.**
