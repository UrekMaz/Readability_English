"""UI configuration for the teacher dashboard.

Edit the flags in this file and restart the Flask app to take effect.
The flags are read once at start-up and threaded through to:

  * the Flask template context (``index.html`` /
    ``index_condensed.html``) — so reference-related elements are not
    emitted into the DOM when disabled;
  * ``window.UI_CONFIG`` in the browser — so the JS can short-circuit
    its reference rendering paths without relying on the DOM being
    present;
  * ``/api/analyze`` and ``/api/dimension`` — when ``ENABLE_REFERENCE``
    is False the server ignores any ``reference`` field in the request
    body, so a stale client cannot pollute the analysis.
"""
from __future__ import annotations

import os


# ─── Default landing mode ───────────────────────────────────────────────
#
# When True the root path ("/") serves the condensed (single-page)
# dashboard.  When False it serves the full 10-dimension dashboard.  The
# alternate view stays reachable at the opposite URL regardless of this
# setting:
#
#   USE_CONDENSED_AS_DEFAULT = True   →   "/" condensed   ·   "/full" full
#   USE_CONDENSED_AS_DEFAULT = False  →   "/" full        ·   "/condensed" condensed
USE_CONDENSED_AS_DEFAULT: bool = True


# ─── Reference text workflow ────────────────────────────────────────────
#
# Controls every reference-text surface in the UI.
#
#   True  — dashboard renders unchanged:
#             * curated + reference input boxes side by side
#             * curated + reference annotated views side by side
#             * reference trace + toggle on the radar
#             * /api/analyze processes the supplied reference text
#
#   False — every reference surface is stripped:
#             * the reference textarea is not emitted
#             * the reference annotated column is not emitted; the
#               curated annotated view expands to fill the freed space
#             * the reference radar toggle is not emitted; the radar
#               does not draw a reference trace even if a stale client
#               supplies one
#             * the curated input box takes the full input row
#             * the server drops any inbound ``reference`` field
ENABLE_REFERENCE: bool = False


# ─── AoA highlight threshold ────────────────────────────────────────────
#
# Controls when the lexical panel's AoA shading starts.  Tokens with
# normalised AoA strictly below the threshold stay un-shaded; tokens at
# or above are gradient-shaded across ``[threshold, 1] → [light, dark]``
# so the darkest cell remains the hardest word in the passage.
#
#   "absolute"     — a single threshold applies to every text
#                    regardless of the teacher's target grade.  Uses
#                    ``AOA_ABSOLUTE_THRESHOLD`` below.
#   "target_grade" — the threshold is read from
#                    ``AOA_GRADE_TO_THRESHOLD`` using the teacher's
#                    currently selected target grade.  Lower grades
#                    get a lower threshold (more words flagged); higher
#                    grades a higher threshold (only the genuinely hard
#                    words flagged).
AOA_THRESHOLD_MODE: str = "target_grade"

# Hyperparameter used when ``AOA_THRESHOLD_MODE == "absolute"``.
# A normalised AoA value in [0, 1]; 0.45 ≈ Kuperman/Brysbaert 8.4y.
AOA_ABSOLUTE_THRESHOLD: float = 0.45

# Per-target-grade thresholds (used when
# ``AOA_THRESHOLD_MODE == "target_grade"``).  Monotonically rising:
# a Grade-2 reader's "hard" word starts much earlier on the Kuperman
# scale than a Grade-8 reader's.  The right-hand comment shows the
# approximate AoA (in years) each threshold corresponds to under the
# 3y–15y clamp the dashboard uses for ``aoa_norm``.
AOA_GRADE_TO_THRESHOLD: dict[int, float] = {
    2: 0.25,   # ~ 6.0y
    3: 0.30,   # ~ 6.6y
    4: 0.37,   # ~ 7.4y
    5: 0.45,   # ~ 8.4y  (matches the previous absolute default)
    6: 0.50,   # ~ 9.0y
    7: 0.56,   # ~ 9.7y
    8: 0.62,   # ~10.4y
}


def resolve_aoa_threshold(target_grade: object) -> float:
    """Return the AoA highlight threshold to apply for a given text.

    ``target_grade`` is the teacher's selected grade (int 2-8) or
    None / any unparseable value (in which case the absolute threshold
    is used as a safe fallback).
    """
    if AOA_THRESHOLD_MODE == "target_grade":
        try:
            g = int(target_grade) if target_grade is not None else None
        except (TypeError, ValueError):
            g = None
        if g is not None and g in AOA_GRADE_TO_THRESHOLD:
            return float(AOA_GRADE_TO_THRESHOLD[g])
        # Out-of-range or missing target grade — clamp to the closest
        # populated key so the threshold stays sensible.
        if g is not None and AOA_GRADE_TO_THRESHOLD:
            grades = sorted(AOA_GRADE_TO_THRESHOLD.keys())
            g_clamped = min(max(g, grades[0]), grades[-1])
            return float(AOA_GRADE_TO_THRESHOLD[g_clamped])
    return float(AOA_ABSOLUTE_THRESHOLD)


# ─── Classifier confidence display ─────────────────────────────────────
#
# When True, the "classifier conf XX%" badge is shown in the predicted-grade
# card.  Disable for teacher-facing deployments where the ML internals are
# not meaningful to non-specialists.
SHOW_CLASSIFIER_CONFIDENCE: bool = False


# ─── Dimension gauge style ───────────────────────────────────────────────
#
# Controls the visual style of the per-dimension gauge in the left panel.
#
#   False (default) — keep the 7-dot grade strip, but shade the ±1 SD NCERT
#                     band for the target grade.  If the predicted grade falls
#                     within the band the dot is green; outside → orange/red.
#   True            — replace the dot strip with a continuous horizontal bar
#                     showing the predicted grade relative to the NCERT band.
USE_CONTINUOUS_GAUGE: bool = False


# ─── Top-issues summary card ────────────────────────────────────────────
#
# When True, a "Top Issues" card appears below the predicted-grade card,
# calling out only the dimensions that most diverge from the target grade.
# Only Sentence Complexity (D4) and Vocabulary Level (D3) are surfaced.
# On re-analysis a "What changed" summary appears as a one-liner inside
# the predicted-grade card.
SHOW_TOP_ISSUES: bool = True
SHOW_WHAT_CHANGED: bool = True


# ─── LLM Suggestion panel ───────────────────────────────────────────────────
#
# When True, a "Suggest" bar appears at the bottom of each dimension panel and
# the /api/suggest endpoint is served.  Requires dashboard/suggest/ and an API
# key in the environment (GROQ_API_KEY or GEMINI_API_KEY, read from .env
# locally or from the platform's secret store when deployed).
#
# LLM_PROVIDER: "groq"   -> GROQ_API_KEY
#               "gemini" -> GEMINI_API_KEY
ENABLE_LLM_SUGGESTIONS: bool = bool(
    int(os.environ.get("ENABLE_LLM_SUGGESTIONS", "1"))
)
LLM_PROVIDER: str = os.environ.get("LLM_PROVIDER", "groq")
# Providers retire models. If suggestions fail with "model not found", pick a
# current one from the provider's site and set LLM_MODEL in .env.
DEFAULT_LLM_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-2.5-flash",
}
LLM_MODEL: str = os.environ.get("LLM_MODEL") or DEFAULT_LLM_MODELS[LLM_PROVIDER]


def as_template_context(*, is_condensed: bool) -> dict[str, object]:
    """Return the dict that templates and JS consume.

    ``is_condensed`` is the per-route fact ("which page am I rendering
    right now"); the boolean module-level flags are the global config.
    """
    return {
        "enable_reference":              ENABLE_REFERENCE,
        "use_condensed_as_default":      USE_CONDENSED_AS_DEFAULT,
        "is_condensed":                  is_condensed,
        "aoa_threshold_mode":            AOA_THRESHOLD_MODE,
        "show_classifier_confidence":    SHOW_CLASSIFIER_CONFIDENCE,
        "use_continuous_gauge":          USE_CONTINUOUS_GAUGE,
        "show_top_issues":               SHOW_TOP_ISSUES,
        "show_what_changed":             SHOW_WHAT_CHANGED,
        "enable_llm_suggestions":        ENABLE_LLM_SUGGESTIONS,
        "llm_provider":                  LLM_PROVIDER,
        "llm_model":                     LLM_MODEL,
    }
