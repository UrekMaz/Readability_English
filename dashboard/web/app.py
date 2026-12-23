"""Flask app that serves the teacher-facing readability dashboard.

Run with:
    cd "Teacher's Dashboard"
    python -m dashboard
or:
    FLASK_APP=dashboard.web.app flask run --debug

The Flask app reuses every dimension's existing `analyze` and `render`
functions from `dashboard.dimensions.*` (single source of truth for the
NLP logic).  The frontend (templates/index.html + static/dashboard.js)
renders the three-pane layout and embeds each dimension's HTML into
the right-side drawer on click.
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

# Load .env at startup so GEMINI_API_KEY is available via os.environ
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Environment sanity check
# ---------------------------------------------------------------------------
# D6/D7/D8/D9 use fastcoref + sentence-transformers which transitively
# require torch>=2.1 (for `torch.compiler`).  If the dashboard is launched
# with the wrong Python (e.g. system Python with torch 2.0.x), those
# dimensions crash with a confusing AttributeError.  Catch this once up
# front and render a clear notice.

_ENV_OK: bool = True
_ENV_ERROR: str = ""

try:
    import torch as _torch  # noqa: F401
    if not hasattr(_torch, "compiler"):
        _ENV_OK = False
        _ENV_ERROR = (
            f"torch {_torch.__version__} is missing torch.compiler "
            "(need >=2.1). D6/D7/D8/D9 will fail.\n"
            f"You are running:  {sys.executable}\n"
            "Use the project venv instead:\n"
            "  uv run python -m dashboard"
        )
except ImportError as e:
    _ENV_OK = False
    _ENV_ERROR = f"torch is not installed in this Python ({sys.executable}): {e}"

if not _ENV_OK:
    print("=" * 72, file=sys.stderr)
    print("[dashboard] ENVIRONMENT WARNING", file=sys.stderr)
    print(_ENV_ERROR, file=sys.stderr)
    print("=" * 72, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Background warm-up of heavy models (TRF NER for D6/D8) so the first click
# on a D6/D8 tab is not a 12-second wait.  Runs in a daemon thread so it
# does not delay app boot.
# ---------------------------------------------------------------------------
def _warmup_models() -> None:
    """Load EVERY slow on-first-call resource so the user's tweak-and-see
    loop stays snappy.  Without this the first click on each dim incurs
    seconds-to-minutes of model/DB initialisation (MorphoLex is ~50 s
    on this venv).

    Warms (best-effort; any failure is logged and skipped):
      * TRF NER pipeline               (D3 first-call, json_export NER)
      * sentence-transformer MiniLM    (D7, json_export coherence)
      * MorphoLex via morphemes pkg    (D2 — biggest offender)
      * CEFR analyzer + Oxford vocab   (D3)
      * Brysbaert + Kuperman + Dale-Chall lists (D3)
      * espeak-ng phonemizer pipeline  (D1)
      * Radar pipeline                 (LingFeat / LFTK / TAMMI +
                                        FeatureScorer + GradeClassifier)
      * Run every condensed dim's analyze() on a short text so any
        remaining first-call init is paid here, not on the next request.
    """
    def _step(name, fn):
        try:
            fn()
            print(f"[warmup] {name} ok", file=sys.stderr, flush=True)
        except Exception as e:                         # pragma: no cover
            print(f"[warmup] {name} FAILED ({type(e).__name__}: {e})",
                  file=sys.stderr, flush=True)

    def _trf():
        from dashboard.nlp import get_spacy_ner
        get_spacy_ner()("Warm up.")
    _step("spaCy TRF NER", _trf)

    def _sbert():
        from dashboard.nlp import get_sentence_transformer
        get_sentence_transformer().encode(["Warm up."],
                                          show_progress_bar=False)
    _step("sentence-transformer", _sbert)

    def _radar():
        from dashboard.feature_extractor import get_extractor
        from dashboard.feature_scoring import get_feature_scorer
        from dashboard.grade_classifier import get_classifier
        get_feature_scorer(); get_classifier()
        get_extractor().extract("The cat sat on the mat.")
    _step("radar pipeline (LingFeat / LFTK / TAMMI / NCERT / RF)", _radar)

    # Short text exercising every D1..D7 + D10 cold path.  Each .analyze()
    # call also primes its dim-specific resources (MorphoLex for D2,
    # espeak phonemizer for D1, fastcoref for D6, CEFR+Oxford for D3,
    # sbert for D7…).
    SAMPLE = ("The cats walked carefully through the quiet garden. "
              "Their grandmother smiled at the small mango tree. "
              "She was happy and proud.")

    def _per_dim_warmup():
        import importlib
        condensed_mods = [
            spec["module"]
            for spec in CONDENSED_DIMENSIONS.values()
            if spec.get("module") is not None
        ]
        for mod_name in condensed_mods:
            mod = importlib.import_module(mod_name)
            try:
                mod.analyze(SAMPLE)
            except Exception as e:
                print(f"[warmup]   {mod_name}.analyze failed: "
                      f"{type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)
        # Also pre-compute D10 NCERT bands while we're warming up.
        try:
            _get_d10_ncert_bands()
        except Exception as e:
            print(f"[warmup]   D10 bands failed: {e}", file=sys.stderr, flush=True)
    _step("per-dim analyzers (condensed set only) + D10 NCERT bands",
          _per_dim_warmup)

    print("[warmup] complete", file=sys.stderr, flush=True)


if _ENV_OK and not os.environ.get("DASHBOARD_NO_WARMUP"):
    threading.Thread(target=_warmup_models, daemon=True,
                     name="dashboard-warmup").start()


# ---------------------------------------------------------------------------
# Dimension registry — each entry maps an id used in the JSON API to the
# module that supplies `analyze(text)` and `render(text, analysis)`.
# ---------------------------------------------------------------------------
DIMENSIONS: dict[str, dict[str, str]] = {
    "D1":  {"module": "dashboard.dimensions.d1_surface",
            "label": "D1 Surface",     "sub": "word length · syllables",
            "tip": "Surface decoding: how hard each word is to sound out."},
    "D2":  {"module": "dashboard.dimensions.d2_morphology",
            "label": "D2 Morphology",  "sub": "morpheme count · affixes",
            "tip": "Word building blocks: prefixes, roots, suffixes."},
    "D3":  {"module": "dashboard.dimensions.d3_lexical",
            "label": "D3 Lexical",     "sub": "word freq · difficult words · vocab band",
            "tip": "Vocabulary difficulty: how abstract, rare, or off-list "
                   "the words are."},
    "D4":  {"module": "dashboard.dimensions.d4_syntactic",
            "label": "D4 Syntactic",   "sub": "sentence length · clauses",
            "tip": "Sentence complexity: length, clause nesting, embedded structures."},
    "D7":  {"module": "dashboard.dimensions.d7_coherence",
            "label": "D7 Coherence",   "sub": "sent-to-sent similarity · topic",
            "tip": "How smoothly meaning flows between sentences."},
    "D10": {"module": None,
            "label": "D10 Readability formulae", "sub": "FK · SMOG · Coleman-Liau",
            "tip": "Classical readability formulas (Flesch-Kincaid, SMOG, ARI, Dale-Chall)."},
}


_MOD_CACHE: dict[str, Any] = {}


def _load_module(dotted: str):
    if dotted not in _MOD_CACHE:
        _MOD_CACHE[dotted] = importlib.import_module(dotted)
    return _MOD_CACHE[dotted]


def _is_env_error(e: BaseException, tb: str) -> bool:
    """Did this exception come from a torch/transformers env mismatch?"""
    if isinstance(e, AttributeError) and "torch.compiler" in str(e):
        return True
    needles = (
        "module 'torch' has no attribute 'compiler'",
        "from fastcoref",
        "from sentence_transformers",
        "from transformers",
    )
    return any(n in tb for n in needles) and isinstance(e, (AttributeError,
                                                            ImportError,
                                                            ModuleNotFoundError))


def _render_dimension(dim_id: str, text: str,
                      view: str | None = None,
                      condensed: bool = False,
                      target_grade: int | None = None,
                      prev_metrics: dict | None = None) -> dict[str, Any]:
    """Run a dimension's analyze + render and return both.

    ``view`` is dimension-specific (D3 honours ``cefr`` / ``difficult_words`` /
    ``band`` / ``dale_chall``; other dimensions ignore it).
    ``condensed`` is a uniform flag — modules that accept it strip
    advanced channels.  Passed via the ``?condensed=1`` query param.
    ``target_grade`` is the teacher's selected grade; threaded through
    for future per-grade concreteness threshold policies.
    """
    spec = DIMENSIONS[dim_id]
    if spec["module"] is None:
        return _render_d10(text, target_grade=target_grade,
                           prev_metrics=prev_metrics)
    mod = _load_module(spec["module"])
    analysis = mod.analyze(text)
    # Pass only the kwargs the renderer actually accepts.
    import inspect
    sig = inspect.signature(mod.render)
    kwargs: dict[str, Any] = {}
    if view and "view" in sig.parameters:
        kwargs["view"] = view
    if condensed and "condensed" in sig.parameters:
        kwargs["condensed"] = True
    if target_grade is not None and "target_grade" in sig.parameters:
        kwargs["target_grade"] = target_grade
    html = mod.render(text, analysis, **kwargs)
    return {"html": html, "metrics": analysis.get("metrics", {})}


# ---------------------------------------------------------------------------
# D10 — classical readability formulae (textstat wrapper, with fallback).
# ---------------------------------------------------------------------------

def _render_d10(text: str,
               target_grade: int | None = None,
               prev_metrics: dict | None = None) -> dict[str, Any]:
    scores = _compute_d10_metrics(text)
    if not scores:
        html = ('<div style="font-family:-apple-system,sans-serif;padding:14px;">'
                '<p style="color:#c33;">textstat unavailable.</p></div>')
        return {"html": html, "metrics": {}}

    grade_bands = _get_d10_ncert_bands().get(target_grade, {}) if target_grade else {}

    cards: list[str] = []
    for name, val in scores.items():
        direction_up = _D10_DIRECTION_UP.get(name, True)
        rng = _D10_RANGES.get(name, "")

        # Delta from previous analysis.
        delta_html = ""
        if prev_metrics and name in prev_metrics:
            delta = val - prev_metrics[name]
            if abs(delta) >= 0.05:
                # Green if moving in the easier direction, red if harder.
                good = (direction_up and delta < 0) or (not direction_up and delta > 0)
                col = "#5cb85c" if good else "#e87b6b"
                sign = "+" if delta > 0 else ""
                delta_html = (f'<span style="color:{col};font-size:12px;'
                              f'margin-left:8px;font-weight:600;">'
                              f'{sign}{delta:.1f}</span>')

        # NCERT band for target grade.
        band_html = ""
        band = grade_bands.get(name)
        if band:
            m, sd = band["mean"], band["sd"]
            band_html = (
                f'<div style="font-size:11px;color:#888;margin-top:4px;'
                f'border-top:1px solid #eee;padding-top:4px;">'
                f'NCERT G{target_grade}: {m:.1f} ± {sd:.1f}</div>'
            )

        cards.append(
            f'<div style="display:inline-block;min-width:210px;padding:10px 14px;'
            f'margin:4px 6px 4px 0;background:#fff;border:1px solid #e0e0e0;'
            f'border-radius:8px;vertical-align:top;">'
            f'<div style="font-size:11px;color:#777;text-transform:uppercase;'
            f'letter-spacing:.5px;margin-bottom:2px;">{name}</div>'
            f'<div style="font-size:20px;font-weight:700;color:#222;">'
            f'{val}{delta_html}</div>'
            f'<div style="font-size:11px;color:#aaa;margin-top:2px;">{rng}</div>'
            f'{band_html}'
            f'</div>'
        )

    target_note = (f" — NCERT Grade {target_grade} bands shown" if target_grade
                   else "")
    html = (
        '<div style="font-family:-apple-system,sans-serif;">'
        '<h3 style="margin:0 0 4px 0;">Standard Readability Formulae</h3>'
        f'<p style="font-size:12px;color:#999;margin:0 0 10px 0;">'
        f'Calibrated on US/UK English — use as reference only; '
        f'may not reflect NCERT grade placement for Indian L2 learners.'
        f'{target_note}</p>'
        + "".join(cards) +
        '</div>'
    )
    return {"html": html, "metrics": scores}


# ---------------------------------------------------------------------------
# Flask wiring
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__,
            template_folder=str(BASE_DIR / "templates"),
            static_folder=str(BASE_DIR / "static"))
# Preserve dict insertion order in JSON responses — the condensed radar
# relies on per-feature payload order matching RADAR_FEATURES (Surface,
# Morphology, Lexical, ...).  Without this, Flask sorts keys
# alphabetically and the radar axis grouping is scrambled.
app.json.sort_keys = False


from .ui_config import (
    ENABLE_REFERENCE,
    USE_CONDENSED_AS_DEFAULT,
    as_template_context,
)


# ---------------------------------------------------------------------------
# Swagger UI — served at /docs; reads spec from /static/openapi.json
# ---------------------------------------------------------------------------
try:
    from flask_swagger_ui import get_swaggerui_blueprint as _get_swaggerui
    _swagger_bp = _get_swaggerui(
        "/docs",                          # UI lives here
        "/static/openapi.json",           # spec endpoint (Flask serves static/)
        config={"app_name": "Readability Dashboard API",
                "defaultModelsExpandDepth": 2,
                "defaultModelExpandDepth":  2,
                "displayRequestDuration":  True,
                "tryItOutEnabled":         True},
    )
    app.register_blueprint(_swagger_bp, url_prefix="/docs")
    print("[app] Swagger UI registered at /docs", file=sys.stderr, flush=True)
except ImportError:
    print("[app] flask-swagger-ui not installed — run: pip install flask-swagger-ui",
          file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# D10 — NCERT corpus bands per grade for standard readability formulae.
# Computed once from the NCERT Excel at first call.
# ---------------------------------------------------------------------------

# textstat metric name → NCERT data column
_D10_COL_MAP: dict[str, str] = {
    "Flesch Reading Ease":  "fkre",
    "Flesch-Kincaid Grade": "fkgl",
    "SMOG Index":           "smog",
    "ARI":                  "auto",
    "Coleman-Liau":         "cole",
    "Gunning Fog":          "fogi",
    "Linsear Write":        "LinseaW_S",
    # Dale-Chall textstat score ≠ dale_chall_3000_coverage in NCERT data;
    # skip NCERT band for it (no reliable column mapping).
}

# True → higher value = higher grade / harder text.
# False → higher value = easier text (Flesch).
_D10_DIRECTION_UP: dict[str, bool] = {
    "Flesch Reading Ease":  False,
    "Flesch-Kincaid Grade": True,
    "SMOG Index":           True,
    "ARI":                  True,
    "Coleman-Liau":         True,
    "Dale-Chall":           True,
    "Gunning Fog":          True,
    "Linsear Write":        True,
}

_D10_RANGES: dict[str, str] = {
    "Flesch Reading Ease":  "0–100 · ↓ lower = harder",
    "Flesch-Kincaid Grade": "1–18+ · ↑ higher = harder (US grade level)",
    "SMOG Index":           "3–18+ · ↑ higher = harder (US grade level)",
    "ARI":                  "1–14+ · ↑ higher = harder",
    "Coleman-Liau":         "1–18+ · ↑ higher = harder",
    "Dale-Chall":           "1–10+ · ↑ higher = harder (5–6 ≈ Grade 5–6)",
    "Gunning Fog":          "6–18+ · ↑ higher = harder (years of education)",
    "Linsear Write":        "1–20+ · ↑ higher = harder",
}

_D10_NCERT_BANDS: dict | None = None


def _get_d10_ncert_bands() -> dict:
    """Return ``{grade: {metric_name: {mean, sd}}}`` from the NCERT corpus.

    Computed once and cached.  On any failure returns ``{}``.
    """
    global _D10_NCERT_BANDS
    if _D10_NCERT_BANDS is not None:
        return _D10_NCERT_BANDS
    try:
        import pandas as pd
        import numpy as np
        from dashboard.feature_scoring import NCERT_XLSX
        df = pd.read_excel(NCERT_XLSX)
        bands: dict = {}
        for g in range(2, 9):
            mask = df["grade"] == g
            gdf = df[mask]
            bands[g] = {}
            for metric, col in _D10_COL_MAP.items():
                if col not in gdf.columns:
                    continue
                vals = pd.to_numeric(gdf[col], errors="coerce").dropna()
                if len(vals) > 0:
                    bands[g][metric] = {
                        "mean": round(float(vals.mean()), 2),
                        "sd":   round(float(vals.std(ddof=0)), 2),
                    }
        _D10_NCERT_BANDS = bands
        print("[app] D10 NCERT bands loaded.", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[app] D10 NCERT bands FAILED: {e}", file=sys.stderr)
        _D10_NCERT_BANDS = {}
    return _D10_NCERT_BANDS


def _compute_d10_metrics(text: str) -> dict[str, float]:
    """Compute all D10 textstat metrics for a text string.  Returns ``{}``
    if textstat is unavailable."""
    try:
        import textstat
        return {
            "Flesch Reading Ease":  round(textstat.flesch_reading_ease(text), 2),
            "Flesch-Kincaid Grade": round(textstat.flesch_kincaid_grade(text), 2),
            "SMOG Index":           round(textstat.smog_index(text), 2),
            "ARI":                  round(textstat.automated_readability_index(text), 2),
            "Coleman-Liau":         round(textstat.coleman_liau_index(text), 2),
            "Dale-Chall":           round(textstat.dale_chall_readability_score(text), 2),
            "Gunning Fog":          round(textstat.gunning_fog(text), 2),
            "Linsear Write":        round(textstat.linsear_write_formula(text), 2),
        }
    except Exception:
        return {}


# Condensed dashboard: same backend, simplified per-heading dim taxonomy
# (Surface / Morphology / Lexical / Syntactic / Coherence / Readability)
# and a radar that shows specific features instead of dim aggregates.
CONDENSED_DIMENSIONS: dict[str, dict[str, str]] = {
    "D1":  {"module": DIMENSIONS["D1"]["module"],
            "label": "Surface",
            "sub":   "syllables · sight words"},
    "D2":  {"module": DIMENSIONS["D2"]["module"],
            "label": "Morphology",
            "sub":   "morpheme breakdown"},
    "D3":  {"module": DIMENSIONS["D3"]["module"],
            "label": "Lexical",
            "sub":   "Dale-Chall 3000 · concreteness · vocab band"},
    "D4":  {"module": DIMENSIONS["D4"]["module"],
            "label": "Syntactic",
            "sub":   "sentence length · clauses"},
    "D7":  {"module": DIMENSIONS["D7"]["module"],
            "label": "Coherence",
            "sub":   "sentence-to-sentence flow"},
    "D10": {"module": None,
            "label": "Readability formulae",
            "sub":   "FK · SMOG · Coleman-Liau"},
}


def _render_condensed():
    from dashboard.feature_scoring import RADAR_FEATURES, GRADE_DEFAULT_FEATURES
    radar_feature_labels = [label for _code, label, _heading in RADAR_FEATURES]
    radar_features = [
        {"code": code, "label": label, "heading": heading}
        for code, label, heading in RADAR_FEATURES
    ]
    return render_template(
        "index_condensed.html",
        dimensions=CONDENSED_DIMENSIONS,
        radar_feature_labels=radar_feature_labels,
        radar_features=radar_features,
        grade_default_features=GRADE_DEFAULT_FEATURES,
        ui_config=as_template_context(is_condensed=True),
    )


@app.route("/")
@app.route("/condensed")
def index():
    return _render_condensed()


def _score_text_for_radar(text: str, target_grade: int
                          ) -> tuple[dict, dict, dict]:
    """Run the local pipeline on ``text``.

    Returns ``(per_feature, raw_features, classifier_out)``:
      * ``per_feature`` — condensed dashboard's per-feature radar payload
      * ``raw_features`` — full extracted feature dict
      * ``classifier_out`` — local sklearn RF prediction
    """
    from dashboard.feature_extractor import get_extractor
    from dashboard.feature_scoring import get_feature_scorer
    from dashboard.grade_classifier import get_classifier
    feats        = get_extractor().extract(text)
    per_feature  = get_feature_scorer().score(feats, target_grade=target_grade)
    try:
        clf_out = get_classifier().predict(feats)
    except Exception as e:  # noqa: BLE001
        clf_out = {"error": f"{type(e).__name__}: {e}"}
    return per_feature, feats, clf_out


@app.post("/api/analyze")
def api_analyze():
    """Run the radar pipeline on the supplied text.

    Body JSON: { "text": "...", "reference": "..."(optional),
                 "target_grade": 5 (int 2-8) }

    Per-dimension HTML payloads are fetched lazily via /api/dimension —
    this endpoint just returns the radar/predicted-grade summary.
    """
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    # Reference text is honoured only when the UI flag is on; a stale
    # client supplying ``reference`` against a server with reference
    # disabled is silently dropped, so the analysis stays clean.
    reference = (body.get("reference") or "").strip() if ENABLE_REFERENCE else ""
    target_grade = int(body.get("target_grade") or 5)

    if not text:
        return jsonify({"error": "text is required"}), 400

    try:
        per_feature_curated, _, classifier_out = \
            _score_text_for_radar(text, target_grade)
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        print(f"[/api/analyze] scoring failed:\n{tb}",
              file=sys.stderr, flush=True)
        return jsonify({"error": f"scoring failed: {type(e).__name__}: {e}",
                        "traceback": tb.splitlines()[-8:]}), 500

    per_feature_reference: dict[str, Any] = {}
    if reference:
        try:
            per_feature_reference, _, _ = \
                _score_text_for_radar(reference, target_grade)
        except Exception as e:  # noqa: BLE001
            print(f"[/api/analyze] reference scoring failed: {e}",
                  file=sys.stderr, flush=True)

    per_feature_ncert_band: dict[str, Any] = {}
    for code, entry in per_feature_curated.items():
        per_feature_ncert_band[code] = entry.get("ncert_band")

    if classifier_out.get("grade") is not None:
        predicted_grade = classifier_out["grade"]
    else:
        grades = [e["grade_continuous"] for e in per_feature_curated.values()
                  if e.get("grade_continuous") is not None]
        predicted_grade = int(round(sum(grades) / len(grades))) if grades else 5

    return jsonify({
        "predicted_grade":        int(predicted_grade),
        "target_grade":           target_grade,
        "classifier":             classifier_out,
        "per_feature_curated":    per_feature_curated,
        "per_feature_reference":  per_feature_reference,
        "per_feature_ncert_band": per_feature_ncert_band,
        "d10_metrics":            _compute_d10_metrics(text),
        "word_count":             len(text.split()),
        "reference_word_count":   len(reference.split()) if reference else 0,
    })


@app.post("/api/dimension/<dim_id>")
def api_dimension(dim_id: str):
    """Return the full HTML rendering for one dimension on demand.

    Body JSON: { "text": "...", "reference": "..." (optional) }
    When ``reference`` is supplied, the response also carries
    ``html_reference`` and ``metrics_reference`` so the frontend can
    show a side-by-side comparison box.
    """
    if dim_id not in DIMENSIONS:
        return jsonify({"error": f"unknown dimension {dim_id}"}), 404
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    reference = (body.get("reference") or "").strip() if ENABLE_REFERENCE else ""
    view      = request.args.get("view")
    condensed = request.args.get("condensed") in ("1", "true", "yes")
    # Target grade is read off the body for per-grade threshold policies.
    try:
        target_grade = int(body.get("target_grade")) \
            if body.get("target_grade") is not None else None
    except (TypeError, ValueError):
        target_grade = None
    # Previous D10 metrics — supplied by the browser when re-analysing so
    # the render can show deltas from the prior run.
    prev_metrics: dict | None = body.get("prev_metrics") or None
    if not isinstance(prev_metrics, dict):
        prev_metrics = None
    if not text:
        return jsonify({"error": "text is required"}), 400
    try:
        rendered = _render_dimension(dim_id, text, view=view,
                                     condensed=condensed,
                                     target_grade=target_grade,
                                     prev_metrics=prev_metrics)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[api_dimension] {dim_id} FAILED on curated text:\n{tb}",
              file=sys.stderr, flush=True)
        payload: dict[str, Any] = {
            "error": f"{type(e).__name__}: {e}",
            "dim": dim_id,
            "where": "curated",
            "traceback": tb.splitlines()[-8:],
        }
        # Classify env errors so the frontend can show actionable advice.
        if _is_env_error(e, tb):
            payload["env_hint"] = (_ENV_ERROR or
                "transformers / torch stack is broken in this Python.")
        return jsonify(payload), 500
    if reference:
        try:
            ref_rendered = _render_dimension(dim_id, reference, view=view,
                                             condensed=condensed,
                                             target_grade=target_grade)
            rendered["html_reference"] = ref_rendered["html"]
            rendered["metrics_reference"] = ref_rendered.get("metrics", {})
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[api_dimension] {dim_id} FAILED on reference text:\n{tb}",
                  file=sys.stderr, flush=True)
            rendered["html_reference"] = (
                f'<div style="padding:14px;border:1px solid #e0a0a0;'
                f'background:#fff5f5;border-radius:6px;font-family:monospace;'
                f'font-size:12px;color:#a33;">'
                f'<strong>Reference render failed:</strong> '
                f'{type(e).__name__}: {e}<br><br>'
                + "<br>".join(tb.splitlines()[-8:]) +
                '</div>'
            )
            rendered["metrics_reference"] = {}
    return jsonify(rendered)


# ---------------------------------------------------------------------------
# /api/synonyms — server-side synonym lookup for the lexical-panel popup.
#
# Datamuse (the old client-side fetch) returned association-graph results
# that were often loosely related rather than true synonyms; teachers
# reported the suggestions felt off.  We replace it with WordNet (NLTK)
# — a curated thesaurus where every candidate is a member of the same
# synset.  Each candidate is annotated with:
#   * Zipf frequency (wordfreq, English) — ranking signal
#   * Oxford-3000 / Oxford-5000 membership — graded-vocabulary band
#   * Indic-context flag (Bhasha-Wiki-Indic) — familiarity in
#     Indian-English use, used to keep loanwords from being demoted on
#     the ranking purely because their global Zipf is low
#
# Candidates are ranked by ``zipf + 1.0 * is_indic`` so India-familiar
# words float to the top of the suggestion list when they exist in the
# synset.  The endpoint is intentionally lightweight (no auth, no
# session) — it is called from the popup on click.
# ---------------------------------------------------------------------------

_WN_POS_MAP = {"n": "n", "v": "v", "adj": "a", "adv": "r"}


def _lesk_synset(context: str, word: str, dm_pos: str):
    """Run NLTK Lesk WSD on ``word`` given its sentence ``context``.

    Tokenises the context string (lowercase, alpha-only) and calls
    ``nltk.wsd.lesk``.  Returns the best ``Synset`` or ``None``.
    Falls back gracefully if the nltk.wsd module is absent.
    """
    try:
        from nltk.wsd import lesk as _lesk
    except ImportError:
        return None
    import re
    wn_pos = _WN_POS_MAP.get(dm_pos, None)
    ctx_tokens = re.findall(r"[a-z']+", context.lower())
    if not ctx_tokens:
        return None
    try:
        from nltk.corpus import wordnet as wn
        all_ss = wn.synsets(word.lower(), pos=wn_pos) or wn.synsets(word.lower())
        # Filter out biographical / proper-noun synsets.  WordNet named-entity
        # entries (e.g. "farmer.n.01" = James Farmer, civil-rights leader) have
        # instance_hypernyms(); common-noun senses (farmer.n.02 = person who
        # operates a farm) do not.  Without this filter Lesk occasionally picks
        # a person's name when the story is about a common occupation.
        filtered = [ss for ss in all_ss if not ss.instance_hypernyms()]
        if not filtered:
            filtered = all_ss  # fallback: all synsets are instances (rare)
        return _lesk(ctx_tokens, word.lower(), pos=wn_pos, synsets=filtered)
    except Exception:
        return None


def _wn_add(out: list, seen: set, name: str,
            synset_name: str, definition: str) -> None:
    cand = name.replace("_", " ").strip().lower()
    if not cand or cand in seen:
        return
    seen.add(cand)
    out.append({"word": cand, "synset": synset_name,
                "definition": (definition or "")[:120]})


def _wordnet_candidates(word: str, dm_pos: str) -> list[dict[str, Any]]:
    """Pull true synonyms from all WordNet synsets for ``word``.

    Used as the context-free fallback when no sentence context is available.
    """
    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        return []
    pos = _WN_POS_MAP.get(dm_pos, None)
    try:
        synsets = wn.synsets(word, pos=pos) or wn.synsets(word)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = {word}
    for ss in synsets:
        for lemma in ss.lemmas():
            _wn_add(out, seen, lemma.name(), ss.name(), ss.definition())
        for sib in ss.similar_tos():
            for lemma in sib.lemmas():
                _wn_add(out, seen, lemma.name(), sib.name(), sib.definition())
    return out


def _wordnet_candidates_lesk(word: str, lesk_ss: Any) -> list[dict[str, Any]]:
    """Return lemmas from the Lesk-selected synset only.

    When the primary synset is sparse (< 3 candidates), widens to
    ``similar_tos`` and ``also_sees`` so the popup is never empty.
    Falls back to the full multi-synset list when the synset truly has
    no usable lemmas.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = {word}

    for lemma in lesk_ss.lemmas():
        _wn_add(out, seen, lemma.name(), lesk_ss.name(), lesk_ss.definition())
    if len(out) < 3:
        for sib in lesk_ss.similar_tos():
            for lemma in sib.lemmas():
                _wn_add(out, seen, lemma.name(), sib.name(), sib.definition())
    if len(out) < 3:
        try:
            for ss2 in lesk_ss.also_sees():
                for lemma in ss2.lemmas():
                    _wn_add(out, seen, lemma.name(), ss2.name(), ss2.definition())
        except Exception:
            pass
    return out


def _datamuse_candidates(word: str, dm_pos: str) -> list[dict[str, Any]]:
    """Server-side Datamuse fallback for breadth — used only when
    WordNet returns few hits.  Datamuse's ``rel_syn`` is an association
    graph rather than a true thesaurus, so we keep it as a supplement,
    not the primary source."""
    try:
        import urllib.request, urllib.parse, json
    except Exception:
        return []
    base = "https://api.datamuse.com/words"
    q = urllib.parse.urlencode({"rel_syn": word, "md": "p", "max": 20})
    url = f"{base}?{q}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "readability-dashboard"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []
    pos_target = dm_pos or ""
    out: list[dict[str, Any]] = []
    seen: set[str] = {word}
    for item in data or []:
        cand = (item.get("word") or "").strip().lower()
        if not cand or cand in seen:
            continue
        tags = item.get("tags") or []
        if pos_target and pos_target not in tags and tags:
            # Datamuse tagged this with a POS but it doesn't match our
            # target — drop it.
            continue
        seen.add(cand)
        out.append({"word": cand, "synset": "datamuse", "definition": ""})
    return out


def _synonyms_lookup(word: str, dm_pos: str = "",
                     max_results: int = 12,
                     context: str = "",
                     ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return ``(candidates, lesk_info)``.

    When ``context`` (the surrounding sentence) is supplied, Lesk WSD is
    run first and candidates come from the single best-matching synset.
    When Lesk returns nothing or the context is empty, falls back to the
    original multi-synset approach.

    ``lesk_info`` keys: ``used`` (bool), ``definition`` (str), ``synset`` (str).
    """
    word = (word or "").strip().lower()
    if not word:
        return [], {"used": False, "definition": "", "synset": ""}

    from wordfreq import zipf_frequency
    from dashboard.utils.wordlists import get_oxford_vocab
    from dashboard.utils.indic_lexicon import is_indic_word

    lesk_info: dict[str, Any] = {"used": False, "definition": "", "synset": ""}
    lesk_ss = None

    # ── Lesk WSD ──────────────────────────────────────────────────────────
    if context:
        lesk_ss = _lesk_synset(context, word, dm_pos)
        if lesk_ss:
            lesk_info = {
                "used":       True,
                "definition": lesk_ss.definition()[:120],
                "synset":     lesk_ss.name(),
            }

    # ── Candidate collection ───────────────────────────────────────────────
    if lesk_ss:
        cands = _wordnet_candidates_lesk(word, lesk_ss)
        # If Lesk synset was sparse AND we got nothing, fall through.
        if not cands:
            lesk_info = {"used": False, "definition": "", "synset": ""}
            cands = _wordnet_candidates(word, dm_pos)
    else:
        cands = _wordnet_candidates(word, dm_pos)

    # Supplement with Datamuse when WordNet is sparse.
    if len(cands) < 5:
        existing = {c["word"] for c in cands}
        for dm in _datamuse_candidates(word, dm_pos):
            if dm["word"] not in existing:
                cands.append(dm)

    # ── Enrich + rank ─────────────────────────────────────────────────────
    oxf = get_oxford_vocab()
    enriched: list[dict[str, Any]] = []
    for c in cands:
        parts = [p for p in c["word"].split() if p]
        zipfs = [float(zipf_frequency(p, "en")) for p in parts] or [0.0]
        zipf  = min(zipfs)
        head  = parts[-1] if parts else c["word"]
        enriched.append({
            "word":           c["word"],
            "zipf":           round(zipf, 2),
            "in_oxford_3000": oxf.in_3000(head),
            "in_oxford_5000": oxf.in_5000(head),
            "is_indic":       is_indic_word(c["word"], head),
            "definition":     c["definition"],
            "source":         "wordnet" if c["synset"] != "datamuse" else "datamuse",
        })

    enriched = [r for r in enriched
                if " " not in r["word"] or len(r["word"]) <= 14]
    enriched.sort(
        key=lambda r: (r["zipf"] + (1.0 if r["is_indic"] else 0.0)),
        reverse=True,
    )

    # Primary definition fallback — shown in the popup even when Lesk
    # didn't fire.  Uses the first non-biographical synset for the word
    # so every content word always shows some sense context.
    primary_def = lesk_info.get("definition", "")
    if not primary_def:
        try:
            from nltk.corpus import wordnet as wn
            wn_pos = _WN_POS_MAP.get(dm_pos, None)
            all_ss = wn.synsets(word, pos=wn_pos) or wn.synsets(word)
            # Same biographical filter as in _lesk_synset.
            filtered_ss = [ss for ss in all_ss if not ss.instance_hypernyms()]
            if not filtered_ss:
                filtered_ss = all_ss
            if filtered_ss:
                primary_def = filtered_ss[0].definition()[:120]
        except Exception:
            pass
    lesk_info["primary_definition"] = primary_def

    return enriched[:max_results], lesk_info


@app.post("/api/synonyms")
def api_synonyms():
    data   = request.get_json(silent=True) or {}
    word   = (data.get("word")    or "").strip()
    dm_pos = (data.get("dm_pos")  or "").strip()
    max_r  = int(data.get("max")  or 10)
    # ``context`` is the full sentence containing the word.  Trimmed to
    # 300 chars server-side so malformed long strings can't bloat logs.
    context = (data.get("context") or "")[:300].strip()
    if not word:
        return jsonify({"word": word, "synonyms": []})
    syns, lesk_info = _synonyms_lookup(word, dm_pos=dm_pos,
                                        max_results=max_r, context=context)
    return jsonify({
        "word":               word,
        "synonyms":           syns,
        "source":             "WordNet",
        "lesk_used":          lesk_info["used"],
        "lesk_definition":    lesk_info["definition"],
        "lesk_synset":        lesk_info["synset"],
        "primary_definition": lesk_info.get("primary_definition", ""),
    })


# ---------------------------------------------------------------------------
# /api/suggest — sentence-level LLM suggestions.
#
# The NLP pipeline diagnoses which sentences need editing (flaggers.py);
# the LLM produces 2-3 local alternatives per flagged sentence (prompts.py).
# The teacher accepts or skips each card individually in the UI.
# ---------------------------------------------------------------------------

@app.post("/api/suggest")
def api_suggest():
    from dashboard.web.ui_config import ENABLE_LLM_SUGGESTIONS
    if not ENABLE_LLM_SUGGESTIONS:
        return jsonify({
            "error": "LLM suggestions are disabled.  "
                     "Set ENABLE_LLM_SUGGESTIONS = True in dashboard/web/ui_config.py."
        }), 403

    body = request.get_json(force=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    prompt_type    = (body.get("prompt_type") or "").strip()
    free_prompt    = (body.get("free_prompt") or "").strip()
    feature_scores = body.get("feature_scores")   # optional: current per-feature scores
    try:
        target_grade = int(body.get("target_grade") or 5)
    except (TypeError, ValueError):
        target_grade = 5

    valid_types = {
        "d1_simplify", "d1_complexify",
        "d2_simplify", "d2_complexify",
        "d3_simplify", "d3_complexify",
        "d4_length_simplify", "d4_length_complexify",
        "d4_depth_simplify",  "d4_depth_complexify",
        "d7_improve_flow",    "d7_add_variety",
        "free",
    }
    if prompt_type not in valid_types:
        return jsonify({
            "error": f"Unknown prompt_type '{prompt_type}'.  "
                     f"Valid: {sorted(valid_types)}"
        }), 400

    if prompt_type == "free" and not free_prompt:
        return jsonify({"error": "free_prompt is required for prompt_type='free'"}), 400

    try:
        from dashboard.suggest.prompts import generate_suggestions
        result = generate_suggestions(
            text=text,
            prompt_type=prompt_type,
            target_grade=target_grade,
            free_prompt=free_prompt,
            feature_scores=feature_scores,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[api_suggest] failed:\n{tb}", file=sys.stderr, flush=True)
        return jsonify({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb.splitlines()[-6:],
        }), 500

    return jsonify(result)


# ---------------------------------------------------------------------------
# CORS — allow cross-origin calls to all /api/v1/* routes so third-party
# clients and the public API can be called from any origin.
# ---------------------------------------------------------------------------

@app.after_request
def _add_cors(response):
    if request.path.startswith("/api/v1/"):
        response.headers["Access-Control-Allow-Origin"]  = "*"
        response.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

@app.route("/api/v1/<path:_>", methods=["OPTIONS"])
def _cors_preflight(_):
    return "", 204


# ---------------------------------------------------------------------------
# Public API v1 — stable, versioned, CORS-enabled endpoints intended for
# external clients.  The internal /api/* routes above serve the dashboard
# UI and may change without notice.
# ---------------------------------------------------------------------------

def _ncert_status(entry: dict, target_grade: int) -> str:
    band  = entry.get("ncert_band") or {}
    grade = entry.get("grade_continuous")
    if grade is None:
        return "unknown"
    lo = band.get("lo", 2)
    hi = band.get("hi", 8)
    if grade < lo:
        return "below"
    if grade > hi:
        return "above"
    return "in_range"


@app.post("/api/v1/features")
def api_v1_features():
    """**Public API v1** — all data needed to reproduce the *left-hand panels*
    of the dashboard (feature radar, grade prediction, dimension bars).

    Request body (JSON):
    ```json
    { "text": "<story>", "target_grade": 5 }
    ```

    Response fields:
    - ``predicted_grade``      – overall predicted grade (int 2–8)
    - ``target_grade``         – echo of the requested target
    - ``word_count``           – word count of the input
    - ``features``             – dict keyed by feature code; each entry has
                                 ``label``, ``heading``, ``grade``, ``z_score``,
                                 ``ncert_band`` (lo/mean/hi in grade-equivalent space)
    - ``dimensions``           – dict keyed by dimension ID (D1–D10); each has
                                 ``label``, ``description``, ``grade_continuous``,
                                 ``grade_band``, ``ncert_status``
    - ``readability``          – standard formulae (FK, SMOG, Coleman-Liau, …)
    - ``classifier``           – raw classifier output (probabilities per grade)
    """
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    try:
        target_grade = int(body.get("target_grade") or 5)
        target_grade = max(2, min(8, target_grade))
    except (TypeError, ValueError):
        target_grade = 5

    try:
        per_feature_curated, _, classifier_out = \
            _score_text_for_radar(text, target_grade)
    except Exception as e:
        tb = traceback.format_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}",
                        "traceback": tb.splitlines()[-6:]}), 500

    from dashboard.feature_scoring import RADAR_FEATURES

    features: dict[str, Any] = {}
    for code, label, heading in RADAR_FEATURES:
        entry = per_feature_curated.get(code, {})
        features[code] = {
            "label":        label,
            "heading":      heading,
            "grade":        entry.get("grade_continuous"),
            "z_score":      entry.get("z"),
            "raw_value":    entry.get("raw_value"),
            "ncert_band":   entry.get("ncert_band"),
            "ncert_status": _ncert_status(entry, target_grade),
        }

    if classifier_out.get("grade") is not None:
        predicted_grade = int(classifier_out["grade"])
    else:
        grades = [e["grade_continuous"] for e in per_feature_curated.values()
                  if e.get("grade_continuous") is not None]
        predicted_grade = int(round(sum(grades) / len(grades))) if grades else 5

    return jsonify({
        "predicted_grade": predicted_grade,
        "target_grade":    target_grade,
        "word_count":      len(text.split()),
        "features":        features,
        "readability":     _compute_d10_metrics(text),
        "classifier":      classifier_out,
    })


@app.post("/api/v1/panels")
def api_v1_panels():
    """**Public API v1** — annotated HTML + metrics for each *right-hand panel*
    of the dashboard (word-level annotations, dimension visualisations).

    Request body (JSON):
    ```json
    {
        "text": "<story>",
        "target_grade": 5,
        "dimensions": ["D1", "D3", "D4"]   // optional; defaults to all condensed dims
    }
    ```

    Response fields:
    - ``panels``  – dict keyed by dimension ID; each entry has
                    ``label``, ``description``, ``html`` (self-contained HTML
                    ready to embed in a ``<div>``), ``metrics`` (numeric summary)
    - ``errors``  – dict of dimension → error message for any that failed
    - ``word_count``, ``target_grade`` – echoed back for convenience

    The ``html`` payloads include all required inline styles and inline JS;
    they can be inserted directly into the DOM.
    """
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    try:
        target_grade = int(body.get("target_grade") or 5)
        target_grade = max(2, min(8, target_grade))
    except (TypeError, ValueError):
        target_grade = 5

    requested = body.get("dimensions")
    if isinstance(requested, list) and requested:
        dims_to_render = [d.upper() for d in requested if d.upper() in DIMENSIONS]
    else:
        dims_to_render = list(DIMENSIONS.keys())

    panels: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for dim_id in dims_to_render:
        spec = DIMENSIONS.get(dim_id) or {}
        try:
            rendered = _render_dimension(
                dim_id, text,
                condensed=True,
                target_grade=target_grade,
            )
            panels[dim_id] = {
                "label":       spec.get("label", dim_id),
                "description": spec.get("sub", ""),
                "html":        rendered.get("html", ""),
                "metrics":     rendered.get("metrics", {}),
            }
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[api_v1_panels] {dim_id} failed:\n{tb}",
                  file=sys.stderr, flush=True)
            errors[dim_id] = f"{type(e).__name__}: {e}"

    return jsonify({
        "target_grade": target_grade,
        "word_count":   len(text.split()),
        "panels":       panels,
        "errors":       errors or None,
    })


@app.post("/api/v1/analyze")
def api_v1_analyze():
    """**Public API v1** — complete nested JSON for story → sentence → word.

    Returns the full analysis in one call: story-level grade + radar +
    readability + raw features, then per-sentence syntactic/coherence
    summaries each containing per-word attribute buckets (surface,
    morphology, lexical, syntactic, NER, synonyms).

    Request body (JSON):
    ```json
    { "text": "<story>", "target_grade": 5 }
    ```

    The response is large (~50–200 kB for a typical story).  The dev team
    can use it to replicate every panel on the dashboard without the HTML
    layer.
    """
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    try:
        target_grade = int(body.get("target_grade") or 5)
        target_grade = max(2, min(8, target_grade))
    except (TypeError, ValueError):
        target_grade = 5

    try:
        from dashboard.json_export import export_analysis
        result = export_analysis(text, target_grade)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[api_v1_analyze] failed:\n{tb}", file=sys.stderr, flush=True)
        return jsonify({"error": f"{type(e).__name__}: {e}",
                        "traceback": tb.splitlines()[-8:]}), 500

    return jsonify(result)
