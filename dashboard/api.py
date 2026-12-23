"""Use the pipeline from Python, no web server needed.

    from dashboard.api import features, analyze, render
    features("The cat sat on the mat.", target_grade=3)
"""
from __future__ import annotations

from typing import Any, Optional

PANELS = {
    "D1": "d1_surface",
    "D2": "d2_morphology",
    "D3": "d3_lexical",
    "D4": "d4_syntactic",
    "D7": "d7_coherence",
}


def features(text: str, target_grade: Optional[int] = None) -> dict[str, Any]:
    """Predicted grade plus the 11 radar axes. ``warnings`` lists any feature that failed."""
    from .feature_extractor import get_extractor
    from .feature_scoring import RADAR_FEATURES, get_feature_scorer
    from .grade_classifier import get_classifier

    extractor = get_extractor()
    raw = extractor.extract(text.strip())
    scorer = get_feature_scorer()
    scores = scorer.score(raw, target_grade=target_grade)
    classifier = get_classifier().predict(raw)
    axes = {}
    for code, label, heading in RADAR_FEATURES:
        axes[code] = {"label": label, "heading": heading, **scores.get(code, {})}
        if target_grade is not None:
            axes[code]["ncert_band"] = scorer.ncert_band(code, target_grade)
    return {
        "predicted_grade": classifier["grade"],
        "target_grade": target_grade,
        "word_count": len(text.split()),
        "features": axes,
        "classifier": classifier,
        "raw_features": raw,
        "warnings": list(extractor.warnings),
    }


def analyze(text: str, target_grade: int) -> dict[str, Any]:
    """Full story > sentence > word breakdown. Same output as POST /api/v1/analyze."""
    from .json_export import export_analysis
    return export_analysis(text.strip(), max(2, min(8, int(target_grade))))


def render(text: str, dimension: str) -> str:
    """Annotated HTML for one panel: D1, D2, D3, D4 or D7."""
    from importlib import import_module
    module = import_module(f".dimensions.{PANELS[dimension]}", __package__)
    return module.render(text, module.analyze(text))
