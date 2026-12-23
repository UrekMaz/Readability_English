"""End-to-end checks of the pipeline and web API. First run downloads models."""
import os
os.environ["DASHBOARD_NO_WARMUP"] = "1"

import pytest

STORY = ("Tara lived near a quiet village with her grandmother. Every morning she walked to the river. "
         "One day she found a small bird under the banyan tree. Its wing was hurt, so she carried it home carefully.")


@pytest.fixture(scope="session")
def client():
    from dashboard.web.app import app
    return app.test_client()


def test_every_feature_is_computed():
    """The extractor turns failures into zeros plus a warning, so check for warnings."""
    from dashboard.api import features
    result = features(STORY, target_grade=4)
    assert result["warnings"] == []
    assert 2 <= result["predicted_grade"] <= 8
    assert all(axis["grade_continuous"] is not None for axis in result["features"].values())


def test_indian_words_are_recognised():
    from dashboard.utils.indic_lexicon import is_indic_word, lexicon_size
    assert lexicon_size() > 100_000
    assert is_indic_word("panchayat") and not is_indic_word("table")


@pytest.mark.parametrize("grade", [2, 5, 8])
def test_analyze_endpoint(client, grade):
    body = client.post("/api/v1/analyze", json={"text": STORY, "target_grade": grade}).get_json()
    assert len(body["sentences"]) == 4
    assert len(body["story"]["radar"]) == 11


def test_panels_endpoint(client):
    dims = ["D1", "D2", "D3", "D4", "D7", "D10"]
    body = client.post("/api/v1/panels", json={"text": STORY, "target_grade": 4, "dimensions": dims}).get_json()
    assert not body["errors"] and set(body["panels"]) == set(dims)


def test_pages_and_bad_input(client):
    assert client.get("/").status_code == 200
    assert client.get("/docs/").status_code == 200
    assert client.post("/api/v1/analyze", json={"text": ""}).status_code == 400


def test_suggestion_labels_are_removed():
    from types import SimpleNamespace
    from dashboard.suggest.prompts import _validate_suggestions
    flagged = [SimpleNamespace(sentence="He perambulated home.", sentence_index=0)]
    raw = [{"original": "He perambulated home.", "alternatives": ["[easier] He walked home.", ["medium"], "#"]}]
    kept, dropped = _validate_suggestions(raw, flagged, "He perambulated home.")
    assert kept[0]["alternatives"] == ["He walked home."] and dropped == 0


def test_command_line_prints_clean_json():
    import json
    import subprocess
    import sys
    run = subprocess.run([sys.executable, "-m", "dashboard", "analyze", "--text", STORY, "--grade", "4"],
                         capture_output=True, check=True)
    assert len(json.loads(run.stdout)["sentences"]) == 4


def test_live_scores_match_the_grade_bands():
    """Bands and classifier are fitted on stored values, so live values must equal them."""
    import pandas as pd
    from dashboard.config import NCERT_XLSX
    from dashboard.feature_extractor import get_extractor
    story = pd.read_excel(NCERT_XLSX, nrows=1).iloc[0]
    live = get_extractor().extract(story["content"])
    shared = [c for c in story.index if c in live]
    assert len(shared) > 60
    wrong = {c: (story[c], live[c]) for c in shared if live[c] != pytest.approx(story[c], rel=0.01, abs=1e-3)}
    # Readability formulas are shown from textstat, not from the extractor.
    assert not {c: v for c, v in wrong.items() if c not in ("fkre", "fkgl", "smog", "auto", "cole", "fogi", "LinseaW_S")}
