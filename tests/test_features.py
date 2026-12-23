"""The extractors must reproduce the values stored in the datasets."""
import pandas as pd
import pytest

from features import DATA_DIR


@pytest.fixture(scope="module")
def story():
    df = pd.read_excel(DATA_DIR / "corpora" / "ncert_features.xlsx", nrows=5)
    df.columns = df.columns.str.strip()
    return df.iloc[0]


def check(story, values):
    shared = [k for k in values if k in story.index]
    assert shared
    wrong = {k: (story[k], values[k]) for k in shared if values[k] != pytest.approx(story[k], rel=0.01, abs=1e-3)}
    assert not wrong


def test_d1(story):
    from features.d1_surface import compute_d1
    check(story, compute_d1(story["content"]))


def test_d2(story):
    from features.d2_morphology import compute_all
    from features.tammi_features import compute_tammi
    check(story, compute_tammi(story["content"]))
    assert len(compute_all(story["content"])) == 60


def test_d3(story):
    from features.d3_lexical import compute_d3
    check(story, compute_d3(story["content"]))


def test_words_get_their_own_phonemes():
    """phonemizer splits text on os.linesep, so joined words merged into one on Windows."""
    from features.d1_surface import _phonemize_words
    assert _phonemize_words(["the", "cat", "splash"]) == [["ð", "ə"], ["k", "a", "t"], ["s", "p", "l", "a", "ʃ"]]
