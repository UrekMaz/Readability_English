"""Every path and model name the dashboard uses. Change locations here only."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent          # dashboard/
REPO_ROOT = PACKAGE_DIR.parent
DATA_DIR = Path(os.environ.get("READABILITY_DATA_DIR", REPO_ROOT / "data"))

# Grade norms behind the radar bands and the dashboard's own classifier.
NCERT_XLSX = DATA_DIR / "dashboard" / "ncert_dashboard_features.xlsx"
CLASSIFIER_PATH = PACKAGE_DIR / "models" / "grade_classifier.joblib"
INDIAN_LEXICON = DATA_DIR / "lexicons" / "indian_entities.json.gz"
LINGFEAT_DIR = PACKAGE_DIR / "vendor" / "lingfeat"

WORDLIST_DIR = DATA_DIR / "wordlists"
OXFORD_3000_XLSX = WORDLIST_DIR / "oxford_3000.xlsx"
OXFORD_5000_ADDITIONAL_XLSX = WORDLIST_DIR / "oxford_5000_additional.xlsx"
WARRINER_CSV = WORDLIST_DIR / "warriner_valence.csv"
BRYSBAERT_TXT = WORDLIST_DIR / "brysbaert_concreteness.txt"
BRYSBAERT_URL = (
    "https://raw.githubusercontent.com/ArtsEngine/concreteness/"
    "master/Concreteness_ratings_Brysbaert_et_al_BRM.txt"
)

SPACY_MODEL = "en_core_web_sm"       # parsing, all dimensions
SPACY_MODEL_NER = "en_core_web_trf"  # named entities (RoBERTa, ~440 MB)
