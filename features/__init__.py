"""Feature extractors for dimensions D1-D3, usable on their own.

Importing this package points phonemizer at the espeak-ng library that ships
with the ``espeakng-loader`` wheel, so no system install is needed on macOS,
Linux or Windows. Set PHONEMIZER_ESPEAK_LIBRARY to use your own build instead.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("READABILITY_DATA_DIR", REPO_ROOT / "data"))


def cache_dir() -> Path:
    """Per-user cache for resources downloaded at runtime."""
    from platformdirs import user_cache_dir
    path = Path(os.environ.get("READABILITY_CACHE_DIR", user_cache_dir("readability-assistant", False)))
    path.mkdir(parents=True, exist_ok=True)
    return path


if "PHONEMIZER_ESPEAK_LIBRARY" not in os.environ:
    try:
        import espeakng_loader
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
        os.environ.setdefault("ESPEAK_DATA_PATH", espeakng_loader.get_data_path())
    except ImportError:
        pass  # phonemizer falls back to a system espeak-ng
