"""Morpheme parser wrapping the `morphemes` package (MorphoLex-backed) with two
fallbacks for cases that package misses:

  * inflectional endings (cats → cat+s; running → run+ning; jumped → jump+ed)
    are detected by diffing the surface against the joined canonical morphemes,
    not via a rule-engine — we just check what trailing characters are left.

  * compounds like 'firefighter' that aren't in MorphoLex are split by trying
    every binary cut and checking if both halves are FOUND_IN_DATABASE.
    Each compound half is then recursively parsed.

We deliberately avoid heuristic affix-stripping here; everything else is
either a database lookup or surface-vs-canonical diff.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional


# Surface chars to lowercase before lookup.
COMMON_INFLECTIONS = ("ies", "ing", "ed", "es", "s", "er", "est", "ly", "'s")


@dataclass
class Morpheme:
    text: str          # the canonical morpheme text (lowercase)
    label: str         # 'prefix', 'root', 'suffix', or 'inflection'


def _flatten_tree(tree: list[dict]) -> list[Morpheme]:
    """Flatten the morphemes-package tree into a flat (text, label) list.

    Tree node shapes:
      {'text': str, 'type': 'prefix'|'bound'|'root'}
      {'children': [...], 'type': 'free'}      — wraps root + bound morphemes
    """
    out: list[Morpheme] = []
    for node in tree:
        if "children" in node:
            for child in node["children"]:
                t = child.get("type", "root")
                # 'bound' inside a free node is a derivational suffix
                label = "suffix" if t == "bound" else t
                out.append(Morpheme(child["text"].lower(), label))
        else:
            t = node.get("type", "root")
            label = "suffix" if t == "bound" else t
            out.append(Morpheme(node["text"].lower(), label))
    return out


def _strip_inflection(surface: str, segments: list[Morpheme]) -> list[Morpheme]:
    """If surface has trailing characters past the joined canonical form, mark
    them as an inflectional suffix. Also handle the common 'y → i' alternation
    (e.g. surface='happiness', canonical='happyness' — the 'y'/'i' swap is
    already absorbed below the segment level, so nothing to append in that case).
    """
    if not segments:
        return segments
    canon = "".join(s.text for s in segments)
    if surface == canon:
        return segments

    # Find longest common prefix between surface and canon.
    i = 0
    while i < min(len(surface), len(canon)) and surface[i] == canon[i]:
        i += 1

    # Case 1: canon fits entirely as a prefix of surface, leftover is inflection.
    if i == len(canon):
        leftover = surface[i:]
        if leftover in COMMON_INFLECTIONS or 1 <= len(leftover) <= 4:
            return segments + [Morpheme(leftover, "inflection")]
        return segments

    # Case 2: surface and canon differ in the middle (e.g. happi vs happy).
    # That happens when an internal vowel changes; we accept the canonical
    # as-is and DON'T add an inflection — proportional alignment will handle
    # display.
    return segments


@lru_cache(maxsize=50000)
def _parse_with_morphemes_pkg(word_lower: str) -> Optional[tuple[Morpheme, ...]]:
    """Returns flattened morpheme tuple from the morphemes package, or None.

    Cached because ``_try_compound_split`` repeatedly hits the same
    short fragments (``the``, ``man``, ``ing``, …) across cuts and
    across documents.  Each miss is a SQLite call on the MorphoLex DB,
    which dominates D2 runtime on a typical NCERT story (~270 ms per
    token without the cache, ~3 ms with it).

    Returning a tuple instead of a list so the value is hashable and
    safe to share across cached callers.
    """
    from ..nlp import get_morphemes_parser
    parser = get_morphemes_parser()
    try:
        result = parser.parse(word_lower)
    except Exception:
        return None
    if result.get("status") != "FOUND_IN_DATABASE":
        return None
    return tuple(_flatten_tree(result["tree"]))


def _try_compound_split(word_lower: str, depth: int = 0) -> Optional[list[Morpheme]]:
    """Try to split a NOT_FOUND word into two halves that ARE in the database."""
    if depth >= 2 or len(word_lower) < 6:
        return None
    # Try each split point, prefer balanced splits.
    candidates = []
    for cut in range(3, len(word_lower) - 2):
        left, right = word_lower[:cut], word_lower[cut:]
        l_seg = _parse_with_morphemes_pkg(left)
        r_seg = _parse_with_morphemes_pkg(right)
        if l_seg and r_seg:
            # Score: closer cuts are better
            score = abs(len(left) - len(right))
            candidates.append((score, list(l_seg) + list(r_seg)))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


@lru_cache(maxsize=20000)
def parse_word(surface: str) -> list[Morpheme]:
    """Return a list of Morpheme objects for the given surface form.

    Words ≤2 chars or non-alpha are returned as a single root.
    """
    if not surface or not surface.isalpha() or len(surface) <= 2:
        return [Morpheme(surface.lower(), "root")]

    word_lower = surface.lower()

    # 1. Direct lookup (cached; returns a tuple — normalise to list).
    cached = _parse_with_morphemes_pkg(word_lower)
    segs: Optional[list[Morpheme]] = list(cached) if cached else None

    # 2. Compound split fallback (firefighter, policymaker, …)
    if segs is None:
        segs = _try_compound_split(word_lower)

    # 3. Last resort: single root
    if segs is None:
        return [Morpheme(word_lower, "root")]

    # 4. Detect trailing inflection on top of the canonical decomposition
    segs = _strip_inflection(word_lower, segs)
    return segs
