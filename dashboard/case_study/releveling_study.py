#!/usr/bin/env python3
"""Re-levelling case study: analyse the four passages and draw the radar plots.

Reads passages.md, sends each passage to the running interface (/api/analyze,
target grade 2), and writes two spider plots plus a metrics table.

    uv run python -m dashboard                                      # terminal 1
    uv run python dashboard/case_study/releveling_study.py          # terminal 2
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
STORY_MD = HERE / "passages.md"
OUT_DIR = Path(os.environ.get("RELEVEL_OUT_DIR", HERE / "plots"))
API = os.environ.get("RELEVEL_API", "http://127.0.0.1:5050/api/analyze")
TARGET_GRADE = 2

# Section heading -> short label used in the plots.
LABELS = {
    "Original Story (grade 4)": "Original (G4)",
    "Adapted by expert to NCERT grade 2": "Expert (G2 target)",
    "Adapted using llm edit suggestions on the levelling interface to NCERT grade 2":
        "Interface-assisted",
    "Adapted by gemma-3-4b-it": "Gemma-3-4B-it (prompt only)",
    "Adapted by ChatGPT": "ChatGPT (prompt only)",
}

# Interface palette (dashboard_condensed.js): band grey, curated blue,
# previous-run amber.  Green added for the fourth series.
SERIES_STYLE = {
    # Grey is reserved for the NCERT band, so the source passage gets crimson.
    "Original (G4)":                ("rgba(190,30,45,1)",   "#be1e2d", "-",  "o"),
    "Expert (G2 target)":           ("rgba(37,99,235,1)",   "#2563eb", "-",  "o"),
    "Interface-assisted":           ("rgba(217,119,6,1)",   "#d97706", "--", "s"),
    "Gemma-3-4B-it (prompt only)":  ("rgba(22,163,74,1)",   "#16a34a", ":",  "^"),
    "ChatGPT (prompt only)":        ("rgba(124,58,237,1)",  "#7c3aed", ":",  "D"),
}
BAND_FILL = "#646464"   # rgba(100,100,100,0.18)
BAND_LINE = "#646464"   # rgba(100,100,100,0.55)

# The dimensions a teacher can act on for a G4->G2 transition.  These are the
# axes the study's user actually edited.
CORE_AXES = [
    "a_syll_pw",              # Surface: word length
    "word_difficulty",        # Lexical
    "dale_chall_3000_coverage",
    "simp_ttr",               # Lexical: vocabulary diversity
    "a_word_ps",              # Syntactic: sentence length
    "as_TreeH_C",             # Syntactic: sentence depth
]


def strip_wrapper(body: str) -> str:
    """Remove conversational framing so only the passage itself is scored.

    Gemma returns its revision wrapped in chat preamble ("Okay, here's a revised
    version ..."), a horizontal rule, an invented bold title, and markdown
    emphasis.  None of that is part of the re-levelled passage, and leaving it in
    would corrupt every feature value.  We keep the raw reply in passages.md as
    the faithful record and normalise only here.
    """
    if "\n---" in body:                       # text after the first rule
        body = body.split("\n---", 1)[1]
    lines = []
    for ln in body.strip().splitlines():
        s = ln.strip()
        if s in ("", "---"):
            lines.append("")
            continue
        # drop a standalone bold line (an invented title)
        if re.fullmatch(r"\*\*[^*]+\*\*", s) and not lines:
            continue
        lines.append(re.sub(r"\*\*?([^*]+)\*\*?", r"\1", s))
    return "\n".join(lines).strip()


def parse_stories(md_path: Path) -> dict[str, str]:
    """Split passages.md into {heading: body}; skip empty sections."""
    text = md_path.read_text(encoding="utf-8")
    parts = re.split(r"^###\s+(.+?)\s*$", text, flags=re.MULTILINE)[1:]
    out: dict[str, str] = {}
    for head, body in zip(parts[::2], parts[1::2]):
        head = head.rstrip("-").strip()
        body = strip_wrapper(body)
        if body:
            out[head] = body
    return out


def analyse(text: str) -> dict:
    r = requests.post(API, json={"text": text, "target_grade": TARGET_GRADE}, timeout=180)
    r.raise_for_status()
    return r.json()


def to_grade_scale(per_feature: dict, axes: list[str]):
    """Grade-equivalent value per axis, straight from the interface.

    ``grade_continuous`` is what the interface's own radar plots: the raw value
    pushed through that feature's NCERT linear anchor (grade = a + b*z).  We
    reuse it rather than refitting, so the figure matches the tool exactly.
    """
    return [float(np.clip(per_feature[a]["grade_continuous"], 1.0, 9.0))
            for a in axes]


def radar(ax_labels, series, band_lo, band_hi, title, outfile):
    n = len(ax_labels)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    close = lambda v: v + v[:1]
    theta_c = close(theta)

    fig, ax = plt.subplots(figsize=(8.2, 7.4), subplot_kw={"projection": "polar"})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # NCERT grade-2 band
    ax.fill_between(theta_c, close(band_lo), close(band_hi),
                    color=BAND_FILL, alpha=0.18, zorder=1,
                    label=f"NCERT G{TARGET_GRADE} band (mean $\\pm$1 SD)")
    ax.plot(theta_c, close(band_lo), color=BAND_LINE, lw=1.2, alpha=0.55, zorder=2)
    ax.plot(theta_c, close(band_hi), color=BAND_LINE, lw=1.2, alpha=0.55, zorder=2)

    for name, vals in series.items():
        _, hexc, ls, mk = SERIES_STYLE[name]
        ax.plot(theta_c, close(vals), color=hexc, lw=2.2, ls=ls,
                marker=mk, ms=5.5, label=name, zorder=3)
        if name == "Expert (G2 target)":
            ax.fill(theta_c, close(vals), color=hexc, alpha=0.07, zorder=2)

    ax.set_xticks(theta)
    ax.set_xticklabels(ax_labels, fontsize=9.5)
    ax.set_ylim(1, 9)
    ax.set_yticks([2, 3, 4, 5, 6, 7, 8])
    ax.set_yticklabels(["G2", "G3", "G4", "G5", "G6", "G7", "G8"], fontsize=8, color="#666")
    ax.grid(color="#cccccc", lw=0.6, alpha=0.7)
    ax.spines["polar"].set_visible(False)
    ax.set_title(title, fontsize=12, pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06),
              ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outfile}")


def main() -> int:
    stories = parse_stories(STORY_MD)
    known = [h for h in LABELS if h in stories]
    missing = [h for h in LABELS if h not in stories]
    if missing:
        print(f"NOTE: no text yet for -> {'; '.join(missing)}", file=sys.stderr)

    results = {}
    for head in known:
        label = LABELS[head]
        print(f"analysing: {label} ...", flush=True)
        results[label] = analyse(stories[head])

    ref = next(iter(results.values()))
    band = ref["per_feature_ncert_band"]          # already in grade space
    all_axes = list(ref["per_feature_curated"].keys())
    pretty = {k: ref["per_feature_curated"][k]["label"] for k in all_axes}

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for tag, axes, title in [
        ("core", CORE_AXES,
         "Re-levelling a Grade-4 passage to NCERT Grade 2\n(dimensions targeted during editing)"),
        ("all", all_axes,
         "Re-levelling a Grade-4 passage to NCERT Grade 2\n(all interface axes)"),
    ]:
        labels = [pretty[a] for a in axes]
        series = {lab: to_grade_scale(r["per_feature_curated"], axes)
                  for lab, r in results.items()}
        lo = [float(np.clip(band[a]["lo"], 1.0, 9.0)) for a in axes]
        hi = [float(np.clip(band[a]["hi"], 1.0, 9.0)) for a in axes]
        radar(labels, series, lo, hi, title, OUT_DIR / f"releveling_radar_{tag}.png")

    print("\n=== predicted grade ===")
    rows = []
    for lab, r in results.items():
        g = r["predicted_grade"]
        conf = r["classifier"]["confidence"]
        wc = r["word_count"]
        fk = r["d10_metrics"]["Flesch-Kincaid Grade"]
        print(f"  {lab:32s} grade={g}  conf={conf:.2f}  words={wc:4d}  FKGL={fk:.2f}")
        rows.append({"label": lab, "grade": g, "confidence": round(conf, 3),
                     "words": wc, "fkgl": fk,
                     "axes": {a: round(results[lab]["per_feature_curated"][a]["raw_value"], 4)
                              for a in all_axes}})

    (OUT_DIR / "releveling_metrics.json").write_text(json.dumps(rows, indent=2))
    print(f"\n  wrote {OUT_DIR / 'releveling_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
