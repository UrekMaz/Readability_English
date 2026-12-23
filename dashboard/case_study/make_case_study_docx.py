#!/usr/bin/env python3
"""Build the re-levelling case study as a Word document.

Reads the passages from passages.md and the scores from
plots/releveling_metrics.json, embeds both radar plots, and writes
Spider_Case_Study.docx.

Run releveling_study.py first so the metrics and plots are current:

    uv run python dashboard/case_study/releveling_study.py
    uv run python dashboard/case_study/make_case_study_docx.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from releveling_study import LABELS, parse_stories   # same normalisation

HERE = Path(__file__).resolve().parent
STORY_MD = HERE / "passages.md"
PLOTS = Path(os.environ.get("RELEVEL_OUT_DIR", HERE / "plots"))
OUT = HERE / "Spider_Case_Study.docx"

OUT_OF_BAND: dict[str, int] = {}

ORDER = ["Original (G4)", "Expert (G2 target)", "Interface-assisted",
         "Gemma-3-4B-it (prompt only)", "ChatGPT (prompt only)"]
PRETTY = {
    "Original (G4)": "Source passage (NCERT Grade 4)",
    "Expert (G2 target)": "Expert revision (manual)",
    "Interface-assisted": "Interface-assisted revision",
    "Gemma-3-4B-it (prompt only)": "Gemma-3-4B-it (single prompt)",
    "ChatGPT (prompt only)": "ChatGPT (single prompt)",
}


def setup(doc: Document) -> None:
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Inches(0.9)
        s.left_margin = s.right_margin = Inches(1)
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(8)


def h(doc, text, size=13, space_before=14):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(5)
    return p


def note(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    return p


def count_out_of_band(stories: dict[str, str]) -> dict[str, int]:
    """Axes falling outside the NCERT target-grade band, per passage."""
    import requests
    api = os.environ.get("RELEVEL_API", "http://127.0.0.1:5050/api/analyze")
    out: dict[str, int] = {}
    band = None
    for lab, body in stories.items():
        r = requests.post(api, json={"text": body, "target_grade": 2},
                          timeout=180).json()
        band = band or r["per_feature_ncert_band"]
        out[lab] = sum(
            not (band[a]["lo"] <= v["grade_continuous"] <= band[a]["hi"])
            for a, v in r["per_feature_curated"].items()
        )
    return out


def main() -> int:
    rows = {r["label"]: r for r in json.loads(
        (PLOTS / "releveling_metrics.json").read_text())}
    stories = parse_stories(STORY_MD)
    by_label = {LABELS[h_]: body for h_, body in stories.items() if h_ in LABELS}

    global OUT_OF_BAND
    OUT_OF_BAND = count_out_of_band(by_label)

    doc = Document()
    setup(doc)

    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Re-Levelling a Grade-4 Passage to NCERT Grade 2")
    r.bold = True; r.font.size = Pt(16)
    s = doc.add_paragraph(); s.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.add_run("A comparison of manual revision, interface-assisted editing, "
              "and prompt-only generation").italic = True

    h(doc, "Setup", space_before=16)
    doc.add_paragraph(
        "This study compares three routes for adapting one passage to a target "
        "grade. The source is an NCERT Grade-4 expository passage about spiders. "
        "The target is NCERT Grade 2.")
    for label, desc in [
        ("Expert revision.",
         "An experienced English teacher, who routinely prepares "
         "grade-appropriate reading material, rewrote the passage manually with "
         "no access to the interface or to any automated feedback."),
        ("Interface-assisted revision.",
         "A non-expert user analysed the passage in the levelling interface at "
         "target grade 2 and worked through the dimensions reported out of band, "
         "accepting edit suggestions on the lexical and syntactic axes. No "
         "sentence was written by hand: every change was an accepted "
         "suggestion. Each accepted edit re-issues the request against the "
         "updated passage, so subsequent suggestions are generated from the text "
         "as it then stands. The user re-analysed and continued until the "
         "predicted grade reached the target and the radar lay within the NCERT "
         "Grade-2 band; the number of rounds was not recorded."),
        ("Prompt-only generation.",
         "The same source passage was given to Gemma-3-4B-it in a single turn "
         "with a deliberately minimal instruction: “this is a text for "
         "primary students’ reading practice, and is to be relevelled to "
         "NCERT grade 2 readability level. Do not change any story content.” "
         "No further guidance was given, in order to test whether a "
         "general-purpose model infers what a curriculum-specific target "
         "requires without being told which linguistic properties to move."),
    ]:
        p = doc.add_paragraph()
        p.add_run(label + " ").bold = True
        p.add_run(desc)
    doc.add_paragraph(
        "All passages were then scored by the frozen pipeline at target grade 2. "
        "Values reported are those the interface itself displays.")

    # ── Results table ──
    h(doc, "Results")
    tbl = doc.add_table(rows=1, cols=6)
    tbl.style = "Light Grid Accent 1"
    for i, head_ in enumerate(["Passage", "Predicted grade", "Axes outside band",
                               "Words", "Sentence length", "FKGL"]):
        c = tbl.rows[0].cells[i]; c.text = head_
        c.paragraphs[0].runs[0].bold = True
    for lab in ORDER:
        if lab not in rows:
            continue
        d = rows[lab]
        cells = tbl.add_row().cells
        cells[0].text = PRETTY[lab]
        cells[1].text = str(d["grade"])
        cells[2].text = f"{OUT_OF_BAND.get(lab, '-')} of 11"
        cells[3].text = str(d["words"])
        cells[4].text = f"{d['axes']['a_word_ps']:.2f}"
        cells[5].text = f"{d['fkgl']:.2f}"
        if d["grade"] == 2:
            cells[1].paragraphs[0].runs[0].bold = True

    note(doc, "Axes outside band counts the interface axes falling outside the "
              "NCERT Grade-2 mean ± 1 SD interval. Sentence length is words per "
              "sentence. FKGL is the Flesch–Kincaid grade level, reported as an "
              "independent check on the classifier. Scores were recomputed in "
              "December 2026 after the interface stopped counting punctuation "
              "marks as words. The passages themselves, including the edits made "
              "with the earlier version, are unchanged.")

    # ── Findings ──
    h(doc, "Findings")
    for label, text in [
        ("The classifier recovers the source grade unprompted.",
         "The unmodified passage is a real NCERT Grade-4 text and the model "
         "places it at exactly Grade 4. The instrument was not tuned for this "
         "passage, so this is an independent check that the starting point sits "
         "where the curriculum puts it. Five of its eleven axes lie outside the "
         "Grade-2 band. Sentence length, sentence depth, preposition use and "
         "word difficulty are above it, and vocabulary diversity is below it."),
        ("Expert and interface-assisted revisions agree closely on syntax.",
         "Both are placed at Grade 2, and both correct every syntactic axis on "
         "which the source was out of band. Sentence length falls to almost the "
         "same point on the grade scale in both, and sentence depth to within a "
         "small margin, despite one being written by hand and the other "
         "assembled entirely from accepted suggestions."),
        ("Prompted models also reach the target grade, so the grade label alone "
         "does not separate the routes.",
         "Both Gemma-3-4B-it and ChatGPT, given a single instruction and no "
         "feedback, produce passages the classifier places at Grade 2. Any "
         "account of this task that stops at the predicted grade would therefore "
         "conclude that all four adaptations succeeded equally. The difference "
         "is only visible per dimension."),
        ("Dimensional fit separates them.",
         "The expert revision and ChatGPT both place all eleven axes inside the "
         "Grade-2 band, although ChatGPT's preposition use sits right at the "
         "ceiling. The interface-assisted revision leaves one outside. Gemma "
         "leaves three, and they are the three syntactic axes the source passage "
         "failed: sentence length, sentence depth and preposition use all moved "
         "toward the target without reaching it. Gemma reached a Grade-2 label "
         "chiefly by simplifying vocabulary, which it did well, while leaving "
         "sentence structure close to where it started. A single score records "
         "none of this."),
        ("The interface-assisted route has one residual.",
         "Word difficulty is essentially unchanged from the source and remains "
         "just above the band, while the expert, ChatGPT and Gemma all brought it "
         "inside. The accepted suggestions shortened words without making them "
         "more concrete. This is a limitation of the current suggestion pipeline, "
         "and the interface is what makes it legible: it names which lever "
         "remains to be pulled and in which direction."),
        ("What the comparison supports.",
         "Manual revision of this quality requires an experienced practitioner "
         "working sentence by sentence, which does not scale in time required to "
         "the volume of supplementary material a classroom needs. Prompted models "
         "are fast and reach the target grade, but their output varies: one "
         "matched the expert's profile and the other left sentence structure out "
         "of band, and nothing in the generation process reveals which case a "
         "given passage is. The contribution of the per-dimension pipeline is "
         "therefore measurement rather than competition: it audits any "
         "adaptation, however produced, against the NCERT band and localises what "
         "remains out of it, including for its own assisted output. With a single "
         "passage, one expert and one assisted user, this is an illustrative case "
         "study rather than a controlled comparison. The user can iteratively "
         "tweak the text on different dimensions and observe its effect from the "
         "radar plot."),
    ]:
        p = doc.add_paragraph()
        p.add_run(label + " ").bold = True
        p.add_run(text)

    # ── Figures ──
    doc.add_page_break()
    h(doc, "Figures", space_before=0)
    for fn, cap in [
        ("releveling_radar_core.png",
         "Figure 1. Grade-equivalent profile on the dimensions edited during the "
         "study. The shaded region is the NCERT Grade-2 band (mean ± 1 SD); "
         "each axis is placed in a common grade-equivalent space by that "
         "feature's NCERT linear anchor."),
        ("releveling_radar_all.png",
         "Figure 2. The same passages across all eleven interface axes, showing "
         "movement on dimensions that were not targeted during editing."),
    ]:
        f = PLOTS / fn
        if not f.exists():
            note(doc, f"[missing figure: {fn}]")
            continue
        doc.add_picture(str(f), width=Inches(6.1))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        note(doc, cap)

    # ── Passages ──
    doc.add_page_break()
    h(doc, "Passages", space_before=0)
    doc.add_paragraph("The source passage and the three revisions, as scored.")
    for lab in ORDER:
        if lab not in by_label:
            continue
        h(doc, PRETTY[lab], size=11.5, space_before=12)
        d = rows.get(lab)
        if d:
            note(doc, f"Predicted grade {d['grade']} · {d['words']} words "
                      f"· FKGL {d['fkgl']:.2f}")
        for para in [p for p in by_label[lab].split("\n") if p.strip()]:
            doc.add_paragraph(para.strip())

    doc.save(OUT)
    print("wrote", OUT)
    missing = [l for l in ORDER if l not in rows]
    if missing:
        print("NOTE: no data for ->", "; ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
