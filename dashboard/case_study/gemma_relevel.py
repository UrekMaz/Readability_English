#!/usr/bin/env python3
"""Re-level the study passage with google/gemma-3-4b-it and append it to passages.md.

Prerequisite (one-off): accept the licence for google/gemma-3-4b-it at
https://huggingface.co/google/gemma-3-4b-it with the account whose token is in
the repo .env (or $HF_TOKEN).  Without that the repo returns HTTP 403.

    uv run python dashboard/case_study/gemma_relevel.py

Downloads ~8 GB on first run.  Prompt is deliberately minimal: the study asks
whether the model can infer what an NCERT Grade-2 target requires without being
told which linguistic dimensions to move.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

HERE = Path(__file__).resolve().parent
STORY_MD = HERE / "passages.md"
# Token: $HF_TOKEN, else the repo's own .env, else HF_ENV_FILE.
ENV = Path(os.environ.get("HF_ENV_FILE", HERE.parent.parent / ".env"))
MODEL = "google/gemma-3-4b-it"
HEADING = "### Adapted by gemma-3-4b-it"

PROMPT = (
    "this is a text for primary students' reading practice, and is to be "
    "relevelled to NCERT grade 2 readability level. Do not change any story "
    "content. Output only the updated story and nothing else."
)


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    if ENV.exists():
        m = re.search(r"^HF_TOKEN=(\S+)", ENV.read_text(), re.MULTILINE)
        if m:
            return m.group(1).strip().strip("'\"")
    return None


def original_story(md: str) -> str:
    m = re.search(r"^###\s*Original Story.*?$(.*?)^###", md, re.MULTILINE | re.DOTALL)
    if not m:
        sys.exit("could not find the Original Story section in passages.md")
    return m.group(1).strip()


def main() -> int:
    tok = hf_token()
    md = STORY_MD.read_text(encoding="utf-8")
    story = original_story(md)

    # bfloat16, not float32: 4B params in fp32 needs ~16 GB, which overflows the
    # MPS buffer limit on a 16 GB machine.  bf16 halves it to ~8 GB.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    print(f"loading {MODEL} on {device} ({dtype}) ...", flush=True)
    proc = AutoProcessor.from_pretrained(MODEL, token=tok)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, token=tok, dtype=dtype, device_map=device, low_cpu_mem_usage=True,
    ).eval()

    messages = [{"role": "user", "content": [{"type": "text",
                                              "text": f"{PROMPT}\n\n{story}"}]}]
    inputs = proc.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(device)

    print("generating ...", flush=True)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=600, do_sample=False)
    text = proc.decode(out[0][inputs["input_ids"].shape[-1]:],
                       skip_special_tokens=True).strip()

    print("\n--- Gemma output ---\n")
    print(text)

    # Replace only this section: from our heading up to the next "###", so any
    # later sections in the file are preserved.
    if HEADING in md:
        i = md.index(HEADING)
        nxt = md.find("\n### ", i + len(HEADING))
        tail = md[nxt:] if nxt != -1 else ""
        md = f"{md[:i]}{HEADING}\n\n{text}\n{tail}"
    else:
        md = md.rstrip() + f"\n\n{HEADING}\n\n{text}\n"
    STORY_MD.write_text(md, encoding="utf-8")
    print(f"\nwrote {STORY_MD}")
    print("now re-run: uv run python dashboard/case_study/releveling_study.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
