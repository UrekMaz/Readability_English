"""Build the Bhasha-Wiki-Indic English word-frequency lexicon.

Streams ``soketlabs/bhasha-wiki-indic`` (20231101.en) on the
HuggingFace datasets hub, tokenises and lemmatises with spaCy
(en_core_web_sm, parser/NER disabled for speed), and writes a parquet
file at ``data/d9_cache/bwi_word_freq.parquet`` with columns:

  lemma          str   lower-cased lemma
  count_bwi      int   raw occurrence count in the sampled stream
  zipf_bwi       float Zipf score = log10(count / total_tokens * 1e9)

Pre-processing per article:
  * cap text to ``--char-cap`` characters (default 3000) to bound
    per-doc cost while keeping the lede + first body paragraphs;
  * lower-case;
  * spaCy tokenise + lemmatise;
  * keep alphabetic lemmas of length >= 2 (drops punctuation, numbers,
    one-letter tokens, residual wiki-markup glyphs).

Stopwords are retained — Zipf is a frequency measure and the natural
high Zipf of function words is a feature, not a bug.  Feature-time
filtering (NER skip, content-words-only) happens downstream when this
table is read.

Usage:
    python -m scripts.build_bwi_frequency [--articles 100000] [--char-cap 3000]
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from collections import Counter
from pathlib import Path

_THIS     = Path(__file__).resolve()
# .../Readability/Teacher's Dashboard/scripts/build_bwi_frequency.py
# parents[2] = .../Readability/  →  DATA_ROOT = .../Readability/data
READABILITY_ROOT = _THIS.parents[2]
DATA_ROOT = READABILITY_ROOT / "data"
OUT_FP    = DATA_ROOT / "d9_cache" / "bwi_word_freq.parquet"


def _build(articles: int, char_cap: int, batch_size: int,
           progress_every: int) -> None:
    import spacy
    from datasets import load_dataset

    # Lemmatiser path: tok2vec + tagger + attribute_ruler + lemmatizer.
    # We disable only parser + NER (parse and entity recognition cost
    # roughly 60% of the full pipeline and we don't need them here).
    # Keeping ``attribute_ruler`` is required for proper lemma output
    # — without it, ``was`` stays ``was`` rather than collapsing to
    # ``be``, and the BWI table won't match what NCERT extraction
    # produces downstream.
    nlp = spacy.load(
        "en_core_web_sm",
        disable=["parser", "ner"],
    )

    print(f"[bwi] streaming soketlabs/bhasha-wiki-indic / 20231101.en")
    print(f"[bwi] articles={articles:,}  char_cap={char_cap}  "
          f"batch_size={batch_size}")
    ds = load_dataset(
        "soketlabs/bhasha-wiki-indic", "20231101.en",
        split="train", streaming=True,
    )

    def _texts():
        for i, article in enumerate(ds):
            if i >= articles:
                return
            text = (article.get("text") or "")[:char_cap]
            if text:
                # Lower-case here so the tokenizer / lemmatiser don't
                # spend effort on case variants we'd collapse anyway.
                yield text.lower()

    counter: Counter = Counter()
    t0 = time.time()
    n_docs = 0
    for doc in nlp.pipe(_texts(), batch_size=batch_size):
        n_docs += 1
        for tok in doc:
            if not tok.is_alpha:
                continue
            lemma = tok.lemma_
            if len(lemma) < 2:
                continue
            counter[lemma] += 1
        if n_docs % progress_every == 0:
            elapsed = time.time() - t0
            rate = n_docs / max(elapsed, 1e-6)
            print(f"[bwi]   {n_docs:>7,} docs   "
                  f"elapsed {elapsed:6.0f}s   "
                  f"rate {rate:6.1f} doc/s   "
                  f"vocab={len(counter):,}",
                  flush=True)
            gc.collect()

    total_tokens = sum(counter.values())
    print(f"[bwi] streaming done: {n_docs:,} docs, "
          f"{len(counter):,} types, {total_tokens:,} tokens "
          f"in {time.time() - t0:.0f}s")

    # Sparse-end clean-up: drop hapax-and-below (counts < 2) — these are
    # mostly OCR / wiki-markup detritus and inflate the parquet without
    # adding usable signal.  Words with count == 2 already give a stable
    # Zipf to ~1.0 at this sample size.
    before = len(counter)
    counter = Counter({w: c for w, c in counter.items() if c >= 2})
    print(f"[bwi] dropped count<2: {before:,} -> {len(counter):,} types")

    import math
    import pandas as pd
    rows = []
    for lemma, c in counter.items():
        # Zipf convention (wordfreq): log10(count / N * 1e9).  Per-billion
        # rather than per-million → +3 offset, which lines up with
        # wordfreq's English Zipf so deltas are interpretable.
        zipf = math.log10(c / total_tokens * 1e9)
        rows.append((lemma, c, zipf))
    df = (pd.DataFrame(rows, columns=["lemma", "count_bwi", "zipf_bwi"])
            .sort_values("count_bwi", ascending=False)
            .reset_index(drop=True))

    OUT_FP.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FP, index=False)
    print(f"[bwi] wrote {OUT_FP}  ({OUT_FP.stat().st_size/1e6:.2f} MB, "
          f"{len(df):,} rows)")
    print(f"[bwi] top 12 by frequency:")
    print(df.head(12).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", type=int, default=100_000)
    ap.add_argument("--char-cap", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--progress-every", type=int, default=2000)
    args = ap.parse_args()
    _build(articles=args.articles, char_cap=args.char_cap,
           batch_size=args.batch_size,
           progress_every=args.progress_every)


if __name__ == "__main__":
    main()
