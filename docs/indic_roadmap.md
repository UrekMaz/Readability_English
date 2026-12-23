# Extending the Readability Assistant to Hindi and Indic Languages

**A research and scoping document for porting the lower linguistic dimensions (D1–D5) of our NCERT-calibrated readability taxonomy to Hindi and other Indian languages.**

Base: *Readability Assistant: A Tool for Automated Analysis and Leveling of Primary-Grade English Texts for Indian School Curricula* (our EMNLP/ARR submission). That work built a 10-dimension feature taxonomy (D1–D10), a three-stage hybrid feature selection pipeline, and an NCERT-calibrated Random Forest grade classifier (Grades 2–8), with a teacher-facing per-dimension dashboard. Future work explicitly named the *multilingual extension — porting D1–D10 to Indic languages using Indian-context corpora such as the AI4Bharat-IndicNLP dataset* — as the natural next step. This document is that scoping study.

---

## 1. Scope and framing

### 1.1 What this document covers

Per the current priority, we restrict the extension to the **lower (word- and sentence-level) dimensions** — the parts of the reading construct that are most mechanically computable and most sharply *different* from English:

| Our dimension | Macro-tier | Covered here? |
|---|---|---|
| **D1 — Surface, phonological & orthographic** | A (Word & morphology) | ✅ Yes (incl. orthography — *the most divergent*) |
| **D2 — Morphological complexity** | A | ✅ Yes (*morphologically richest divergence*) |
| **D3 — Lexical sophistication** | A | ✅ Yes (vocab) |
| **D4 — Syntactic complexity** | B (Syntax & sentence) | ✅ Yes |
| **D5 — Grammatical density & diversity** | B | ✅ Yes (cases, agreement, postpositions) |
| D6 — Textual cohesion | C (Discourse) | ❌ Deferred |
| D7 — Semantic coherence | C | ❌ Deferred |
| D8 — Discourse structure | C | ❌ Deferred |
| D9 — Semantics & pragmatics | C | ❌ Deferred |
| D10 — Standard formulae | D | ⚠️ Partial — Hindi-specific formulae exist (Sinha et al.); treat as calibrated baselines, not core |

Discourse, coherence and pragmatics (D6–D9) are deferred: they depend on coreference, discourse parsing and topic models that are far less mature for Indic languages, and they are the least mechanically different across languages. Starting low keeps the extension grounded in resources that actually exist and transfers our strongest English signals first (in the paper, D1 and D4/D5 dominate the *earliest* grade transitions G2→G4).

### 1.2 Hindi-first, Indic-general

We target **Hindi (Devanagari) as the pilot language** — it has the deepest resource base (treebanks, frequency norms, morph analyzers) — and design every feature so that it generalises to the other scheduled languages. Two structural families matter:

- **Indo-Aryan** (Hindi, Bengali, Marathi, Gujarati, Punjabi, Odia, Assamese, Urdu…): moderately-to-richly inflecting, *Brahmic abugida* scripts (except Urdu's Perso-Arabic script), SOV.
- **Dravidian** (Tamil, Telugu, Kannada, Malayalam): **strongly agglutinative** (far richer suffix stacking than Hindi), Brahmic abugidas, SOV. Word-length and morpheme-count features behave *very* differently here — a single Dravidian "word" can encode a whole English clause.

Design rule: build the Hindi pipeline against **abstract, script-agnostic units** (the *akshara* / orthographic syllable, the morpheme, the dependency relation) so that swapping the language model and lexicons — not the feature logic — ports the system.

### 1.3 How this maps to the paper's machinery

Everything downstream of feature extraction transfers unchanged in principle:
- **Per-100-word density rescaling** (paper §4.2) is language-agnostic and *more* necessary in Hindi/Dravidian where word counts and lengths diverge even more across grades. (Caveat: for agglutinative languages, consider per-100-*akshara* or per-100-morpheme normalisation as an alternative denominator — see §4.1.)
- **Three-stage hybrid feature selection**, **nested CV**, **RF / ElasticNet ordinal classifier**, **per-dimension scoring**, and the **radar + token-highlight dashboard** all remain. Only the *features* and *calibration corpus* change.
- **The hard blocker is the corpus**: we need an NCERT-Hindi (and per-language) graded story corpus analogous to the 172-text NCERT-English set. See §7.1.

---

## 2. Cross-cutting foundations (before any dimension)

These four preprocessing concerns sit *underneath* D1–D5 and have no real English analogue. Getting them right is prerequisite to every feature.

### 2.1 Script, Unicode and normalization

Devanagari (and sister Brahmic scripts) admit **multiple Unicode encodings of the same grapheme**: the *nukta* (़) can be a precomposed codepoint or a base + combining nukta; vowel signs and conjuncts can be ordered/encoded inconsistently; ZWJ/ZWNJ (zero-width joiner/non-joiner) control conjunct rendering. Without canonicalisation, *the same word counts as two different types*, corrupting every frequency-, type/token- and length-based feature.

- **Technique:** apply NFC Unicode normalization **plus** an Indic-aware normalizer that canonicalises nukta forms, removes spurious ZWJ/ZWNJ, and standardises chandrabindu/anusvara variation.
- **Library:** `indic-nlp-library`'s `IndicNormalizerFactory` (AI4Bharat / Anoop Kunchukuttan) does exactly this per-language. This must be **step 0** of the pipeline.

### 2.2 The *akshara* (orthographic syllable) — the natural unit

English readability counts **letters** and **syllables**. Devanagari is an **abugida** (alphasyllabary): the base unit a reader perceives and decodes is the **akshara** — a consonant cluster + its inherent/explicit vowel, e.g. क = /kə/, की = /kiː/, क्ष = /kʂə/. The akshara, *not* the Unicode codepoint and *not* the Latin "letter," is the correct atom for:
- "character/letter count" → **akshara count**,
- orthographic complexity (how many consonants are stacked into one akshara),
- a close proxy for the phonological syllable (Devanagari orthographic syllables ≈ phonological syllables, *modulo schwa deletion* — see §2.3).

- **Library:** `indic-nlp-library` provides **orthographic syllabification** (`indicnlp.syllable.syllabifier`) and the *orthographic-syllable* concept is formalised in Kunchukuttan et al.'s work on subword units for Indic MT.

### 2.3 Schwa deletion — orthography ≠ phonology (critical for D1)

This is the single most important Hindi-specific phenomenon for surface/phonological features. Every Devanagari consonant carries an **inherent schwa** /ə/, but in actual pronunciation many of these schwas are **deleted**: कमल is written *k-m-l* (three aksharas, would-be /kəməl/) but pronounced /kəmal/ → and a word like धड़कन is written with four consonant-aksharas but spoken with deleted medial schwas. **Naïvely counting aksharas overcounts spoken syllables.**

- **Why it matters:** "syllables per word," "polysyllabic word count," reading-time estimates, and any phonological-complexity feature are *wrong* if you count orthographic aksharas as syllables. The grapheme→phoneme map is *mostly* transparent in Hindi **except** for schwa retention/deletion.
- **Techniques:** (a) **rule-based** schwa-deletion (the classic Narasimhan–Sproat VCV→VC rule and successors); (b) **supervised/statistical** G2P that predicts schwa deletion (outperforms rules — see Arora et al., "Supervised G2P of Orthographic Schwas in Hindi and Punjabi," arXiv:2004.10353). Languages differ: Marathi and Bengali have *different* schwa-deletion regimes (Bengali retains more; Marathi differs again), so this must be **per-language**.
- **Special emphasis:** treat "akshara count" (orthographic, cheap, robust) and "phonological syllable count" (post-schwa-deletion, needs G2P) as **two distinct features**. The *gap* between them is itself a candidate complexity signal (more deleted schwas ≈ more consonant clustering ≈ harder decoding).

### 2.4 Code-mixing and Romanization (Indian classroom reality)

Real Indian text — and increasingly textbooks' supplementary material — contains **Hindi-English code-mixing (Hinglish)** and **Romanized Hindi**. For a *clean NCERT story corpus* this is minor, but for the teacher dashboard's "paste any passage" path it is real.

- **Resources/tools:** AI4Bharat **IndicLID** (language identification incl. Romanized), **IndicXlit** (Roman↔Devanagari transliteration, SoTA on Dakshina), the **Dakshina** dataset (Latin/native pairs, 12 South Asian languages), L3Cube **HingCorpus/HingBERT** and **HingBERT-LID** (token-level Hi-En LID).
- **Scope decision:** for the pilot, **detect and flag** code-mixing/Romanization (and optionally transliterate Roman→Devanagari before analysis) rather than fully modelling it.

---

## 3. The resource landscape (free, robust, Indic)

A consolidated map of what exists. Detailed per-dimension use follows in §4.

### 3.1 Core NLP libraries

| Tool | What it gives you | Indic coverage | Notes |
|---|---|---|---|
| **`indic-nlp-library`** (AI4Bharat / Kunchukuttan) | Normalization, tokenization, sentence split, **orthographic syllabification**, script conversion, transliteration | All major Brahmic scripts | The workhorse for D1/orthography preprocessing. Pure-Python, permissive. |
| **Stanza** (Stanford) | Tokenize, MWT, **POS, lemma, morphological features (UD), dependency parse** | Hindi, Urdu, Marathi, Tamil, Telugu, + more (UD-trained) | Best single source for D2/D4/D5 in one pipeline. Neural, UD tagsets. |
| **Trankit** | Same task set as Stanza, transformer-based | Hindi + many | Alternative to Stanza; often stronger parsing. |
| **spaCy** | Tokenizer + rules; limited Hindi statistical pipeline | Hindi tokenizer/stopwords; no full trained pipeline historically | Use for orchestration; rely on Stanza/Trankit for tagging/parsing. |
| **iNLTK** | Tokenization, embeddings, basic tasks | Many Indic | Convenient but less maintained; verify before depending on it. |
| **Apertium** (`apertium-hin`, `lttoolbox`) | **FST morphological analysis/generation** (root, POS, gender, number, case, person) | Hindi + many (rule-based) | Deterministic morph features; complements Stanza's lemma. |
| **IndicTrans2 / IndicBERT / IndicBART** (AI4Bharat) | MT / contextual embeddings | 22 scheduled languages | For future D3 surprisal & D6–D9; not core to D1–D5. |

### 3.2 Corpora (for frequency, training, calibration)

| Resource | Size / nature | Use here |
|---|---|---|
| **AI4Bharat IndicCorp** (v1; v2 expands it) | ~8.9B tokens, 12 languages, monolingual | Word-frequency norms, surprisal LM training, neighbourhood stats. |
| **AI4Bharat IndicNLP Corpus** + pretrained **word embeddings** + **unsupervised morfessor morph-analyzers (10 langs)** | Monolingual corpora + embeddings | Frequency, embeddings, a *fallback* morpheme segmenter. |
| **IITB Hindi Monolingual Corpus / HindMonoCorp** | Large Hindi monolingual | Frequency back-off, LM. |
| **Dakshina** (Google Research) | Latin↔native, 12 languages | Romanization handling (§2.4). |
| **Samanantar** | Largest Indic parallel corpus | Not core to D1–D5. |
| **NCERT / SCERT textbooks (Hindi, regional)** | Graded, by grade | **The calibration corpus we must build** (see §7.1). |

### 3.3 Lexicons, treebanks, psycholinguistic norms

| Resource | What | Dimension |
|---|---|---|
| **Shabd** (Bhandari et al., *Behavior Research Methods* 2021) | Hindi **psycholinguistic database**: frequency + POS from a 1.4B-word corpus; 34k hand-cleaned words, 96k freq>100, 2.3M types, bigrams | **D3** (frequency, surprisal) — the Hindi analogue of SUBTLEX/Brysbaert frequency norms |
| **`wordfreq`** (Python) | Zipf word frequencies, **includes Hindi (`hi`)** and several Indic langs | D3 (drop-in frequency; same API our English D3 already uses) |
| **Hindi spoken-word frequency for Grade VI–IX** (Dasgupta/Sinha lineage) | ~49k spoken words, child-graded | D3, *grade-aware* frequency (rare but valuable) |
| **IndoWordNet** (CFILT, IIT Bombay) + **`pyiwn`** API | WordNet for 18 Indian languages: synsets, senses, relations | D3 (polysemy / sense-count as ambiguity/difficulty proxy) |
| **UD Hindi-HDTB** (IIIT-H; 20,783 sents, ~435k tokens) + **UD Urdu-UDTB**, UD Tamil/Telugu/Marathi | Dependency treebanks (morph + POS + deps) | D4/D5 (training & evaluating the parser; deriving NCERT-vs-corpus bands) |
| **BIS POS tagset** (Bureau of Indian Standards) | Standard hierarchical POS tagset for Indian languages | D5 (POS density features, comparable across languages) |
| **Hindi WordNet graded vocab / Apertium bilingual dicts** | Lemma lists | D3 back-off |

**Notable gaps (research opportunities, not blockers):** Hindi/Indic **age-of-acquisition** and **concreteness** norms are *scarce* compared to English (Kuperman/Brysbaert). There is no widely-adopted "Oxford 3000 / Dale-Chall" graded-vocabulary equivalent for Hindi. See §6 and §7.

---

## 4. Per-dimension deep dive (D1–D5)

For each: *what transfers from English, what changes, techniques, libraries/resources, challenges, and the special emphasis.*

---

### 4.1 D1 — Surface, phonological & orthographic features

**English baseline (paper):** syllables per word, word/subword counts, GPC (grapheme-phoneme) regularity, reading time, character surprisal, polysyllabic counts, espeak-ng IPA-grounded syllabification, orthographic neighbourhood density.

**What transfers conceptually:** word length, syllable counts, reading-time proxies, neighbourhood density — *the constructs survive*, but their **units and computation change fundamentally**.

**What changes (Hindi/Indic):**

1. **Letter count → akshara count.** Count orthographic syllables (§2.2), not Unicode codepoints or transliterated Latin letters. A conjunct like क्ष is *one* akshara built from three consonants — high orthographic complexity in one unit.
2. **Syllable count needs schwa deletion (§2.3).** Provide both *orthographic-syllable (akshara) count* (cheap) and *phonological-syllable count* (post-G2P). Their ratio is a novel decoding-load signal.
3. **GPC regularity is largely a non-issue in the English sense.** Devanagari is a **shallow/transparent** orthography (near one-to-one grapheme→phoneme) — *except* for schwa deletion and a few conjunct/anusvara cases. So instead of English-style irregularity, the relevant orthographic-difficulty signals become:
   - **matra (dependent vowel sign) complexity** — words with many/!rare vowel diacritics (ृ, ै, ौ, ँ) are visually and phonologically harder for early readers;
   - **conjunct-consonant (samyuktakshar) density** — fraction of aksharas that are multi-consonant conjuncts (क्ष, ज्ञ, त्र, द्ध…); a strong early-grade difficulty cue specific to Brahmic scripts;
   - **halant/virama density**, **nukta presence** (क़, ज़, फ़ — often Perso-Arabic loans), **rare-character incidence**.
4. **Reading-time / IPA grounding:** swap espeak-ng's English voice for **espeak-ng Hindi (`hi`)** or a Hindi G2P; the same IPA-vowel-counting trick used in our English D1 works once schwa deletion is handled.

**Libraries/resources:** `indic-nlp-library` (normalization + orthographic syllabification), espeak-ng `hi`/Hindi G2P, supervised schwa-deletion G2P (arXiv:2004.10353), AI4Bharat embeddings/corpus for orthographic-neighbourhood statistics.

**Challenges:** schwa-deletion accuracy is the bottleneck for *phonological* features; per-language schwa regimes; defining "neighbourhood" over aksharas rather than letters.

**Special emphasis:** **conjunct density** and the **akshara-vs-phoneme-syllable gap** are genuinely new, Brahmic-specific difficulty signals with no English counterpart — likely high-value early-grade features.

---

### 4.2 Orthography (the most divergent component — called out separately)

You flagged orthography as *the most different*, and it is. English readability barely models orthography beyond spelling regularity; for Indic abugidas the **writing system itself is a graded skill**.

**Why Devanagari (abugida) is structurally different from the Latin alphabet:**
- Consonants carry an **inherent vowel**; vowels after consonants are written as **dependent signs (matras)** attached above/below/around the consonant, while word-initial vowels use **independent** forms — a child must master two vowel systems and their mapping.
- **Conjuncts (ligatures):** consonant clusters fuse into single complex glyphs via the **virama/halant**; hundreds of conjunct shapes exist, learned progressively. Conjunct mastery is a well-known milestone in Hindi literacy acquisition.
- **Akshara is the perceptual unit** (not the letter), changing every length/position metric.
- **2-D, non-linear layout:** matras can attach in all four directions; the *i*-matra (ि) is written *before* the consonant it follows phonetically — rendering order ≠ logical order ≠ phonetic order.

**Computable orthographic-complexity features (novel set):**
- conjunct-akshara ratio; mean consonants-per-akshara; matra-type inventory used; rare-matra incidence; halant density; pre-base (ि) matra count; independent-vs-dependent vowel ratio; nukta/loan-character incidence; **orthographic depth gap** (akshara count − phonological syllable count).
- **orthographic neighbourhood density** redefined over aksharas (how many words differ by one akshara/matra) — a decoding-confusability signal.

**Per-script generalisation:** Tamil has *no* conjuncts in the Devanagari sense and a smaller, more regular inventory (orthographically *easier* per-akshara, but agglutination makes words longer); Bengali/Odia/Telugu/Kannada/Malayalam each have their own conjunct behaviour and matra inventories. Build the feature extractor against `indic-nlp-library`'s **script-neutral** representation and parameterise the inventory per script.

**Challenges:** correct akshara segmentation across scripts; consistent handling of rendering vs logical order; building per-script rare-character/rare-conjunct frequency tables (derivable from IndicCorp).

**Special emphasis:** this dimension is where the **most defensible, most novel, and most pedagogically grounded** Indic-specific features live. It is the strongest argument for "you cannot just translate an English readability tool."

---

### 4.3 D2 — Morphological complexity (the morphologically richest divergence)

**English baseline (paper):** morpheme counts, derivational/inflectional MCI (morphological complexity index), compound words, root-morpheme profiles, affix-family frequency (our `perc_more_freq_words_morpho_family_affix_per_cw`).

**Why Hindi/Indic is much richer than English:** English inflection is sparse (≈8 inflections). Hindi is **moderately fusional + agglutinating** via **postpositions**; **Dravidian is heavily agglutinative** (long suffix chains encoding case+number+person+tense+mood+negation+politeness). Constructs to model:

1. **Nominal inflection:** **gender** (Hindi: masculine/feminine — *no* neuter, unlike many languages; gender is partly arbitrary and must be learned), **number** (sg/pl), and **case via the direct/oblique stem alternation** plus **postpositions** (ने ergative, को dative/DOM, से, में, पर, का/के/की genitive that *agrees* with the head noun). Lexically, गुरु→ multiple oblique forms; this drives type/token sparsity.
2. **Verbal morphology:** tense–aspect–mood stacking; **agreement** with subject *or* object depending on ergativity (see D5); **non-finite** forms; honorific agreement.
3. **Complex predicates (very frequent, very Indic):**
   - **Compound verbs** (light-verb constructions): कर लेना, खा जाना, बोल उठना — main verb + "vector" verb adding aspect/aktionsart;
   - **Conjunct verbs:** noun/adjective + light verb — साफ़ करना ("do clean" = to clean), याद आना ("memory comes" = to remember);
   - **Causatives:** systematic -ā-/-vā- derivation (बनना→बनाना→बनवाना) — productive valency morphology English lacks.
4. **Derivation & word-formation:** **sandhi** (Sanskritic morphophonemic fusion at boundaries — विद्या+आलय→विद्यालय), **samasa** (compound formation), **reduplication** (धीरे-धीरे) and **echo words** (पानी-वानी) — productive and grade-sensitive.
5. **Tatsama vs tadbhava register:** Sanskrit-derived *tatsama* words are morphologically/orthographically heavier and register-higher (harder); native-evolved *tadbhava* words are lighter/easier. The **tatsama ratio** is a strong, Indic-specific lexico-morphological difficulty feature (bridges D2/D3).

**Techniques & libraries:**
- **Morphological analysis/features:** **Stanza** (UD morphological features: `Gender`, `Number`, `Case`, `Person`, `Tense`, `Aspect`, `Mood`, `VerbForm`), **Apertium `apertium-hin`** FST (deterministic root+features), AI4Bharat **morfessor** unsupervised segmenter as back-off.
- **MCI / morpheme counts** (our existing construct) recomputed over Stanza/Apertium morpheme segmentations.
- **Light-verb / conjunct-verb detection** via POS+dependency patterns (compound:lvc / nmod patterns in UD).
- **Sandhi splitting:** Sanskrit/Hindi sandhi splitters exist (rule-based and neural) for tatsama-heavy text.

**Challenges:** **data sparsity** from rich inflection (mitigated by lemmatisation + per-100-word/akshara normalisation); ambiguity in morph analysis (multiple analyses per surface form); reliable light-verb detection; sandhi-split accuracy on rare compounds; **Dravidian suffix-chain length** explodes morpheme-per-word counts (recalibrate bands per language).

**Special emphasis:** **causative depth, compound/conjunct-verb density, tatsama ratio, and sandhi/samasa incidence** are rich, productive, *grade-sensitive* morphological signals with no English equivalent — D2 is likely to carry **much more** discriminative weight in Hindi than it did in English (where D2 was among the weaker per-dimension classifiers).

---

### 4.4 D3 — Lexical sophistication (vocabulary)

**English baseline (paper):** word-frequency Zipf, age-of-acquisition (Kuperman), lexical surprisal, word specificity, top-5k vocab-band coverage (Oxford 5000), Dale-Chall 3000 coverage, orthographic-neighbourhood density, concreteness/word-difficulty.

**What transfers:** the *constructs* (rarity, predictability, ambiguity, specificity) transfer cleanly; only the lexicons change.

**Resources that exist (good news):**
- **Frequency:** `wordfreq` (Hindi `hi` built-in — same Zipf API our English D3 already calls), **Shabd** (1.4B-word frequency + POS, the SUBTLEX-class resource for Hindi), **IndicCorp**-derived frequencies for languages `wordfreq` covers less well, and a **child/grade spoken-frequency** list (Grade VI–IX).
- **Surprisal / predictability:** train an n-gram or neural LM on IndicCorp, or use **IndicBERT** pseudo-log-likelihood — directly mirrors our English word-surprisal feature.
- **Polysemy / ambiguity:** **IndoWordNet** via `pyiwn` — sense counts per lemma as a difficulty proxy (English used WordNet for the same).
- **Specificity / hypernym depth:** IndoWordNet hypernym chains.

**Resources that are weak/missing (the real D3 challenge):**
- **No Age-of-Acquisition norms** at Kuperman scale; **no large concreteness norms** for Hindi. (Some psycholinguistic work exists — Shabd provides frequency, and there are small valence/imageability studies — but nothing comparable to Brysbaert's 40k concreteness.) → **AoA/concreteness features must be approximated** (e.g., from grade-of-first-appearance in the NCERT-Hindi corpus, or cross-lingual projection from English norms via aligned bilingual dictionaries/IndoWordNet) **or dropped** for the pilot.
- **No standard graded vocabulary list** (no "Oxford 3000"/"Dale-Chall" for Hindi). → **Build a graded vocab list from the NCERT-Hindi corpus itself** (word's first-appearance grade = its band), which is arguably *more* curriculum-valid than importing a foreign list (and parallels our paper's argument against US/UK-calibrated lexicons).

**Indic-specific lexical signals (new):**
- **Tatsama ratio** (Sanskritic register; see §4.3) — high tatsama density ≈ formal/harder.
- **Loanword stratum:** Perso-Arabic (often nukta-marked) vs English loans vs native — register and familiarity cues.
- **Indic-context familiarity** (our English D3 already special-cased Indic loanwords via the Bhasha-Wiki-Indic lexicon; in Hindi this inverts — *English* loans become the "foreign" stratum).

**Challenges:** frequency-list register bias (Shabd is newspaper-derived → skews formal/abstract, under-represents child vocabulary — the same caveat we flagged for English norms, *amplified*); inflectional sparsity (must lemmatise before frequency lookup — a step English largely skips); absence of psycholinguistic norms.

**Special emphasis:** **graded-vocab and AoA must be derived endogenously from the Hindi curriculum corpus** rather than imported — this is both a challenge and a chance to make a stronger curriculum-validity claim than the English system could.

---

### 4.5 D5 — Grammatical density & diversity (cases, agreement, postpositions)

**English baseline (paper):** POS counts/densities, POS variation, pronoun typology, grammatical-category diversity.

**Why Hindi/Indic is grammatically denser and more divergent:** this is where "lots of cases and other differences from English" concentrates.

1. **Case via postpositions, not prepositions.** Hindi marks grammatical relations with **post**positions and a direct/oblique stem split. **Postposition density and inventory** (ने/को/से/में/पर/का…) is a strong syntactic-load feature. Position and attachment differ entirely from English prepositions.
2. **Split ergativity (a headline difference).** In perfective transitive clauses the subject takes the **ergative ने** and the verb agrees with the **object** (or is default), not the subject. Detecting **ergative `ne`-marking** and **object-agreement** is a uniquely Indic grammatical-complexity signal — and a known comprehension-load construct.
3. **Differential Object Marking (DOM).** को marks specific/animate objects but not others — an aspect of grammatical subtlety that rises with grade.
4. **Rich agreement.** Gender–number–person agreement propagates across noun, adjective, genitive postposition (का/के/की), and verb. **Agreement-chain density** is a grammatical-load feature.
5. **Honorificity / register.** तू/तुम/आप and honorific plural agreement encode politeness/register — a grade- and register-sensitive grammatical feature absent in English.
6. **POS tagset:** use the **BIS tagset** (standardised across Indian languages) and/or UD POS from Stanza, so D5 features are comparable across the Indic family.

**Techniques/libraries:** **Stanza/Trankit** UD `feats` give Case/Gender/Number/Person/Honorific directly; **Apertium** gives deterministic case/agreement; postposition and ergative detection via POS (ADP/PSP) + dependency patterns; agreement-chain extraction from the dependency tree.

**Challenges:** tagger accuracy on morphologically rich, free-word-order text; mapping BIS↔UD tagsets consistently (HDTB uses 32 tags → UD's 17, a known lossy mapping); reliably detecting ergative/DOM/agreement automatically.

**Special emphasis:** **ergativity, DOM, postposition density, and agreement-chain depth** are the headline grammatical divergences and likely strong, novel grade signals. Honorificity adds a register axis English lacks.

---

### 4.6 D4 — Syntactic complexity

**English baseline (paper):** parse-tree height/structure, clause structure, phrasal complexity, syntactic-pattern density, sentence length. (D4 was one of our *strongest* per-dimension classifiers in English and dominated early grade transitions.)

**What transfers:** parse-tree depth, sentence length, clause/embedding counts, dependency-distance metrics — all computable from a **dependency parse**, which is the right backbone (Indic constituency parsing is far less developed than dependency).

**What changes (Hindi/Indic):**
1. **SOV, relatively free word order.** Hindi word order is flexible (scrambling); **dependency-based** measures (mean/max dependency distance, non-projectivity rate, head-final ratio) are more robust than English-style constituency depth. **Non-projectivity** (crossing dependencies) is *more common* in Hindi and is itself a complexity signal.
2. **Pāṇinian *kāraka* heritage.** Hindi treebanks (HDTB) were originally annotated in the Pāṇinian dependency framework (82 relations) then mapped to UD (40). Either scheme yields parse-depth and relation-diversity features; UD is recommended for cross-language comparability.
3. **Complex predicates affect "verb count."** Compound/conjunct verbs (§4.3) mean a single predicate spans multiple tokens — naïve "number of verbs / clauses" must collapse light-verb constructions to avoid over-counting clauses.
4. **Relative–correlative constructions.** Hindi uses जो…वह correlative clauses rather than English embedded relatives — a distinctive embedding pattern to detect (and a known difficulty marker).
5. **Long left-branching / centre-embedding** from postposed relative and participial clauses changes the depth/branching profile vs English's right-branching tendency.

**Libraries/resources:** **Stanza / Trankit** (UD dependency parse with `feats`), **UD Hindi-HDTB / Urdu-UDTB / Tamil-TTB / Telugu-MTG / Marathi-UFAL** for training/eval and for deriving NCERT-vs-corpus bands, **Hindi CCGbank / HUTB** for richer syntactic features if needed.

**Challenges:** parser accuracy on long NCERT sentences with free word order and complex predicates; defining "clause" consistently when predicates are multi-token; per-language treebank size varies widely (Hindi rich; many languages tiny — limits parser quality for non-Hindi pilots).

**Special emphasis:** prefer **dependency-distance and non-projectivity** features (robust to scrambling) over constituency depth; **collapse complex predicates** before clause counting. D4 should remain a top discriminator, as in English.

---

## 5. Consolidated tooling pipeline (proposed)

```
raw text
  │
  ├─ 0. Script/Unicode normalization        → indic-nlp-library (IndicNormalizer)
  ├─ 0b. Code-mix/Romanization detect/flag  → IndicLID / HingBERT-LID (+ IndicXlit if transliterating)
  │
  ├─ 1. Sentence + word tokenization        → indic-nlp-library / Stanza
  ├─ 2. Akshara (orthographic syllable) seg  → indic-nlp-library.syllabifier      [D1, orthography]
  ├─ 3. G2P + schwa deletion                → espeak-ng(hi) / supervised G2P       [D1 phonology]
  ├─ 4. Lemmatization + morph features (UD)  → Stanza/Trankit  (+ Apertium FST)     [D2, D5]
  ├─ 5. POS tagging (UD + BIS)              → Stanza / BIS tagger                   [D5]
  ├─ 6. Dependency parse                    → Stanza/Trankit (UD)                   [D4]
  ├─ 7. Lexical lookups                     → wordfreq(hi) + Shabd + IndoWordNet    [D3]
  │                                           + endogenous NCERT-Hindi graded list
  │
  ├─ Feature extraction (D1–D5)  → per-100-word/akshara density rescaling (paper §4.2)
  ├─ 3-stage hybrid feature selection + nested CV   (unchanged from paper)
  ├─ RF / ElasticNet ordinal grade classifier        (unchanged)
  └─ Per-dimension radar + akshara/word token highlighting   (dashboard, unchanged)
```

Everything from "Feature extraction" down is **our existing machinery**; only the language-specific front end (steps 0–7) and the lexicons/calibration corpus are new.

---

## 6. Key challenges (consolidated)

1. **Graded calibration corpus does not exist** for Hindi/Indic at NCERT scale. This is the **#1 blocker** — the English system's whole value came from NCERT calibration. (See §7.1.)
2. **Schwa deletion** breaks naïve syllable/phonology features; needs per-language G2P (§2.3).
3. **Orthographic segmentation** (akshara, conjuncts, matras) must be correct and per-script (§2.2, §4.2).
4. **Morphological richness → data sparsity**; mandatory lemmatization, careful normalisation, and possibly per-akshara/per-morpheme denominators (§4.3).
5. **Missing psycholinguistic norms** (AoA, concreteness) and **no graded vocab list** for Hindi → derive endogenously or approximate cross-lingually (§4.4).
6. **Tagger/parser accuracy** on free-word-order, complex-predicate, tatsama-heavy text (§4.5, §4.6).
7. **Per-language recalibration:** Dravidian agglutination and different scripts mean **bands, denominators, and inventories must be re-fit per language**, not shared.
8. **Register/dialect variation** (Sanskritized vs colloquial; Hindi–Urdu continuum) confounds lexical difficulty.
9. **Code-mixing/Romanization** in real-world (non-textbook) input (§2.4).
10. **Frequency-list register bias** (newspaper corpora under-represent child vocabulary) — the same caveat we raised for English, amplified.

---

## 7. Recommended scope and phased roadmap

### 7.1 Phase 0 — Build the Hindi calibration corpus (prerequisite)
Assemble a **graded Hindi story corpus** mirroring the NCERT-English set: prose chapters from **NCERT Hindi** (and SCERT for cross-board generalisation, as we did with Telangana), Grades 2–8, cleaned/story-segmented, with source attribution. This is the gating deliverable; every band, the endogenous graded-vocab list, and the classifier depend on it. Exclude poems/dialogue as in the English corpus (metrical/dialogic statistics differ).

### 7.2 Phase 1 — Hindi MVP on the most defensible dimensions
Ship **D1 + orthography + D2** first (surface, the novel orthographic-complexity features, and morphology) — these are (a) the most computationally robust, (b) the most *different* from English (highest novelty/defensibility), and (c) the least dependent on missing psycholinguistic norms. Add **D3 frequency** (wordfreq + Shabd + endogenous graded list) since those resources exist.

### 7.3 Phase 2 — Grammar and syntax
Add **D5 (POS/case/ergativity/agreement/postposition density)** and **D4 (dependency-based syntactic complexity)** using Stanza/Trankit + UD treebanks. Collapse complex predicates before clause counting.

### 7.4 Phase 3 — Indic generalisation
Port to a second Indo-Aryan language (e.g., Marathi/Bengali — abugida, similar morphology) and then a **Dravidian** language (Tamil/Telugu/Kannada — re-fit denominators for agglutination, re-parameterise the orthographic inventory). Reuse feature logic; swap models, lexicons, and bands.

### 7.5 Feature-portability summary

| Feature class | Ports directly | Needs replacement/recompute | Genuinely new (Indic) |
|---|---|---|---|
| **D1 Surface** | word/sentence counts, reading-time scaffolding | letter→akshara, syllable→post-schwa-deletion | akshara-vs-phoneme gap |
| **Orthography** | — | neighbourhood density (over aksharas) | **conjunct density, matra complexity, halant/nukta incidence, orthographic-depth gap** |
| **D2 Morphology** | morpheme count, MCI, compounding | affix-family freq (Hindi lexicon) | **causative depth, compound/conjunct-verb density, tatsama ratio, sandhi/samasa** |
| **D3 Lexical** | Zipf frequency (wordfreq), surprisal, polysemy (IndoWordNet) | graded-vocab band (endogenous), AoA/concreteness (approx/drop) | **tatsama register, loanword stratum** |
| **D5 Grammar** | POS density/diversity, pronoun typology | preposition→postposition density, BIS/UD tags | **ergativity (ne), DOM (ko), agreement-chain depth, honorificity** |
| **D4 Syntax** | parse depth, sentence length, dependency distance | constituency→dependency, clause defn (complex predicates) | **non-projectivity rate, relative-correlative detection** |

---

## 8. Open research opportunities (publishable angles)

- An **endogenous, curriculum-derived graded vocabulary list** for Hindi (first-appearance-grade banding) — a reusable resource the field lacks, paralleling our anti-foreign-lexicon argument.
- **Orthographic-complexity feature suite for Brahmic scripts** (conjunct/matra/schwa-gap) validated against grade — no prior readability work systematises this.
- **Cross-lingual projection of AoA/concreteness** norms (English → Hindi via IndoWordNet/bilingual dicts) and validation against grade.
- **Morphological-richness features (causatives, complex predicates, tatsama ratio)** as grade predictors — testing whether D2 carries *more* signal in Hindi than English.
- A **multilingual, NCERT/SCERT-calibrated readability benchmark** across one Indo-Aryan + one Dravidian language — directly extending the paper's cross-board generalisation story to cross-*language* generalisation.

---

## 9. Selected resources & references

**Libraries:** [indic-nlp-library](https://github.com/anoopkunchukuttan/indic_nlp_library) · [AI4Bharat IndicNLP catalog](https://github.com/AI4Bharat/indicnlp_catalog) · [Stanza](https://stanfordnlp.github.io/stanza/) · [Trankit](https://github.com/nlp-uoregon/trankit) · [Apertium-hin](https://github.com/apertium/apertium-hin) · [wordfreq](https://github.com/rspeer/wordfreq) · [pyiwn / IndoWordNet](https://github.com/riteshpanjwani/pyiwn)

**Corpora & datasets:** [AI4Bharat IndicCorp / IndicNLP Corpus](https://indicnlp.ai4bharat.org/corpora/) ([IndicNLPSuite, EMNLP-Findings 2020](https://aclanthology.org/2020.findings-emnlp.445.pdf)) · [Dakshina](https://github.com/google-research-datasets/dakshina) · [L3Cube HingCorpus/HingBERT](https://arxiv.org/pdf/2204.08398)

**Treebanks & tagsets:** [UD Hindi-HDTB](https://github.com/UniversalDependencies/UD_Hindi-HDTB) · [Universal Dependencies](https://universaldependencies.org/) · BIS POS tagset (Bureau of Indian Standards)

**Psycholinguistic / lexical:** [Shabd: A psycholinguistic database for Hindi (Behavior Research Methods, 2021)](https://link.springer.com/article/10.3758/s13428-021-01625-2) · Spoken word frequency in Hindi (Grade VI–IX) database

**Orthography & phonology:** [Supervised G2P of Orthographic Schwas in Hindi and Punjabi (arXiv:2004.10353)](https://arxiv.org/pdf/2004.10353) · [Schwa-Deletion in Hindi TTS (Narasimhan, Sproat, Kiraz)](https://bethmardutho.org/wp-content/uploads/2020/07/Kiraz_Narasimhan_Sproat_2004_Schwa-Deletion-in-Hindi-Text-to-Speech.pdf) · Kunchukuttan et al., orthographic-syllable subword units for Indic

**Prior Indic readability:** [Text Readability in Hindi: A Comparative Study of Feature Spaces (W14-5134)](https://aclanthology.org/W14-5134.pdf) · [New Readability Measures for Bangla and Hindi Texts — Sinha et al.](https://www.semanticscholar.org/paper/New-Readability-Measures-for-Bangla-and-Hindi-Texts-Sinha-Sharma/3e8b81d96314f106aba6f78b88bcb4fbcb4a58e4) · Sinha et al., COLING 2012 (readability models for Bangla & Hindi) · [ReadMe++: Multilingual readability benchmark (arXiv:2305.14463)](https://arxiv.org/pdf/2305.14463)

---

*Scope note: this document deliberately stops at D1–D5 (surface, orthography, morphology, vocabulary, grammar, syntax). Cohesion, coherence, discourse and pragmatics (D6–D9) are deferred to a later phase, pending (a) the Hindi graded corpus and (b) maturation of Indic coreference/discourse tooling.*
