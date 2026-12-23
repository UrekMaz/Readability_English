# Future directions

In suggested order. Effort is a rough guess for one person.

## 1. Close the gaps in the current study (weeks)

These need no new data, and any new paper will be asked for them.

| Task | Why | Start from |
|---|---|---|
| Rerun Telangana without the 4 texts that also appear in NCERT | The transfer test should be fully held out | Notebook 01, "Cross corpus validation" |
| Repeat the nested cross-validation with different fold splits, and report paired confidence intervals | 172 stories give wide error bars from a single split | Notebook 01, section 5 |
| Fix or drop the LingFeat topic features, then rerun D8 | They don't respond to words ([issue 1](docs/known_issues.md)) | `dashboard/vendor/lingfeat/`, `features/d8_topic_features.ipynb` |
| Compare with ordinary pooled feature selection | We claim that selecting per dimension keeps every dimension represented. That needs a direct comparison. | Notebook 01, section 6: skip stage 2 |
| Find how many labelled texts a new board needs | This is the practical question for any state that adopts the tool | Notebook 01, Telangana mapping cells |
| Fine-tune transformers on a large readability corpus (such as CLEAR) before NCERT | It's the standard remedy for small data and we never tried it | Notebook 02 |
| Try an ordinal Random Forest and a pairwise ranking model | Grades are ordered, but the Random Forest treats them as unrelated classes | Notebook 01, section 7 |

## 2. Bring the interface and the paper together (1 to 2 months)

- Train one model that uses only features we can compute live, evaluate it with the paper's protocol, and use it in both places.
- Restore the grammar, cohesion, discourse and semantics panels. Working code from an earlier version is in [docs/archive/dashboard_panels/](docs/archive/dashboard_panels/).
- Let edit suggestions work on paragraphs, not only sentences.

## 3. Test it with teachers (3 to 6 months)

This is the biggest open question. We know the tool measures how closely a story matches NCERT norms. We don't know whether using it helps teachers or readers.

- Compare teachers levelling stories with and without the tool: time taken, quality, and whether experts can tell the results apart.
- Have experts place original and levelled stories without knowing which is which.
- Check against children's comprehension and oral reading fluency.

The one-story case study in [dashboard/case_study/](dashboard/case_study/) is a template for the scoring.

## 4. Extend to more boards and more text types (3 to 6 months)

- Add other state boards using the two-parameter mapping that worked for Telangana.
- Add poems, dialogue and non-fiction. The current corpus is narrative prose only.
- Replace US and UK word norms with norms from Indian English. Dale-Chall and the age-of-acquisition lists are the main ones left.

## 5. Hindi and other Indian languages (6 months or more)

[docs/indic_roadmap.md](docs/indic_roadmap.md) covers this in depth: which features carry over, which need replacing, what tools exist and a phased plan. The first step, and the gating one, is a graded Hindi story corpus.
