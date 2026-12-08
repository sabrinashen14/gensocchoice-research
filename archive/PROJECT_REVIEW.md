# Generative social choice: implementation and results review

## Status and provenance

This review builds on the supplied `gen-soc-choice-next-gen(1).zip`. The original
repository, Polarized Issues adaptation, and recorded GPT-OSS-20B experiments
were supplied, rather than created or run from scratch during this review.

Fresh work: inspect the papers and implementation; run the offline tests;
revalidate all saved experiments against the bundled data; fix validation after
moving the project between computers; and add a reproducible results diagnostic.

**A fresh GPT-OSS-20B inference run is outstanding.** This review environment has
no detected NVIDIA runtime, no installed torch/vLLM, and no responding model at
`http://127.0.0.1:8000/v1/models`. The model weights are not included in this package.
The saved experiment manifest identifies `openai/gpt-oss-20b` and records completion
on October 19, 2026. File consistency checks cannot independently authenticate
which model produced historical outputs.

| William's task | Evidence and current status |
| --- | --- |
| Read the two papers | Reading notes and references below; note the first paper's revision. |
| Implement Next Generation | Supplied upstream implementation retained; its existing test suites run successfully. No claim of a new full paper reproduction. |
| PROSE on three topics, GPT-OSS-20B | Supplied adaptation and 15 saved experiments inspected and revalidated. Fresh model testing requires a suitable external runtime. |
| Review and improve | New diagnostics, portable source validation, tests, and interpretation included. |

## Paper notes

### Generative Social Choice

The framework combines mathematical voting procedures with LLMs that generate
alternatives and predict preferences over them. Statements act as candidates;
participants supply natural-language opinions. A discriminative query predicts
one participant's utility for a statement. A generative query searches for a
statement representing a group. The theory assumes ideal queries, while empirical
work evaluates their LLM implementations separately.

Balanced justified representation (BJR) combines balanced participant-to-statement
assignments with protection against ignoring sufficiently large cohesive groups.
Its greedy process selects a statement for approximately n/k participants, removes
those participants, and repeats. Query-size limits create theoretical and practical
scalability problems.

Version note: the cited publication is EC 2024. The accessible full manuscript
reviewed here is arXiv v3, revised March 2025, which uses an abortion-policy study.
Earlier versions used chatbot personalization; their empirical findings should
not be mixed. Sources: [full manuscript](https://arxiv.org/pdf/2309.01291v3),
[version history](https://arxiv.org/abs/2309.01291).

### Generative Social Choice: The Next Generation

The 2025 paper extends statement selection from a fixed number of statements to
a total cost budget. In its text application, cost is word length. It also models
imperfect preference predictions and generation queries. Its cost-sensitive BJR
notion relates a group's size to the cost of a statement it can collectively afford.

The algorithm descends through utility thresholds, adds affordable statements with
enough support, and removes their represented supporters. The more expensive
variant provides approximate guarantees whose degradation depends on query errors.

PROSE is its practical implementation, originally using GPT-4o. The experimental
evaluation uses a separate scoring procedure and compares against baselines. That
separation matters when interpreting the supplied adaptation, which uses the same
agreement estimator for selection and final matching.

Source: [ICML 2025 manuscript](https://arxiv.org/html/2505.22939v1), especially
Sections 2–4 and Appendix D.

## How the supplied implementation works

| Stage | Main file | Behavior in this ZIP |
| --- | --- | --- |
| Read participant profiles | `codex/polarized_ds/data.py` | Parses Remesh CSV preambles, repeated headers, open-ended answers, and demographic metadata. |
| Generate initial statements | `run_experiment.py: generate_seed` | Uses a proportional-slate prompt to propose a seed slate. |
| Score agreement | `parse_rating`, `score_statements` | Estimates a 1–6 agreement expectation from valid final-channel rating-token probabilities. |
| Select the slate | `generate_prose`, `choose_candidate` | Applies decreasing thresholds, word budgets, and support quotas. |
| Search for more statements | `generate_targeted` | Uses TF-IDF neighborhoods and targeted generation, with a bounded number of oracle calls. |
| Assign participants | `match_utilities` | Maximizes total estimated utility under per-statement upper capacities. |
| Export and check | `assemble_results`, `validate_results.py` | Produces participant/budget results, traces, manifests, and consistency checks. |

For population N, requested budget B, and statement length w, acceptance requires
at least `ceil(w*N/B)` uncovered supporters. With 310 participants and a 50-word
budget, a five-word statement needs 31 supporters. Accepted supporters are removed
from the selection pool to prevent repeated selection for the same people.

Final matching is a different operation. Its capacity is
`ceil(w*N/actual_slate_words)`; every participant receives one selected statement.
It can therefore assign people who remained uncovered during greedy selection.
These upper capacities, their normalization to actual words, and utility-maximizing
rematching should not be equated with a certificate of the theoretical cBJR axiom.

The adaptation uses TF-IDF rather than the original dataset-specific LLM tags,
a finite generation search, and a default specificity coefficient of zero.
It is an adaptation of PROSE, not a byte-for-byte recreation of the paper experiment.
It does not implement general JR/PJR/EJR committee checking.

## Data and results

The bundled dataset contains 956 participant–issue records. There are 927 records
with usable open-ended opinions: 310 Campus protests, 310 Foreign intervention,
and 307 Right to assemble. The remaining 29 retain missing utilities with an
explicit exclusion reason. These counts refer to participant–issue records;
cross-topic unique people are not established.

Five budgets across three topics produce 15 experiment combinations and 4,635
scored participant–issue–budget rows. Mean matched utilities from the saved run:

| Requested words | Campus protests | Foreign intervention | Right to assemble |
| ---: | ---: | ---: | ---: |
| 50 | 5.912 | 5.586 | 5.951 |
| 100 | 5.667 | 5.876 | 5.928 |
| 150 | 5.892 | 5.880 | 5.937 |
| 200 | 5.824 | 5.728 | 5.954 |
| 300 | 5.610 | 5.667 | 5.964 |

These are model-estimated agreement values, not human satisfaction measurements.

The new `review_outputs/diagnostics.csv` adds actual word use, quartiles, minimum
utility, counts below 3, near-ceiling prevalence, gaps from each person's best
selected statement, remaining uncovered participants, and generation-limit flags.

Findings:

1. **More words did not consistently improve utility.** Campus protests falls
   from 5.912 at 50 words to 5.610 at 300. Each budget is generated separately;
   no nested-slate or monotonicity constraint is enforced. One saved run cannot
   establish a general effect of budget.
2. **Scores are strongly concentrated at the ceiling.** Depending on the cell,
   67.1%–98.4% of participants have assigned utility at least 5.99. The lower
   quartile still drops to about 5 in two 300-word cells. High averages can hide
   individual poor assignments: Campus protests at 150 words has a minimum near 1.
3. **Agreement may favor generic statements.** The saved 50-word campus slate
   includes “Peaceful protests are a right.” and “Free speech must be protected.”
   These express broad positions but may omit individual nuance. This is a
   qualitative explanation to investigate, not a proven cause of ceiling scores.
4. **Generation search was bounded.** Seven of the 15 cells reached the six-call
   oracle limit. Selection leaves 0–24 people uncovered; final matching subsequently
   assigns everyone with an opinion. Neither fact alone establishes an axiom failure
   or success.
5. **No baseline superiority claim is supported here.** The saved 15-cell summary
   contains only this PROSE adaptation. Comparable baseline and independent evaluator
   runs are needed to support a comparative claim.

## Improvements made and verification

- `validate_results.py` now relocates archived dataset paths using their exact
  path below `polarized-issues-data`. It still verifies original SHA-256 hashes
  and rejects ambiguous mappings and path escapes. `--data-root` and `--report`
  allow explicit input roots and a separate validation report.
- `test_portable_validation.py` adds two tests for relocation and rejected paths.
- `review_saved_results.py` computes descriptive diagnostics without model calls.
- Original inference code and saved result files are retained unchanged.

Fresh checks passed: 10 ingestion/scoring/selection/portability tests, 19 client
and budget-pipeline tests, and 10 demographic-analysis tests, totaling **39**.
The fresh verifier passed for all 15 saved cells, checking dataset/output hashes,
participant joins, scores, word limits, capacities, and the optimality of the
recorded utility-maximizing matching. A separate prepare-only ingestion run passed.
The checks validate internal consistency; they do not validate the model's
agreement predictions against human judgments or prove proportionality.

The tests ran with the installed runtime packages, not the exact historical
Conda environment. `review_outputs/runtime_versions.json` records key versions.

## Next experiment

Use a GPU host with the model available and the instructions in `RUN_GUIDE.md`.
Write new runs to a different output directory. Compare the agreement-only method
with `--specificity-coeff 1` and `--method baseline` at identical budgets, using
multiple generation seeds once seed control is added. Use held-out human ratings
or an independent evaluation prompt, inspect the worst-represented participants,
and assess candidate-relative representation violations separately. That would
address the main uncertainty: whether a high agreement score reflects meaningful
representation of diverse opinions.

For a check-in, describe the supplied implementation, the fresh validation, and
the fresh GPU run as separate items. Do not claim that this review completed a
new GPT-OSS-20B experiment.
