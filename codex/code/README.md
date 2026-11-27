# Local proportional summary and utility scoring

Run from the repository root in the `gss` Conda environment:

```bash
conda activate gss
python codex/code/summarize_and_score.py
```

Defaults:

- Input: `../DEBATE_LLM/codex/result/deep_result/res5.csv`
- ID column: `respondent_id`
- Text column: `initial_response`
- Topic column: `topic`
- Summary budget: 60 words
- Local endpoint: `http://127.0.0.1:8000/v1`
- Model: `openai/gpt-oss-20b`
- Utility output: `codex/result/res5_utility.csv`
- Summary output: `codex/result/res5_summary.txt`

The utility is the project's 1–6 agreement score. Respondents are assigned to
summary statements with capacities proportional to statement length, using the
project's maximum-utility matching implementation.

## Demographic utility audit

After generating utilities, run:

```bash
python codex/code/analysis.py
```

This joins respondent IDs, original responses, demographic fields, and
utilities; reports group-vs-rest utility gaps and low-utility rates; performs
permutation tests with multiple-comparison correction; and writes a Markdown
report plus detailed CSV outputs under `codex/result/`.

## Specificity-penalty sensitivity audit

Keep the existing 54-word summary fixed, score agreement and specificity in
the same local-model run, and compare `specificity_coeff=0` with
`specificity_coeff=1`:

```bash
python codex/code/score_with_specificity.py
python codex/code/analyze_specificity_bias.py
```

The scoring script writes the two utility CSVs, all respondent/statement
component scores, respondent-level matching changes, and run metadata under
`codex/result/`. The analysis script writes detailed demographic audits and a
comparison report under `codex/result/specificity_bias/`.

The adjusted score is:

```text
agreement - specificity_coeff * (6 - specificity) / 5
```

Respondent comparison output separates three quantities:

```text
direct_specificity_effect = adjusted utility at the original agreement assignment
                            - agreement utility
rematching_effect          = final adjusted utility
                            - adjusted utility at the agreement assignment
total_utility_change       = direct_specificity_effect + rematching_effect
```

`score_with_specificity.py` locally corrects an upstream `FastAgent` prompt
interpolation issue so that specificity calls receive the project's
specificity rating descriptions rather than the agreement descriptions.

## All 107 topics

After code review, run the complete resumable pipeline from the repository
root:

```bash
python codex/code/batch_all_topics.py
```

The runner discovers exactly 100 `breadth/res*.csv` files and seven
`deep_result/res*.csv` files. It displays an outer topic progress bar and an
input-reading progress bar plus an inner local-LLM rating progress bar. Stable,
collision-free topic IDs use the form `breadth_res1` and `depth_res1`.

Each topic is written under the dataset result root:

```text
../DEBATE_LLM/codex/result/<topic_id>/
  summary.txt
  utility_agreement_same_run.csv
  utility_specificity_coeff1.csv
  pairwise_scores.csv
  respondent_comparison.csv
  analysis/
  manifest.json
```

The complete cross-topic audit is written to:

```text
../DEBATE_LLM/codex/result/analysis/
```

Completed topic manifests are checked against the source SHA-256 and run
configuration, output SHA-256 values, schemas, row counts, rating ranges, and
utility decomposition, so restarting safely skips only validated topics.
Malformed or out-of-range model ratings are retried up to three times and then
fail the topic instead of being recorded as utility zero. Use `--plan-only` for
read-only discovery and `--force` only when every topic must be recomputed.

Aggregate inference controls topic fixed effects, initial slider value, and
response length, with standard errors clustered by topic. It reports final
utility, direct specificity penalty, rematching, and total-pipeline effects as
separate families. Per-topic tests are globally corrected across all 107 topics
in the aggregate output. Multi-select demographic fields are canonicalized and
also expanded to per-identity indicators; ages outside 18-100 are missing.

## Word-budget sensitivity baseline

After review, run the agreement-only baseline at budgets 20 through 100:

```bash
python codex/code/budget_sensitivity_pipeline.py
```

This experiment intentionally uses `specificity_coeff=0`: it isolates the
effect of independently regenerating the proportional summary at each word
budget. Every topic is resumable at the topic/budget-cell level. Its requested
wide result is written to:

```text
../DEBATE_LLM/codex/result/budget/<topic_id>/utilities_by_budget.csv
```

with the exact schema:

```text
respondent_id,budget-20,budget-30,...,budget-100
```

The complete demographic audit is written under
`../DEBATE_LLM/codex/result/budget/analysis/`. The primary per-topic screen
corrects across all eligible topic × budget × demographic comparisons. The
cross-topic screen fits separate budget-specific models with topic fixed
effects, slider and response-length controls, topic-clustered standard errors,
and correction across all nine budgets.

## Specificity penalty across word budgets

After the agreement-only budget run is complete and reviewed, add the project's
specificity penalty without regenerating summaries or agreement ratings:

```bash
python codex/code/budget_specificity_pipeline.py
```

The adjusted pair score is:

```text
agreement - specificity_coeff * (6 - specificity) / 5
```

The default coefficient is 1, so the penalty is 0–1 point and adjusted utility
has theoretical range 0–6. Respondents are rematched using adjusted pair
scores. The resumable outputs are kept separate from the baseline:

```text
../DEBATE_LLM/codex/result/budget_specificity/<topic_id>/
  utilities_by_budget.csv
  budget-20/
    summary.txt
    pairwise_specificity.csv
    utility.csv
    respondent_comparison.csv
    manifest.json
  ...
```

`budget_specificity_analysis.py` runs automatically after all 963 cells pass
validation. It produces two complementary demographic audits under
`budget_specificity/analysis/`: final specificity-adjusted utility, and the
incremental outcome `adjusted utility - agreement-only utility`. The latter
directly tests whether adding specificity and rematching imposes a larger
utility loss on numerical-minority groups. Both audit families use global
multiple-testing correction across all topics and budgets.

Each rating first uses seed 0 for the configured three attempts. If gpt-oss
returns only an unparseable channel token on all three, the runner makes one
attempt with each of seeds 1, 2, and 3. Every fallback respondent/statement/seed
is recorded in its cell manifest and counted in the aggregate report; invalid
ratings are never replaced with zero.
If every one of those attempts still produces no usable final answer, the
runner makes one final seed-0 request with a 512-token completion allowance.
That exceptional respondent/statement is also recorded in the cell manifest
and report; the prompt, model, temperature, and scoring formula are unchanged.
