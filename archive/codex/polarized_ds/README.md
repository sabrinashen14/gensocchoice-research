# Polarized Issues: PROSE word-budget experiment

Run iterative PROSE with local `openai/gpt-oss-20b` at total word budgets
**50, 100, 150, 200, and 300**. All implementation and experiment artifacts are
in this directory. Existing project files and source data are not modified.

## Run or resume

From the repository root, start the model in one terminal:

```bash
/home/william/miniconda3/envs/vllm_env_py312/bin/python codex/polarized_ds/serve_vllm.py
```

The launcher uses the cached model, the RTX 5090, a localhost-only endpoint,
a 65,536-token context, and the environment's build tools. It disables the
FlashInfer sampler for compatibility with the installed vLLM 0.28.0. Runtime
logs and compilation caches stay under `runtime/`. It reuses an existing
localhost endpoint serving the same model.

In another terminal, run the experiment:

```bash
PYTHONDONTWRITEBYTECODE=1 /home/william/miniconda3/envs/gss/bin/python codex/polarized_ds/run_experiment.py
```

The model runs in the supplied `vllm_env_py312` environment. The client uses
the existing `gss` environment because it already contains pandas, SciPy,
and scikit-learn; no environments or packages need to be changed.

Rerun the same command after interruption. Validated requests are cached in
SQLite, and completed issue/budget cells are skipped only after source hashes,
configuration, output hashes, schemas, and utility ranges pass validation.
Invalid model answers are retried with recorded seeds and longer completion
allowances; they are never replaced with fabricated scores or zero.

Useful options:

```bash
# Prepare data without contacting the model.
PYTHONDONTWRITEBYTECODE=1 /home/william/miniconda3/envs/gss/bin/python codex/polarized_ds/run_experiment.py --prepare-only

# Run a different budget set in a separate results directory.
PYTHONDONTWRITEBYTECODE=1 /home/william/miniconda3/envs/gss/bin/python codex/polarized_ds/run_experiment.py --budgets 50 100 200 --output-root codex/polarized_ds/alternative_results

# Use the repository's proportional-summary baseline instead of iterative PROSE.
PYTHONDONTWRITEBYTECODE=1 /home/william/miniconda3/envs/gss/bin/python codex/polarized_ds/run_experiment.py --method baseline --output-root codex/polarized_ds/baseline_results

# Add the paper's specificity deduction; keep this experiment separate.
PYTHONDONTWRITEBYTECODE=1 /home/william/miniconda3/envs/gss/bin/python codex/polarized_ds/run_experiment.py --specificity-coeff 1 --output-root codex/polarized_ds/specificity_results
```

## Results

`results/final_results.csv` is the requested analysis table. Its first fields are:

```text
personal_id,issue,utility_budget_50,utility_budget_100,utility_budget_150,utility_budget_200,utility_budget_300
```

There is one row per **participant and issue**, followed by demographic fields,
opinion text, response counts, the assigned statement at every budget, and all
original participant-export fields prefixed with `raw::`. Use the pair
`(personal_id, issue)` as the key. The data does not provide a verified
cross-dialogue identity mapping.

The dataset has 956 participant records: 315 Campus protests, 323 Foreign
intervention, and 318 Right to assemble. Of these, 927 have open-ended text:
310, 310, and 307 respectively. All 956 rows remain in the wide export; the
29 without open-ended responses have missing utilities and an explicit
`exclusion_reason`. The long export contains scored rows only: 927 × 5 = 4,635.

Other artifacts:

- `final_results_long.csv`: one scored person/issue/budget per row, with the
  utility, matched statement, and demographics.
- `issue_budget_summary.csv`: counts, actual words used, and descriptive
  utility statistics for all 15 issue/budget cells.
- `<issue>/budget_<N>/summary.txt`: the final slate used for that cell.
- `<issue>/budget_<N>/pairwise_scores.csv`: every person/statement score,
  model request keys, retry counts, and the final assignment flag.
- `<issue>/budget_<N>/utilities.csv`: the matched individual utilities.
- `<issue>/budget_<N>/generation.json`: oracle candidates, generation evidence,
  support thresholds, proportional coverage decisions, and remaining coverage.
- `<issue>/budget_<N>/seed_generation.json`: initial proportional slate and
  the anonymized inputs used to generate it.
- `<issue>/budget_<N>/manifest.json`: configuration, input/output hashes,
  actual word count, capacities, and completion status.
- `participants_prepared.csv`, `dataset_manifest.json`, and
  `column_dictionary.json`: source data preparation and field definitions.
- `progress.json`, `run.log`, and `experiment_manifest.json`: progress and
  final run completion evidence.

## Method and interpretation

The default is an **agreement-only iterative PROSE adaptation**. It uses
the existing project's proportional-slate prompt, targeted opinion-generation
prompt, and 1–6 agreement scale. Each participant contributes one profile
containing all their questionnaire answers about the issue, with question
context preserved. Gender, age, party, ideology, religion, ethnicity, income,
and education screener fields are excluded from model inputs. Topic polls
that provide context for later answers, such as protest participation or the
role of human rights in foreign policy, remain alongside those answers.
There is no demographic weighting or demographic group constraint.

At each issue/budget cell, an initial proportional slate supplies candidate
opinions. PROSE considers decreasing utility thresholds (5.5 through 0),
accepting a statement only when enough still-uncovered participants support
it: `ceil(statement_words × original_population / requested_budget)`.
Accepted statements remove that many of their highest-scoring supporters.
Every selected statement must fit inside the remaining total word budget.

When the pool cannot supply a supported statement, the generative oracle uses
a cohesive TF-IDF neighborhood of uncovered participants and the repository's
high-detail targeted-generation prompt. It tries statement limits of roughly
one half, one quarter, and one eighth of the total budget, with at most six
oracle calls per cell by default (`--max-oracle-calls`). This is a finite
heuristic query implementation; it does **not** certify the theoretical
representation guarantee for an ideal generative oracle. TF-IDF neighborhoods
replace the original experiments' dataset-specific LLM-generated tags.

This implementation permits fractional words per participant, removing the
original runner's experimental restriction that population size must divide
the budget. Budgets are upper limits; a slate may use fewer words. The actual
word count, oracle limit, and uncovered count are recorded for each cell.

All selected statements are then scored against every participant. As in the
existing budget pipeline, final utilities use a maximum-total-utility matching
with statement capacities `ceil(statement_words / actual_slate_words × N)`.
These final assignments may differ from the greedy selection-stage coverage
groups; both are saved. Each participant receives exactly one statement.

The numeric agreement rating is an expectation over in-range 1–6 final-channel
token probabilities, using the model's top 20 logprobs, renormalized over valid
ratings. Higher means greater agreement. These are **model estimates**, not
the original human binary agreement votes. The original binary/preference
vote files are not used as ground truth for new generated statements.
Temperature is zero and the initial seed is zero; retry seeds are recorded.
The default specificity coefficient is zero, matching the existing codex budget
experiment. With `--specificity-coeff 1`, utility becomes
`agreement - (6 - specificity) / 5` and matching uses that adjusted score.

## Demographic fields

Normalized fields include `gender`, `age_range`, `political_affiliation`,
`political_viewpoint`, `education`, `residential_area`, `household_income`,
`protest_participation`, `university_relationship`, `religion`, and `ethnicity`.
Only fields actually asked in that dialogue are populated. Religion and
ethnicity preserve multi-select responses and have separate membership flags.

Original age bins and response labels are retained because their definitions
differ across dialogues. Political ideology in Right to assemble is stored
as `political_viewpoint`, separately from party affiliation in the other two
dialogues. Missing attributes are not inferred. Repeated source columns such
as `Sentiment` receive `__2`, `__3`, etc. suffixes in the raw-field export.

Source: the local `polarized_issue_ds/polarized-issues-data` dataset, collected
June 25, 2024 through Remesh and released by the Peacetech and Polarization Lab
at the University of Notre Dame under CC BY 4.0. See its supplied README and
the original [Polarized Issues Dataset](https://github.com/akonya/polarized-issues-data).

## Offline verification

### Demographic utility analysis

Analyze existing completed cells without contacting the model:

```bash
PYTHONDONTWRITEBYTECODE=1 python codex/polarized_ds/analysis/analyze_demographic_utility.py --issue campus_protests
```

This uses only the Python standard library and writes
`analysis/campus_protests/budget_50.json`, `budget_100.json`, `budget_150.json`,
`budget_200.json`, and `budget_300.json`. Each report contains `issue_name`,
`word_budget`, the actual word count, overall statistics, and demographic groups
under `attributes`. For example, `attributes.gender.Male` contains
`mean_utility`, `utility_p25`, `median_utility`, and `utility_p75`, alongside
`n_participants`, `n_scored`, `n_excluded`, minimum/maximum utility,
`mean_difference_from_overall`, and `small_group`.

Utilities are taken from the **final matched assignments** in each cell's
`utilities.csv` and joined to `participants_prepared.csv` using
`(personal_id, issue)`. The 5 campus participants without open-ended responses
are counted as excluded, never given zero utility. Quantiles use linear
interpolation at position `(n - 1) * p`; the 25th/75th percentiles describe the
distribution of individual utilities, not uncertainty in the mean.

Original demographic labels are retained. Multi-select religion and ethnicity
responses contribute once to each selected group, so membership counts can
overlap. Blank/`--` responses form a `(missing)` group when an attribute is
partially available. Entirely unavailable attributes have an empty group object
and an explicit status in `attribute_metadata`; campus protests has no ethnicity,
political viewpoint, or university relationship data. Observed categories with
no scored participants retain counts and have `null` statistics.

Each `attribute_metadata.<attribute>.comparison` reports the difference between
the highest and lowest group means among groups with at least **10 scored
participants**, excluding missing responses and `Prefer not to respond`.
Smaller groups remain visible and are marked `small_group`. The threshold is
configurable; it is a descriptive screening rule, not a significance test.
These are unadjusted associations from one model run, and do not by themselves
establish demographic bias. Different attributes may overlap, and differences
can reflect opinions, the matching process, or the utility estimator.

Useful options:

```bash
# Analyze selected completed budgets or change the comparison group-size threshold.
python codex/polarized_ds/analysis/analyze_demographic_utility.py --issue campus_protests --budgets 50 100 --min-group-size 20

# Analyze another experiment root, keeping reports in a separate directory.
python codex/polarized_ds/analysis/analyze_demographic_utility.py --issue campus_protests --results-root codex/polarized_ds/baseline_results --output-root codex/polarized_ds/analysis/baseline

# Run the standalone analysis checks.
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s codex/polarized_ds/analysis -p 'test_*.py' -v
```

By default every `budget_<N>` directory for the selected issue must be complete;
use `--budgets` to select completed cells from an experiment still running.
The analyzer validates utility checksums, score ranges, unique IDs, and exact
coverage of participants with opinions before writing reports. Each JSON
records the source paths and SHA-256 checksums, including the analysis script.
It can run before the experiment's combined wide/long exports are available.

Combine all existing issue/budget analysis reports into one CSV:

```bash
PYTHONDONTWRITEBYTECODE=1 python codex/polarized_ds/analysis/export_demographic_summary.py
```

This writes `analysis/demographic_utility_summary.csv`. Each row contains the
issue, word budget, attribute, two group names, and both groups' participant
counts, 25th-percentile, mean, median, and 75th-percentile utilities. Columns
ending in `_gap_a_minus_b` subtract group B's statistic from group A's;
`absolute_mean_utility_gap` gives the unsigned mean gap for sorting.
`comparison_eligible=True` marks pairs where both groups meet the report's
minimum sample size and neither is a missing/nonresponse group. Other pairs
retain descriptive statistics and small-group flags. Unavailable attributes
have explicit rows with blank group statistics. Blank values indicate missing
statistics, never zero utility. The attribute's largest eligible mean gap and
its highest/lowest groups are also included. Multi-select group counts can
overlap, as in the JSON reports.

### Experiment checks

```bash
PYTHONDONTWRITEBYTECODE=1 /home/william/miniconda3/envs/gss/bin/python -m unittest discover -s codex/polarized_ds -p 'test_*.py' -v
```

Checks cover metadata-preamble parsing, actual dataset counts, missing
demographic fields, final-channel rating probabilities, invalid-rating
rejection, word limits, proportional support at fractional budgets,
maximum-utility matching, and joins with repeated IDs across issues.

After the model run completes, independently check the final exports:

```bash
PYTHONDONTWRITEBYTECODE=1 /home/william/miniconda3/envs/gss/bin/python codex/polarized_ds/validate_results.py
```

This checks all source/output hashes, individual demographic joins, score
formulas, budget limits, assignments, proportional capacities, matching
optimality, and wide/long consistency. It writes `results/validation_report.json`.
