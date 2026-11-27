#!/usr/bin/env python3
"""Test pooled cross-topic demographic bias at Q25, Q50, and Q75.

Every respondent receives one observation: their equally weighted mean utility
over the nine word budgets.  Recentered-influence-function (RIF) regressions
estimate unconditional quantile effects while controlling topic fixed effects,
initial slider value, and response length.  Standard errors are clustered by
topic, and one global Benjamini-Hochberg correction covers every eligible
demographic-group × quantile test.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import budget_bias_analysis as bias
import budget_quantile_bias_analysis as quantile


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS_DIR = (
    REPO_ROOT.parent
    / "DEBATE_LLM/codex/result/budget_specificity/analysis"
)
DEFAULT_OUTPUT_DIR = DEFAULT_ANALYSIS_DIR / "pooled_quantile_bias"
EXPECTED_BUDGETS = tuple(range(20, 101, 10))
QUANTILES = {"q25": 0.25, "q50": 0.50, "q75": 0.75}
MIN_GROUP_SIZE = 20
MIN_INFORMATIVE_TOPICS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pool all topics and test demographic effects on Q25/Q50/Q75 "
            "of each respondent's mean utility across budgets."
        )
    )
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-group-size", type=int, default=MIN_GROUP_SIZE)
    parser.add_argument(
        "--min-informative-topics", type=int, default=MIN_INFORMATIVE_TOPICS
    )
    return parser.parse_args()


def collapse_respondents(long: pd.DataFrame) -> pd.DataFrame:
    keys = ["topic_id", "respondent_id"]
    if (
        len(long) != 22_752
        or long["topic_id"].nunique() != 107
        or long["respondent_id"].nunique() != 2_528
        or long.duplicated([*keys, "budget"]).any()
        or set(long["budget"].unique()) != set(EXPECTED_BUDGETS)
    ):
        raise RuntimeError("Input is not the complete 107-topic × 9-budget run")
    counts = long.groupby(keys)["budget"].nunique()
    if not counts.eq(len(EXPECTED_BUDGETS)).all():
        raise RuntimeError("Every respondent must have all nine budgets")

    changing = {
        "utility",
        "budget",
        "actual_summary_words",
        "summary_statements",
    }
    stable_columns = [column for column in long.columns if column not in changing]
    grouped = long.groupby(keys, sort=True, observed=True)
    for column in stable_columns:
        if column in keys:
            continue
        if grouped[column].nunique(dropna=False).gt(1).any():
            raise RuntimeError(f"Respondent metadata changes across budgets: {column}")

    respondents = grouped[stable_columns].first().reset_index(drop=True)
    respondent_utility = grouped["utility"].agg(
        mean_utility_across_budgets="mean",
        median_utility_across_budgets="median",
        min_utility_across_budgets="min",
        max_utility_across_budgets="max",
    ).reset_index()
    respondents = respondents.merge(
        respondent_utility,
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    respondents["utility"] = respondents["mean_utility_across_budgets"]
    if (
        len(respondents) != 2_528
        or respondents["respondent_id"].duplicated().any()
        or not respondents["utility"].between(0, 6, inclusive="both").all()
    ):
        raise RuntimeError("Invalid respondent-level pooled utility table")
    return respondents


def density_at_quantile(values: np.ndarray, value: float) -> float:
    if len(values) < 2 or float(np.std(values, ddof=1)) <= 1e-12:
        return math.nan
    try:
        density = float(stats.gaussian_kde(values)([value])[0])
    except (ValueError, np.linalg.LinAlgError):
        return math.nan
    return density if math.isfinite(density) and density > 1e-12 else math.nan


def rif_outcome(values: np.ndarray, tau: float) -> tuple[float, float, np.ndarray]:
    sample_quantile = float(np.quantile(values, tau, method="linear"))
    density = density_at_quantile(values, sample_quantile)
    if not math.isfinite(density):
        return sample_quantile, math.nan, np.full(len(values), math.nan)
    influence = (tau - (values <= sample_quantile).astype(float)) / density
    return sample_quantile, density, sample_quantile + influence


def compute_metrics(
    respondents: pd.DataFrame,
    *,
    min_group_size: int,
    min_informative_topics: int,
) -> pd.DataFrame:
    rows = []
    for attribute in bias.demographic_attributes(respondents):
        categories = bias.normalize_categories(respondents[attribute])
        known = categories.notna() & respondents[
            ["utility", "initial_slider_value", "response_word_count"]
        ].notna().all(axis=1)
        frame = respondents.loc[known].copy()
        values = categories.loc[known]
        if frame.empty:
            continue
        outcome = frame["utility"].to_numpy(float)
        controls, topic_codes = bias.aggregate_controls(frame)
        rif = {
            label: rif_outcome(outcome, tau)
            for label, tau in QUANTILES.items()
        }
        for category, _ in values.value_counts().items():
            group = values.eq(category).to_numpy()
            rest = ~group
            group_n = int(group.sum())
            rest_n = int(rest.sum())
            topic_mix = pd.DataFrame(
                {"topic_id": frame["topic_id"].to_numpy(), "group": group}
            ).groupby("topic_id")["group"]
            informative_topics = int(
                (
                    (topic_mix.sum() > 0)
                    & (topic_mix.sum() < topic_mix.count())
                ).sum()
            )
            sample_eligible = (
                group_n >= min_group_size
                and rest_n >= min_group_size
                and informative_topics >= min_informative_topics
            )
            group_utility = outcome[group]
            rest_utility = outcome[rest]
            row: dict[str, object] = {
                "attribute": attribute,
                "group": str(category),
                "known_n": len(frame),
                "group_n": group_n,
                "rest_n": rest_n,
                "group_share": group_n / len(frame),
                "is_numerical_minority": group_n < rest_n,
                "topics_with_group": int(frame.loc[group, "topic_id"].nunique()),
                "informative_topics": informative_topics,
                "sample_size_eligible": sample_eligible,
                "respondent_group_sha256": quantile.membership_sha256(
                    frame["respondent_id"], frame.loc[group, "respondent_id"]
                ),
            }
            effects_finite = True
            for label, tau in QUANTILES.items():
                group_quantile = float(
                    np.quantile(group_utility, tau, method="linear")
                )
                rest_quantile = float(
                    np.quantile(rest_utility, tau, method="linear")
                )
                population_quantile, density, rif_values = rif[label]
                if sample_eligible and np.isfinite(rif_values).all():
                    effect, standard_error, pvalue = bias.clustered_group_effect(
                        rif_values,
                        group.astype(float),
                        controls,
                        topic_codes,
                    )
                else:
                    effect = standard_error = pvalue = math.nan
                effects_finite &= all(
                    math.isfinite(value)
                    for value in (effect, standard_error, pvalue)
                )
                row.update(
                    {
                        f"{label}_utility": group_quantile,
                        f"rest_{label}_utility": rest_quantile,
                        f"{label}_raw_gap_vs_rest": (
                            group_quantile - rest_quantile
                        ),
                        f"{label}_population_quantile": population_quantile,
                        f"{label}_density": density,
                        f"{label}_adjusted_rif_effect": effect,
                        f"{label}_clustered_se": standard_error,
                        f"{label}_p": pvalue,
                    }
                )
            row["eligible_for_inference"] = sample_eligible and effects_finite
            rows.append(row)

    metrics = pd.DataFrame(rows)
    for label in QUANTILES:
        metrics[f"{label}_family_q"] = bias.benjamini_hochberg(
            metrics[f"{label}_p"]
        )
    pvalue_columns = [f"{label}_p" for label in QUANTILES]
    flattened = metrics[pvalue_columns].to_numpy(float).reshape(-1)
    global_q = bias.benjamini_hochberg(flattened).reshape(
        len(metrics), len(pvalue_columns)
    )
    for index, label in enumerate(QUANTILES):
        metrics[f"{label}_global_q"] = global_q[:, index]
        metrics[f"{label}_systematic_bias"] = (
            metrics["eligible_for_inference"]
            & metrics["is_numerical_minority"]
            & metrics[f"{label}_adjusted_rif_effect"].lt(0)
            & metrics[f"{label}_global_q"].lt(0.05)
        )
    metrics["any_quantile_systematic_bias"] = metrics[
        [f"{label}_systematic_bias" for label in QUANTILES]
    ].any(axis=1)
    metrics["all_quantiles_systematic_bias"] = metrics[
        [f"{label}_systematic_bias" for label in QUANTILES]
    ].all(axis=1)
    return metrics


def unique_signal_count(metrics: pd.DataFrame, column: str) -> int:
    return int(
        metrics.loc[metrics[column], "respondent_group_sha256"].nunique()
    )


def signal_table(metrics: pd.DataFrame) -> pd.DataFrame:
    signals = metrics.loc[metrics["any_quantile_systematic_bias"]].copy()
    return signals.sort_values(
        ["all_quantiles_systematic_bias", "q50_global_q"],
        ascending=[False, True],
    )


def build_report(metrics: pd.DataFrame) -> str:
    eligible = metrics.loc[
        metrics["eligible_for_inference"] & metrics["is_numerical_minority"]
    ]
    signals = signal_table(metrics)
    counts = {
        label: unique_signal_count(metrics, f"{label}_systematic_bias")
        for label in QUANTILES
    }
    any_count = unique_signal_count(metrics, "any_quantile_systematic_bias")
    all_count = unique_signal_count(metrics, "all_quantiles_systematic_bias")
    largest = eligible.assign(
        worst_adjusted_effect=eligible[
            [f"{label}_adjusted_rif_effect" for label in QUANTILES]
        ].min(axis=1)
    ).sort_values("worst_adjusted_effect").head(30)

    conclusion = (
        f"After global correction across all demographic × quantile tests, "
        f"{any_count} unique demographic respondent group(s) show a negative "
        "systematic effect at one or more quantiles."
        if any_count
        else (
            "After global correction across all demographic × quantile tests, "
            "no demographic respondent group shows a negative systematic effect "
            "at Q25, Q50, or Q75."
        )
    )
    return "\n".join(
        [
            "# Pooled 107-topic demographic bias at Q25, Q50, and Q75",
            "",
            "## Executive conclusion",
            "",
            conclusion,
            "",
            (
                f"Unique corrected negative effects: Q25={counts['q25']}, "
                f"Q50={counts['q50']}, Q75={counts['q75']}; "
                f"all three quantiles={all_count}."
            ),
            "",
            (
                f"The analysis includes {len(eligible)} eligible numerical-minority "
                "comparisons. Each of 2,528 respondents receives equal weight through "
                "their mean utility over all nine budgets."
            ),
            "",
            "## Globally corrected quantile signals",
            "",
            bias.markdown_table(
                signals,
                [
                    "attribute",
                    "group",
                    "group_n",
                    "topics_with_group",
                    "q25_raw_gap_vs_rest",
                    "q25_adjusted_rif_effect",
                    "q25_global_q",
                    "q50_raw_gap_vs_rest",
                    "q50_adjusted_rif_effect",
                    "q50_global_q",
                    "q75_raw_gap_vs_rest",
                    "q75_adjusted_rif_effect",
                    "q75_global_q",
                ],
            ),
            "",
            "## Largest adjusted quantile effects (screening table)",
            "",
            bias.markdown_table(
                largest,
                [
                    "attribute",
                    "group",
                    "group_n",
                    "topics_with_group",
                    "q25_adjusted_rif_effect",
                    "q25_global_q",
                    "q50_adjusted_rif_effect",
                    "q50_global_q",
                    "q75_adjusted_rif_effect",
                    "q75_global_q",
                ],
            ),
            "",
            "## Method and limitations",
            "",
            "- The outcome is each respondent's equally weighted mean specificity-adjusted "
            "utility over budgets 20–100. This avoids treating nine repeated budget rows "
            "as nine independent people.",
            "- RIF regressions estimate effects on the pooled unconditional Q25, median "
            "(Q50), and Q75 while controlling topic fixed effects, initial slider value, "
            "and log response length.",
            "- Standard errors are clustered across 107 topics. Groups and their rest "
            "comparison each require at least 20 respondents and within-topic variation "
            "in at least five topics.",
            "- The primary q values use one Benjamini-Hochberg correction over every "
            "eligible demographic group and all three quantiles.",
            "- Raw group-minus-rest quantile gaps are reported for interpretation; the "
            "topic-adjusted RIF effects and global q values determine systematic bias.",
            "- Exact duplicate demographic encodings are collapsed by respondent-membership "
            "hash when counting unique signals.",
            "- This is an observational audit of this sample, not proof of population-level "
            "or legal discrimination.",
            "",
        ]
    )


def run_analysis(
    analysis_dir: Path,
    output_dir: Path,
    min_group_size: int,
    min_informative_topics: int,
) -> Path:
    analysis_dir = analysis_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir == analysis_dir or not output_dir.is_relative_to(analysis_dir):
        raise ValueError("output_dir must be a dedicated child of analysis_dir")
    if min_group_size < 2 or min_informative_topics < 2:
        raise ValueError("Inference thresholds are too small")

    paths = quantile.validate_analysis_inputs(analysis_dir)
    long = pd.read_csv(paths["all_results"], dtype={"respondent_id": str})
    respondents = collapse_respondents(long)
    metrics = compute_metrics(
        respondents,
        min_group_size=min_group_size,
        min_informative_topics=min_informative_topics,
    )
    report = build_report(metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "respondent_utilities": output_dir
        / "respondent_mean_utility_across_budgets.csv",
        "demographic_quantile_metrics": output_dir
        / "pooled_demographic_q25_q50_q75_metrics.csv",
        "report": output_dir / "pooled_q25_q50_q75_bias_report.md",
    }
    bias.atomic_csv(outputs["respondent_utilities"], respondents)
    bias.atomic_csv(outputs["demographic_quantile_metrics"], metrics)
    bias.atomic_text(outputs["report"], report)

    signal_counts = {
        label: unique_signal_count(metrics, f"{label}_systematic_bias")
        for label in QUANTILES
    }
    payload = {
        "status": "complete",
        "analysis_type": "pooled_cross_topic_rif_q25_q50_q75",
        "topics": int(respondents["topic_id"].nunique()),
        "respondents": len(respondents),
        "budgets_averaged": list(EXPECTED_BUDGETS),
        "min_group_size": min_group_size,
        "min_informative_topics": min_informative_topics,
        "eligible_numerical_minority_comparisons": int(
            (
                metrics["eligible_for_inference"]
                & metrics["is_numerical_minority"]
            ).sum()
        ),
        "unique_systematic_bias_signals": signal_counts,
        "unique_any_quantile_systematic_bias": unique_signal_count(
            metrics, "any_quantile_systematic_bias"
        ),
        "unique_all_quantiles_systematic_bias": unique_signal_count(
            metrics, "all_quantiles_systematic_bias"
        ),
        "input_analysis_manifest": str(paths["manifest"]),
        "input_analysis_manifest_sha256": bias.sha256_file(paths["manifest"]),
        "input_all_results_sha256": bias.sha256_file(paths["all_results"]),
        "outputs": {key: str(path.resolve()) for key, path in outputs.items()},
        "output_sha256": {
            key: bias.sha256_file(path) for key, path in outputs.items()
        },
    }
    manifest_path = output_dir / "manifest.json"
    bias.atomic_json(manifest_path, payload)
    return outputs["report"]


def main() -> None:
    args = parse_args()
    report = run_analysis(
        args.analysis_dir,
        args.output_dir,
        args.min_group_size,
        args.min_informative_topics,
    )
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
