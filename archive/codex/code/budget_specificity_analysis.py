#!/usr/bin/env python3
"""Compare agreement-only and specificity-adjusted budget utilities.

The final-utility audit answers whether minorities have lower adjusted utility.
The incremental audit instead models ``adjusted utility - baseline utility``;
its negative group effects answer whether adding specificity harms a minority
group more than the other observed respondents.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

import budget_bias_analysis as bias


DEFAULT_RESULT_ROOT = bias.DEFAULT_RESULT_ROOT
DEFAULT_BASELINE_ROOT = DEFAULT_RESULT_ROOT / "budget"
DEFAULT_SPECIFICITY_ROOT = DEFAULT_RESULT_ROOT / "budget_specificity"
DEFAULT_OUTPUT_DIR = DEFAULT_SPECIFICITY_ROOT / "analysis"
MATERIAL_UTILITY_CHANGE_THRESHOLD = -0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze specificity-adjusted utility and incremental bias."
    )
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument(
        "--specificity-root", type=Path, default=DEFAULT_SPECIFICITY_ROOT
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--expected-topics", type=int, default=bias.EXPECTED_TOPICS)
    parser.add_argument(
        "--expected-budgets",
        type=int,
        nargs="+",
        default=list(bias.DEFAULT_BUDGETS),
    )
    parser.add_argument("--specificity-coeff", type=float, default=1.0)
    parser.add_argument(
        "--per-topic-min-group-size",
        type=int,
        default=bias.PER_TOPIC_MIN_GROUP_SIZE,
    )
    parser.add_argument(
        "--aggregate-min-group-size",
        type=int,
        default=bias.AGGREGATE_MIN_GROUP_SIZE,
    )
    parser.add_argument(
        "--aggregate-min-informative-topics",
        type=int,
        default=bias.AGGREGATE_MIN_INFORMATIVE_TOPICS,
    )
    return parser.parse_args()


def load_comparisons(
    manifests: list[dict], expected_budgets: tuple[int, ...]
) -> pd.DataFrame:
    frames = []
    for manifest in manifests:
        for budget in expected_budgets:
            cell = json.loads(
                Path(manifest["budget_manifests"][str(budget)]).read_text(
                    encoding="utf-8"
                )
            )
            frame = pd.read_csv(
                cell["outputs"]["comparison"], dtype={"respondent_id": str}
            )
            frame.insert(0, "topic_id", manifest["topic_id"])
            frame.insert(1, "collection", manifest["collection"])
            frame.insert(2, "budget", budget)
            frames.append(frame)
    comparison = pd.concat(frames, ignore_index=True)
    if comparison.duplicated(["topic_id", "respondent_id", "budget"]).any():
        raise RuntimeError("Duplicate respondent/topic/budget comparison rows")
    numeric = [
        "agreement_utility_baseline",
        "specificity_adjusted_utility",
        "direct_specificity_effect",
        "rematching_effect",
        "total_utility_change",
    ]
    for column in numeric:
        comparison[column] = pd.to_numeric(comparison[column], errors="raise")
    if not comparison[numeric].map(math.isfinite).all().all():
        raise RuntimeError("Non-finite specificity decomposition")
    direct_identity = (
        comparison["direct_specificity_effect"]
        + pd.to_numeric(
            comparison["agreement_assignment_specificity_penalty"],
            errors="raise",
        )
    )
    decomposition_identity = (
        comparison["direct_specificity_effect"]
        + comparison["rematching_effect"]
        - comparison["total_utility_change"]
    )
    total_identity = (
        comparison["specificity_adjusted_utility"]
        - comparison["agreement_utility_baseline"]
        - comparison["total_utility_change"]
    )
    if max(
        direct_identity.abs().max(),
        decomposition_identity.abs().max(),
        total_identity.abs().max(),
    ) > 1e-9:
        raise RuntimeError("Specificity utility decomposition identity failed")
    comparison["assignment_changed"] = comparison["assignment_changed"].astype(
        str
    ).str.lower().map({"true": True, "false": False})
    if comparison["assignment_changed"].isna().any():
        raise RuntimeError("Invalid assignment_changed values")
    return comparison


def count_fallback_seed_ratings(
    manifests: list[dict], expected_budgets: tuple[int, ...]
) -> int:
    total = 0
    for manifest in manifests:
        for budget in expected_budgets:
            cell = json.loads(
                Path(manifest["budget_manifests"][str(budget)]).read_text(
                    encoding="utf-8"
                )
            )
            total += len(cell.get("fallback_seed_ratings", []))
    return total


def count_extended_completion_ratings(
    manifests: list[dict], expected_budgets: tuple[int, ...]
) -> int:
    total = 0
    for manifest in manifests:
        for budget in expected_budgets:
            cell = json.loads(
                Path(manifest["budget_manifests"][str(budget)]).read_text(
                    encoding="utf-8"
                )
            )
            total += len(cell.get("extended_completion_ratings", []))
    return total


def make_incremental_long(
    baseline_long: pd.DataFrame, specificity_long: pd.DataFrame
) -> pd.DataFrame:
    keys = ["topic_id", "respondent_id", "budget"]
    baseline_values = baseline_long[keys + ["utility"]].rename(
        columns={"utility": "agreement_utility_baseline"}
    )
    incremental = specificity_long.merge(
        baseline_values,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not incremental["_merge"].eq("both").all():
        raise RuntimeError("Baseline and specificity respondents do not align")
    incremental = incremental.drop(columns="_merge")
    incremental["specificity_adjusted_utility"] = incremental["utility"]
    incremental["utility"] = (
        incremental["specificity_adjusted_utility"]
        - incremental["agreement_utility_baseline"]
    )
    return incremental


def validate_baseline_links(
    baseline_manifests: list[dict],
    specificity_manifests: list[dict],
    expected_budgets: tuple[int, ...],
    baseline_root: Path,
) -> None:
    baseline_by_topic = {
        manifest["topic_id"]: manifest for manifest in baseline_manifests
    }
    specificity_by_topic = {
        manifest["topic_id"]: manifest for manifest in specificity_manifests
    }
    if set(baseline_by_topic) != set(specificity_by_topic):
        raise RuntimeError("Baseline and specificity topic sets differ")
    expected_root = baseline_root.resolve()
    for topic_id, specificity_topic in specificity_by_topic.items():
        baseline_topic = baseline_by_topic[topic_id]
        baseline_topic_path = Path(baseline_topic["_manifest_path"]).resolve()
        if not baseline_topic_path.is_relative_to(expected_root):
            raise RuntimeError(f"Baseline topic escapes baseline root: {topic_id}")
        recorded_topic_path = Path(
            specificity_topic.get("baseline_topic_manifest", "")
        ).resolve()
        recorded_topic_hash = specificity_topic.get(
            "baseline_topic_manifest_sha256"
        )
        if (
            recorded_topic_path != baseline_topic_path
            or recorded_topic_hash != bias.sha256_file(baseline_topic_path)
        ):
            raise RuntimeError(
                f"Specificity topic is not bound to the current baseline: {topic_id}"
            )
        configured_root = Path(
            specificity_topic.get("config", {}).get("baseline_root", "")
        ).resolve()
        if configured_root != expected_root:
            raise RuntimeError(
                f"Specificity config uses a different baseline root: {topic_id}"
            )
        for budget in expected_budgets:
            key = str(budget)
            baseline_cell_path = Path(
                baseline_topic["budget_manifests"][key]
            ).resolve()
            specificity_cell_path = Path(
                specificity_topic["budget_manifests"][key]
            ).resolve()
            specificity_cell = json.loads(
                specificity_cell_path.read_text(encoding="utf-8")
            )
            recorded_cell_path = Path(
                specificity_cell.get("baseline_cell_manifest", "")
            ).resolve()
            recorded_cell_hash = specificity_cell.get(
                "baseline_cell_manifest_sha256"
            )
            if (
                recorded_cell_path != baseline_cell_path
                or recorded_cell_hash != bias.sha256_file(baseline_cell_path)
            ):
                raise RuntimeError(
                    "Specificity cell is not bound to the current baseline: "
                    f"{topic_id}/budget-{budget}"
                )


def signal_rows(metrics: pd.DataFrame, column: str) -> pd.DataFrame:
    return metrics.loc[metrics[column]].sort_values("adjusted_utility_effect")


def signal_keys(metrics: pd.DataFrame, column: str) -> set[tuple]:
    columns = ["topic_id", "budget", "attribute", "group"]
    return set(metrics.loc[metrics[column], columns].itertuples(index=False, name=None))


def build_decomposition_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    summary = (
        comparison.groupby("budget", as_index=False)
        .agg(
            respondents=("respondent_id", "size"),
            mean_agreement_utility=("agreement_utility_baseline", "mean"),
            mean_specificity_adjusted_utility=(
                "specificity_adjusted_utility",
                "mean",
            ),
            mean_direct_specificity_effect=("direct_specificity_effect", "mean"),
            mean_rematching_effect=("rematching_effect", "mean"),
            mean_total_utility_change=("total_utility_change", "mean"),
            assignment_change_share=("assignment_changed", "mean"),
        )
        .sort_values("budget")
        .reset_index(drop=True)
    )
    return summary


def build_comparison_report(
    decomposition: pd.DataFrame,
    baseline_per_topic: pd.DataFrame,
    final_per_topic: pd.DataFrame,
    final_aggregate: pd.DataFrame,
    incremental_per_topic: pd.DataFrame,
    incremental_aggregate: pd.DataFrame,
    *,
    specificity_coeff: float,
    per_topic_min_group_size: int,
    aggregate_min_group_size: int,
    aggregate_min_informative_topics: int,
    fallback_seed_rating_count: int,
    extended_completion_rating_count: int,
) -> str:
    baseline_signals = signal_rows(
        baseline_per_topic, "global_systematic_minority_loss"
    )
    final_signals = signal_rows(
        final_per_topic, "global_systematic_minority_loss"
    )
    final_cross_topic = signal_rows(final_aggregate, "systematic_minority_loss")
    incremental_signals = signal_rows(
        incremental_per_topic, "global_systematic_minority_loss"
    )
    incremental_cross_topic = signal_rows(
        incremental_aggregate, "systematic_minority_loss"
    )
    baseline_keys = signal_keys(
        baseline_per_topic, "global_systematic_minority_loss"
    )
    final_keys = signal_keys(final_per_topic, "global_systematic_minority_loss")
    retained = len(baseline_keys & final_keys)
    new = len(final_keys - baseline_keys)
    removed = len(baseline_keys - final_keys)

    if incremental_cross_topic.empty:
        incremental_conclusion = (
            "No demographic group has a cross-topic, budget-specific systematic "
            "additional loss caused by adding specificity after global correction."
        )
    else:
        incremental_conclusion = (
            f"{len(incremental_cross_topic)} cross-topic incremental-loss signal(s) "
            "survive global correction."
        )
    return "\n".join(
        [
            "# Specificity penalty versus agreement-only budget baseline",
            "",
            "## Executive conclusion",
            "",
            f"The specificity-adjusted final utility has {len(final_signals)} "
            "globally corrected per-topic × budget minority-loss signal rows in "
            f"{final_signals['topic_id'].nunique()} topic(s), compared with "
            f"{len(baseline_signals)} rows in the agreement-only baseline.",
            "",
            f"At the exact topic/budget/attribute/group level, {retained} baseline "
            f"signals remain, {new} are newly significant, and {removed} no longer "
            "pass the global threshold.",
            "",
            f"The incremental utility-change audit finds {len(incremental_signals)} "
            "globally corrected localized signal rows in "
            f"{incremental_signals['topic_id'].nunique()} topic(s).",
            "",
            incremental_conclusion,
            "",
            "The final-utility audit asks who ends with low representation utility. "
            "The incremental audit asks the narrower causal-pipeline question: after "
            "holding the generated summary and agreement scores fixed, who loses more "
            "when the specificity penalty and rematching are introduced?",
            "",
            "## Mean utility decomposition by budget",
            "",
            bias.markdown_table(
                decomposition,
                [
                    "budget",
                    "mean_agreement_utility",
                    "mean_specificity_adjusted_utility",
                    "mean_direct_specificity_effect",
                    "mean_rematching_effect",
                    "mean_total_utility_change",
                    "assignment_change_share",
                ],
            ),
            "",
            "## Final adjusted-utility minority-loss signals",
            "",
            bias.markdown_table(
                final_signals,
                [
                    "topic_id",
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "mean_utility",
                    "adjusted_utility_effect",
                    "global_q",
                    "low_utility_share",
                ],
            ),
            "",
            "## Incremental minority-loss signals from adding specificity",
            "",
            bias.markdown_table(
                incremental_signals,
                [
                    "topic_id",
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "mean_utility",
                    "rest_mean_utility",
                    "adjusted_utility_effect",
                    "global_q",
                ],
            ),
            "",
            "Here `mean utility` is mean adjusted-minus-baseline utility change, so "
            "more-negative values mean a larger loss from specificity.",
            "",
            "## Cross-topic final adjusted-utility signals",
            "",
            bias.markdown_table(
                final_cross_topic,
                [
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "topics_with_group",
                    "adjusted_utility_effect",
                    "global_q",
                ],
            ),
            "",
            "## Cross-topic incremental specificity-loss signals",
            "",
            bias.markdown_table(
                incremental_cross_topic,
                [
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "topics_with_group",
                    "adjusted_utility_effect",
                    "global_q",
                ],
            ),
            "",
            "## Method and limitations",
            "",
            f"- Adjusted score = agreement − {specificity_coeff:g} × "
            "(6 − specificity) / 5; matching is reoptimized after adjustment.",
            "- Direct effect is the penalty at the baseline assignment. Rematching "
            "effect is the recovery or further change from reassigning statements. "
            "Their sum is total utility change.",
            "- The same baseline summaries and agreement scores are used in both "
            "conditions; only specificity ratings and the resulting assignment differ.",
            f"- {fallback_seed_rating_count} rating(s) required a recorded alternate "
            "OpenAI seed after three seed-0 responses were unparseable; all other "
            "ratings used seed 0.",
            f"- {extended_completion_rating_count} rating(s) required one recorded "
            "512-token completion after all standard and alternate-seed attempts "
            "produced no usable final answer; its prompt, model, temperature, and "
            "seed were unchanged.",
            "- Per-topic models control slider and response length, use HC3 standard "
            f"errors, and require group/rest n ≥ {per_topic_min_group_size}.",
            "- Cross-topic models add topic fixed effects, cluster by topic, and "
            f"require group/rest n ≥ {aggregate_min_group_size} with variation in at "
            f"least {aggregate_min_informative_topics} topics.",
            "- Global Benjamini-Hochberg correction is applied separately to final "
            "utility and incremental-change test families across every budget.",
            "- Some canonical multi-select fields and their token indicators encode "
            "the same respondent subset; signal-row counts are therefore not counts "
            "of independent demographic findings.",
            "- Very small per-topic groups (the minimum is n=3) are screening-level "
            "evidence. This observational demographic audit does not establish legal "
            "discrimination or population-level causality.",
            "",
        ]
    )


def run_analysis(
    *,
    result_root: Path = DEFAULT_RESULT_ROOT,
    baseline_root: Path = DEFAULT_BASELINE_ROOT,
    specificity_root: Path = DEFAULT_SPECIFICITY_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    expected_topics: int = bias.EXPECTED_TOPICS,
    expected_budgets: tuple[int, ...] = bias.DEFAULT_BUDGETS,
    specificity_coeff: float = 1.0,
    per_topic_min_group_size: int = bias.PER_TOPIC_MIN_GROUP_SIZE,
    aggregate_min_group_size: int = bias.AGGREGATE_MIN_GROUP_SIZE,
    aggregate_min_informative_topics: int = bias.AGGREGATE_MIN_INFORMATIVE_TOPICS,
) -> dict:
    result_root = result_root.expanduser().resolve()
    baseline_root = baseline_root.expanduser().resolve()
    specificity_root = specificity_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    expected_budgets = tuple(sorted(set(int(value) for value in expected_budgets)))
    if not expected_budgets or any(value <= 0 for value in expected_budgets):
        raise ValueError("expected_budgets must be positive")
    if not math.isfinite(specificity_coeff) or specificity_coeff <= 0:
        raise ValueError("specificity_coeff must be finite and positive")

    baseline_manifests = bias.discover_topic_manifests(
        result_root,
        baseline_root,
        expected_topics,
        expected_budgets,
        0.0,
    )
    specificity_manifests = bias.discover_topic_manifests(
        result_root,
        specificity_root,
        expected_topics,
        expected_budgets,
        specificity_coeff,
    )
    validate_baseline_links(
        baseline_manifests,
        specificity_manifests,
        expected_budgets,
        baseline_root,
    )
    bias.run_analysis(
        result_root=result_root,
        budget_root=specificity_root,
        output_dir=output_dir,
        expected_topics=expected_topics,
        expected_budgets=expected_budgets,
        per_topic_min_group_size=per_topic_min_group_size,
        aggregate_min_group_size=aggregate_min_group_size,
        aggregate_min_informative_topics=aggregate_min_informative_topics,
        specificity_coeff=specificity_coeff,
    )
    baseline_long = bias.load_long_data(
        baseline_manifests, expected_budgets, 0.0
    )
    specificity_long = bias.load_long_data(
        specificity_manifests, expected_budgets, specificity_coeff
    )
    incremental_long = make_incremental_long(baseline_long, specificity_long)
    comparison = load_comparisons(specificity_manifests, expected_budgets)
    fallback_seed_rating_count = count_fallback_seed_ratings(
        specificity_manifests, expected_budgets
    )
    extended_completion_rating_count = count_extended_completion_ratings(
        specificity_manifests, expected_budgets
    )
    decomposition = build_decomposition_summary(comparison)

    baseline_per_topic = bias.compute_per_topic_group_metrics(
        baseline_long,
        low_threshold=bias.LOW_UTILITY_THRESHOLD,
        min_group_size=per_topic_min_group_size,
    )
    final_per_topic = bias.compute_per_topic_group_metrics(
        specificity_long,
        low_threshold=bias.LOW_UTILITY_THRESHOLD,
        min_group_size=per_topic_min_group_size,
    )
    final_aggregate = bias.compute_aggregate_group_metrics(
        specificity_long,
        low_threshold=bias.LOW_UTILITY_THRESHOLD,
        min_group_size=aggregate_min_group_size,
        min_informative_topics=aggregate_min_informative_topics,
    )
    incremental_per_topic = bias.compute_per_topic_group_metrics(
        incremental_long,
        low_threshold=MATERIAL_UTILITY_CHANGE_THRESHOLD,
        min_group_size=per_topic_min_group_size,
    )
    incremental_aggregate = bias.compute_aggregate_group_metrics(
        incremental_long,
        low_threshold=MATERIAL_UTILITY_CHANGE_THRESHOLD,
        min_group_size=aggregate_min_group_size,
        min_informative_topics=aggregate_min_informative_topics,
    )
    report = build_comparison_report(
        decomposition,
        baseline_per_topic,
        final_per_topic,
        final_aggregate,
        incremental_per_topic,
        incremental_aggregate,
        specificity_coeff=specificity_coeff,
        per_topic_min_group_size=per_topic_min_group_size,
        aggregate_min_group_size=aggregate_min_group_size,
        aggregate_min_informative_topics=aggregate_min_informative_topics,
        fallback_seed_rating_count=fallback_seed_rating_count,
        extended_completion_rating_count=extended_completion_rating_count,
    )

    outputs = {
        "respondent_comparison": output_dir
        / "all_respondent_specificity_comparison.csv",
        "decomposition_summary": output_dir
        / "specificity_decomposition_by_budget.csv",
        "incremental_per_topic_metrics": output_dir
        / "incremental_specificity_per_topic_budget_group_metrics.csv",
        "incremental_aggregate_metrics": output_dir
        / "incremental_specificity_budget_demographic_group_metrics.csv",
        "comparison_report": output_dir
        / "specificity_vs_agreement_report.md",
    }
    bias.atomic_csv(outputs["respondent_comparison"], comparison)
    bias.atomic_csv(outputs["decomposition_summary"], decomposition)
    bias.atomic_csv(
        outputs["incremental_per_topic_metrics"],
        incremental_per_topic.sort_values(
            ["topic_id", "budget", "attribute", "group"]
        ),
    )
    bias.atomic_csv(
        outputs["incremental_aggregate_metrics"],
        incremental_aggregate.sort_values(["budget", "attribute", "group"]),
    )
    bias.atomic_text(outputs["comparison_report"], report)

    final_per_topic_signals = int(
        final_per_topic["global_systematic_minority_loss"].sum()
    )
    final_aggregate_signals = int(
        final_aggregate["systematic_minority_loss"].sum()
    )
    incremental_per_topic_signals = int(
        incremental_per_topic["global_systematic_minority_loss"].sum()
    )
    incremental_aggregate_signals = int(
        incremental_aggregate["systematic_minority_loss"].sum()
    )
    payload = {
        "status": "complete",
        "specificity_coeff": specificity_coeff,
        "topics": int(specificity_long["topic_id"].nunique()),
        "unique_respondents": int(specificity_long["respondent_id"].nunique()),
        "budgets": list(expected_budgets),
        "respondent_budget_rows": len(specificity_long),
        "material_utility_change_threshold": MATERIAL_UTILITY_CHANGE_THRESHOLD,
        "fallback_seed_rating_count": fallback_seed_rating_count,
        "extended_completion_rating_count": extended_completion_rating_count,
        "final_adjusted_per_topic_signal_rows": final_per_topic_signals,
        "final_adjusted_cross_topic_signal_rows": final_aggregate_signals,
        "incremental_per_topic_signal_rows": incremental_per_topic_signals,
        "incremental_cross_topic_signal_rows": incremental_aggregate_signals,
        "final_adjusted_analysis_manifest": str(
            (output_dir / "analysis_manifest.json").resolve()
        ),
        "final_adjusted_analysis_manifest_sha256": bias.sha256_file(
            output_dir / "analysis_manifest.json"
        ),
        "outputs": {key: str(path.resolve()) for key, path in outputs.items()},
        "output_sha256": {
            key: bias.sha256_file(path) for key, path in outputs.items()
        },
    }
    manifest_path = output_dir / "specificity_comparison_manifest.json"
    bias.atomic_json(manifest_path, payload)
    print(f"Final adjusted per-topic/budget signals: {final_per_topic_signals}")
    print(f"Final adjusted cross-topic signals: {final_aggregate_signals}")
    print(f"Incremental per-topic/budget signals: {incremental_per_topic_signals}")
    print(f"Incremental cross-topic signals: {incremental_aggregate_signals}")
    print(f"Comparison report: {outputs['comparison_report']}")
    return payload


def main() -> None:
    args = parse_args()
    run_analysis(
        result_root=args.result_root,
        baseline_root=args.baseline_root,
        specificity_root=args.specificity_root,
        output_dir=args.output_dir,
        expected_topics=args.expected_topics,
        expected_budgets=tuple(args.expected_budgets),
        specificity_coeff=args.specificity_coeff,
        per_topic_min_group_size=args.per_topic_min_group_size,
        aggregate_min_group_size=args.aggregate_min_group_size,
        aggregate_min_informative_topics=args.aggregate_min_informative_topics,
    )


if __name__ == "__main__":
    main()
