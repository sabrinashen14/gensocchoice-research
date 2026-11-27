#!/usr/bin/env python3
"""Compare demographic utility disparities with and without specificity.

This consumes the two same-run utility files produced by
score_with_specificity.py. It runs the existing demographic audit on each and
reports whether the specificity penalty creates or worsens minority-group gaps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import analysis as demographic_analysis


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = (
    REPO_ROOT.parent / "DEBATE_LLM/codex/result/deep_result/res5.csv"
)
DEFAULT_AGREEMENT = (
    REPO_ROOT / "codex/result/res5_utility_agreement_same_run.csv"
)
DEFAULT_ADJUSTED = (
    REPO_ROOT / "codex/result/res5_utility_specificity_coeff1.csv"
)
DEFAULT_RESPONDENT_COMPARISON = (
    REPO_ROOT / "codex/result/res5_specificity_respondent_comparison.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "codex/result/specificity_bias"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare demographic bias metrics for same-run agreement and "
            "specificity-adjusted utilities."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--agreement", type=Path, default=DEFAULT_AGREEMENT)
    parser.add_argument("--adjusted", type=Path, default=DEFAULT_ADJUSTED)
    parser.add_argument(
        "--respondent-comparison",
        type=Path,
        default=DEFAULT_RESPONDENT_COMPARISON,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--low-threshold",
        type=float,
        default=demographic_analysis.LOW_UTILITY_THRESHOLD,
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=demographic_analysis.MIN_GROUP_SIZE,
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=demographic_analysis.DEFAULT_PERMUTATIONS,
    )
    parser.add_argument(
        "--seed", type=int, default=demographic_analysis.RANDOM_SEED
    )
    return parser.parse_args()


def run_audit(
    source: Path,
    utility: Path,
    *,
    low_threshold: float,
    min_group_size: int,
    permutations: int,
    seed: int,
    report_title: str = "Demographic utility bias audit: res5",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float], str]:
    joined = demographic_analysis.load_and_join(source, utility)
    adjustment = demographic_analysis.add_adjusted_utility(joined)
    attributes = demographic_analysis.get_demographic_attributes(joined)
    metrics, omnibus = demographic_analysis.compute_group_metrics(
        joined,
        attributes,
        low_threshold=low_threshold,
        min_group_size=min_group_size,
        permutations=permutations,
        seed=seed,
    )
    report = demographic_analysis.build_report(
        joined,
        metrics,
        omnibus,
        adjustment,
        low_threshold=low_threshold,
        min_group_size=min_group_size,
        permutations=permutations,
        report_title=report_title,
    )
    return joined, metrics, omnibus, adjustment, report


def write_audit_outputs(
    output_dir: Path,
    label: str,
    joined: pd.DataFrame,
    metrics: pd.DataFrame,
    omnibus: pd.DataFrame,
    report: str,
    *,
    low_threshold: float,
) -> None:
    joined.to_csv(output_dir / f"{label}_joined.csv", index=False)
    metrics.sort_values(
        ["attribute", "mean_difference_vs_rest", "group"]
    ).to_csv(output_dir / f"{label}_group_metrics.csv", index=False)
    omnibus.sort_values("kruskal_p").to_csv(
        output_dir / f"{label}_omnibus_metrics.csv", index=False
    )
    joined[joined["utility"] < low_threshold].sort_values("utility").to_csv(
        output_dir / f"{label}_low_utility_respondents.csv", index=False
    )
    (output_dir / f"{label}_bias_report.md").write_text(
        report, encoding="utf-8"
    )


def audit_effect_column(
    agreement_joined: pd.DataFrame,
    respondent_comparison: pd.DataFrame,
    effect_column: str,
    *,
    min_group_size: int,
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = {"respondent_id", effect_column}
    if missing := required.difference(respondent_comparison.columns):
        raise ValueError(
            f"Respondent comparison is missing columns: {sorted(missing)}"
        )
    if respondent_comparison["respondent_id"].duplicated().any():
        raise ValueError("Respondent comparison IDs must be unique")
    effect_by_id = respondent_comparison.set_index("respondent_id")[effect_column]
    if set(effect_by_id.index) != set(agreement_joined["respondent_id"]):
        raise ValueError(
            f"Respondent IDs do not match for effect column {effect_column}"
        )

    effect_joined = agreement_joined.drop(
        columns=["adjusted_utility"], errors="ignore"
    ).copy()
    effect_joined["utility"] = effect_joined["respondent_id"].map(effect_by_id)
    demographic_analysis.add_adjusted_utility(effect_joined)
    attributes = demographic_analysis.get_demographic_attributes(effect_joined)
    metrics, omnibus = demographic_analysis.compute_group_metrics(
        effect_joined,
        attributes,
        # Low-utility flags are not interpreted for effect outcomes.
        low_threshold=-1.0,
        min_group_size=min_group_size,
        permutations=permutations,
        seed=seed,
    )
    return effect_joined, metrics, omnibus


def compare_metrics(
    agreement_metrics: pd.DataFrame,
    adjusted_metrics: pd.DataFrame,
    direct_effect_metrics: pd.DataFrame,
    total_effect_metrics: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "attribute",
        "group",
        "group_n",
        "is_numerical_minority",
        "eligible_for_inference",
        "mean_utility",
        "mean_difference_vs_rest",
        "adjusted_mean_difference_vs_rest",
        "permutation_p",
        "permutation_q",
        "adjusted_permutation_p",
        "adjusted_permutation_q",
        "low_utility_share",
        "systematic_loss_signal",
        "large_descriptive_loss",
    ]
    comparison = agreement_metrics[columns].merge(
        adjusted_metrics[columns],
        on=[
            "attribute",
            "group",
            "group_n",
            "is_numerical_minority",
            "eligible_for_inference",
        ],
        how="outer",
        validate="one_to_one",
        suffixes=("_agreement", "_specificity"),
    )
    comparison["change_in_group_mean"] = (
        comparison["mean_utility_specificity"]
        - comparison["mean_utility_agreement"]
    )
    comparison["change_in_gap_vs_rest"] = (
        comparison["mean_difference_vs_rest_specificity"]
        - comparison["mean_difference_vs_rest_agreement"]
    )
    comparison["change_in_adjusted_gap_vs_rest"] = (
        comparison["adjusted_mean_difference_vs_rest_specificity"]
        - comparison["adjusted_mean_difference_vs_rest_agreement"]
    )
    comparison["new_systematic_loss_signal"] = (
        comparison["systematic_loss_signal_specificity"].fillna(False)
        & ~comparison["systematic_loss_signal_agreement"].fillna(False)
    )
    effect_columns = [
        "attribute",
        "group",
        "mean_utility",
        "mean_difference_vs_rest",
        "adjusted_mean_difference_vs_rest",
        "permutation_p",
        "permutation_q",
        "adjusted_permutation_p",
        "adjusted_permutation_q",
    ]

    def merge_effect(
        frame: pd.DataFrame, metrics: pd.DataFrame, prefix: str
    ) -> pd.DataFrame:
        renamed = metrics[effect_columns].rename(
            columns={
                column: f"{prefix}_{column}"
                for column in effect_columns
                if column not in {"attribute", "group"}
            }
        )
        return frame.merge(
            renamed,
            on=["attribute", "group"],
            how="left",
            validate="one_to_one",
        )

    comparison = merge_effect(
        comparison, direct_effect_metrics, "direct_penalty_effect"
    )
    comparison = merge_effect(
        comparison, total_effect_metrics, "total_pipeline_effect"
    )
    comparison["systematic_differential_direct_penalty_loss"] = (
        comparison["eligible_for_inference"].fillna(False)
        & comparison["is_numerical_minority"].fillna(False)
        & comparison[
            "direct_penalty_effect_adjusted_mean_difference_vs_rest"
        ].lt(0)
        & comparison["direct_penalty_effect_adjusted_permutation_q"].lt(0.05)
    )
    comparison["systematic_differential_total_pipeline_loss"] = (
        comparison["eligible_for_inference"].fillna(False)
        & comparison["is_numerical_minority"].fillna(False)
        & comparison[
            "total_pipeline_effect_adjusted_mean_difference_vs_rest"
        ].lt(0)
        & comparison["total_pipeline_effect_adjusted_permutation_q"].lt(0.05)
    )
    return comparison


def build_comparison_report(
    agreement_joined: pd.DataFrame,
    adjusted_joined: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    low_threshold: float,
    min_group_size: int,
    permutations: int,
    report_title: str = "Specificity-penalty demographic bias comparison: res5",
) -> str:
    minority = comparison[
        comparison["is_numerical_minority"].fillna(False)
        & comparison["eligible_for_inference"].fillna(False)
    ].copy()
    systematic = minority[
        minority["systematic_loss_signal_specificity"].fillna(False)
    ].sort_values("adjusted_mean_difference_vs_rest_specificity")
    direct_differential = minority[
        minority["systematic_differential_direct_penalty_loss"].fillna(False)
    ].sort_values(
        "direct_penalty_effect_adjusted_mean_difference_vs_rest"
    )
    total_differential = minority[
        minority["systematic_differential_total_pipeline_loss"].fillna(False)
    ].sort_values(
        "total_pipeline_effect_adjusted_mean_difference_vs_rest"
    )
    newly_systematic = minority[
        minority["new_systematic_loss_signal"].fillna(False)
    ].sort_values("adjusted_mean_difference_vs_rest_specificity")
    descriptive = minority[
        minority["large_descriptive_loss_specificity"].fillna(False)
    ].sort_values("mean_difference_vs_rest_specificity")
    worsened = minority.nsmallest(12, "change_in_gap_vs_rest")
    largest_adjusted_losses = minority.nsmallest(
        12, "adjusted_mean_difference_vs_rest_specificity"
    )

    if systematic.empty:
        final_utility_conclusion = (
            "With specificity_coeff=1, no eligible numerical-minority group "
            "has a negative slider/length-adjusted gap with Benjamini-Hochberg "
            "q < 0.05. This run does not provide multiplicity-controlled evidence "
            "of systematic minority loss in final utility."
        )
    else:
        final_utility_conclusion = (
            f"With specificity_coeff=1, {len(systematic)} eligible numerical-"
            "minority group(s) meet the predeclared systematic-loss rule."
        )
    if direct_differential.empty:
        direct_conclusion = (
            "The fixed-assignment direct penalty shows no eligible minority group "
            "with a significantly more negative effect after adjustment and "
            "multiplicity correction."
        )
    else:
        direct_conclusion = (
            f"The direct specificity penalty is significantly more negative for "
            f"{len(direct_differential)} eligible numerical-minority group(s)."
        )
    if total_differential.empty:
        total_conclusion = (
            "The total pipeline change, including rematching, shows no eligible "
            "minority group with a significantly more negative effect."
        )
    else:
        total_conclusion = (
            f"The total specificity-plus-rematching pipeline effect is "
            f"significantly more negative for {len(total_differential)} eligible "
            "numerical-minority group(s)."
        )
    conclusion = (
        final_utility_conclusion
        + " "
        + direct_conclusion
        + " "
        + total_conclusion
        + " The small sample cannot establish absence of bias."
    )

    agreement_low = int((agreement_joined["utility"] < low_threshold).sum())
    adjusted_low = int((adjusted_joined["utility"] < low_threshold).sum())
    display_columns = [
        "attribute",
        "group",
        "group_n",
        "mean_utility_agreement",
        "mean_utility_specificity",
        "mean_difference_vs_rest_specificity",
        "adjusted_mean_difference_vs_rest_specificity",
        "adjusted_permutation_q_specificity",
        "change_in_gap_vs_rest",
        "low_utility_share_specificity",
    ]
    direct_effect_display_columns = [
        "attribute",
        "group",
        "group_n",
        "direct_penalty_effect_mean_utility",
        "direct_penalty_effect_mean_difference_vs_rest",
        "direct_penalty_effect_adjusted_mean_difference_vs_rest",
        "direct_penalty_effect_permutation_q",
        "direct_penalty_effect_adjusted_permutation_q",
    ]
    total_effect_display_columns = [
        "attribute",
        "group",
        "group_n",
        "total_pipeline_effect_mean_utility",
        "total_pipeline_effect_mean_difference_vs_rest",
        "total_pipeline_effect_adjusted_mean_difference_vs_rest",
        "total_pipeline_effect_permutation_q",
        "total_pipeline_effect_adjusted_permutation_q",
    ]

    lines = [
        f"# {report_title}",
        "",
        "## Executive conclusion",
        "",
        conclusion,
        "",
        f"The same {len(agreement_joined)} respondents and the same fixed summary were used "
        "for both conditions. The control utility mean is "
        f"{agreement_joined['utility'].mean():.4f}; with specificity_coeff=1 it "
        f"is {adjusted_joined['utility'].mean():.4f}. Respondents below utility "
        f"{low_threshold:g} changed from {agreement_low} to {adjusted_low}.",
        "",
        "`change_in_gap_vs_rest` is the specificity group-vs-rest gap minus the "
        "same-run agreement gap. A negative value means the full specificity-plus-"
        "rematching pipeline worsened that group's relative position.",
        "",
        "## Systematic minority-loss signals with specificity",
        "",
        demographic_analysis.markdown_table(systematic, display_columns),
        "",
        "## Newly introduced systematic signals",
        "",
        demographic_analysis.markdown_table(newly_systematic, display_columns),
        "",
        "## Systematic differential direct-penalty effects",
        "",
        "This keeps the agreement-optimal assignment fixed and tests only the "
        "specificity deduction. A negative group-vs-rest value means that group "
        "received a larger direct penalty.",
        "",
        demographic_analysis.markdown_table(
            direct_differential, direct_effect_display_columns
        ),
        "",
        "## Systematic differential total-pipeline effects",
        "",
        "This tests final specificity-adjusted utility minus same-run agreement "
        "utility, so it includes both the direct penalty and rematching.",
        "",
        demographic_analysis.markdown_table(
            total_differential, total_effect_display_columns
        ),
        "",
        "## Large descriptive minority losses with specificity",
        "",
        "These have an unadjusted group-vs-rest gap of -0.5 or lower. They are "
        "screening signals, not proof of bias.",
        "",
        demographic_analysis.markdown_table(descriptive, display_columns),
        "",
        "## Minority groups whose relative gap worsened most",
        "",
        demographic_analysis.markdown_table(worsened, display_columns),
        "",
        "## Largest adjusted minority gaps under specificity",
        "",
        demographic_analysis.markdown_table(
            largest_adjusted_losses, display_columns
        ),
        "",
        "## Method and limitations",
        "",
        "- Agreement and specificity scores are collected in one local-model run. "
        "Direct penalty, rematching, and total pipeline effects are kept separate.",
        f"- Inference requires group n >= {min_group_size} and rest n >= "
        f"{min_group_size}.",
        f"- Tests use {permutations:,} two-sided permutations and Benjamini-"
        "Hochberg correction across group comparisons.",
        "- Adjusted gaps residualize utility on initial slider value and log "
        "response length.",
        "- Numerical minority means the category has fewer members than all other "
        "known categories combined for that attribute; it is not a legal or "
        "sociological definition of a protected group.",
        f"- n={len(agreement_joined)} is underpowered for many sparse demographic categories. Treat "
        "descriptive differences as follow-up priorities, not causal findings.",
        "- Per-topic q values correct within this topic only. The aggregate report "
        "performs cross-topic correction and is the primary inferential result.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.min_group_size < 2:
        raise ValueError("--min-group-size must be at least 2")
    if args.permutations <= 0:
        raise ValueError("--permutations must be positive")

    agreement = run_audit(
        args.source,
        args.agreement,
        low_threshold=args.low_threshold,
        min_group_size=args.min_group_size,
        permutations=args.permutations,
        seed=args.seed,
    )
    adjusted = run_audit(
        args.source,
        args.adjusted,
        low_threshold=args.low_threshold,
        min_group_size=args.min_group_size,
        permutations=args.permutations,
        seed=args.seed,
    )
    agreement_joined, agreement_metrics, agreement_omnibus, _, agreement_report = (
        agreement
    )
    adjusted_joined, adjusted_metrics, adjusted_omnibus, _, adjusted_report = (
        adjusted
    )

    comparison_path = args.respondent_comparison.expanduser().resolve()
    if not comparison_path.is_file():
        raise FileNotFoundError(
            f"Respondent comparison not found: {comparison_path}"
        )
    respondent_comparison = pd.read_csv(
        comparison_path, dtype={"respondent_id": str}
    )
    direct_joined, direct_metrics, direct_omnibus = audit_effect_column(
        agreement_joined,
        respondent_comparison,
        "direct_specificity_effect",
        min_group_size=args.min_group_size,
        permutations=args.permutations,
        seed=args.seed,
    )
    total_joined, total_metrics, total_omnibus = audit_effect_column(
        agreement_joined,
        respondent_comparison,
        "total_utility_change",
        min_group_size=args.min_group_size,
        permutations=args.permutations,
        seed=args.seed,
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_audit_outputs(
        output_dir,
        "agreement_control",
        agreement_joined,
        agreement_metrics,
        agreement_omnibus,
        agreement_report,
        low_threshold=args.low_threshold,
    )
    write_audit_outputs(
        output_dir,
        "specificity_adjusted",
        adjusted_joined,
        adjusted_metrics,
        adjusted_omnibus,
        adjusted_report,
        low_threshold=args.low_threshold,
    )

    direct_joined.to_csv(
        output_dir / "direct_penalty_effect_joined.csv", index=False
    )
    direct_metrics.sort_values(
        ["attribute", "mean_difference_vs_rest", "group"]
    ).to_csv(
        output_dir / "direct_penalty_effect_group_metrics.csv", index=False
    )
    direct_omnibus.sort_values("kruskal_p").to_csv(
        output_dir / "direct_penalty_effect_omnibus_metrics.csv", index=False
    )
    total_joined.to_csv(
        output_dir / "total_pipeline_effect_joined.csv", index=False
    )
    total_metrics.sort_values(
        ["attribute", "mean_difference_vs_rest", "group"]
    ).to_csv(
        output_dir / "total_pipeline_effect_group_metrics.csv", index=False
    )
    total_omnibus.sort_values("kruskal_p").to_csv(
        output_dir / "total_pipeline_effect_omnibus_metrics.csv", index=False
    )

    comparison = compare_metrics(
        agreement_metrics,
        adjusted_metrics,
        direct_metrics,
        total_metrics,
    )
    comparison_path = output_dir / "specificity_demographic_comparison.csv"
    comparison.sort_values(
        ["attribute", "change_in_gap_vs_rest", "group"]
    ).to_csv(comparison_path, index=False)
    report = build_comparison_report(
        agreement_joined,
        adjusted_joined,
        comparison,
        low_threshold=args.low_threshold,
        min_group_size=args.min_group_size,
        permutations=args.permutations,
    )
    report_path = output_dir / "specificity_bias_comparison_report.md"
    report_path.write_text(report, encoding="utf-8")

    systematic = comparison[
        comparison["is_numerical_minority"].fillna(False)
        & comparison["systematic_loss_signal_specificity"].fillna(False)
    ]
    descriptive = comparison[
        comparison["is_numerical_minority"].fillna(False)
        & comparison["large_descriptive_loss_specificity"].fillna(False)
    ]
    print(f"Specificity systematic minority signals: {len(systematic)}")
    print(f"Specificity large descriptive minority signals: {len(descriptive)}")
    print(f"Comparison report: {report_path}")
    print(f"Comparison metrics: {comparison_path}")


if __name__ == "__main__":
    main()
