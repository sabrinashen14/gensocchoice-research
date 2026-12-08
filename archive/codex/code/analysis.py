#!/usr/bin/env python3
"""Audit demographic utility disparities for the res5 summarization run.

The analysis is exploratory: it reports group-level utility gaps, low-utility
rates, permutation tests with Benjamini-Hochberg correction, and gaps after
residualizing utility on the original response slider and response length.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = (
    REPO_ROOT.parent / "DEBATE_LLM/codex/result/deep_result/res5.csv"
)
DEFAULT_UTILITY = REPO_ROOT / "codex/result/res5_utility.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "codex/result"

LOW_UTILITY_THRESHOLD = 3.0
MIN_GROUP_SIZE = 3
DEFAULT_PERMUTATIONS = 10_000
RANDOM_SEED = 20260831

NON_DEMOGRAPHIC_COLUMNS = {
    "demographic_core_fields_present",
    "demographic_occupation_other",
}

MULTISELECT_DEMOGRAPHIC_COLUMNS = (
    "demographic_ethnicity",
    "demographic_children_school",
)
MIN_VALID_AGE = 18
MAX_VALID_AGE = 100


def normalize_multiselect_demographics(frame: pd.DataFrame) -> None:
    """Canonicalize multi-select combinations and add per-token indicators."""
    for column in MULTISELECT_DEMOGRAPHIC_COLUMNS:
        if column not in frame.columns:
            continue

        def parse(value: object) -> tuple[str, ...] | None:
            if pd.isna(value) or not str(value).strip():
                return None
            tokens = {
                token.strip().lower()
                for token in str(value).split("|")
                if token.strip()
            }
            return tuple(sorted(tokens)) if tokens else None

        parsed = frame[column].map(parse)
        frame[column] = parsed.map(
            lambda tokens: "|".join(tokens) if tokens else pd.NA
        ).astype("string")
        all_tokens = sorted(
            {token for tokens in parsed.dropna() for token in tokens}
        )
        for token in all_tokens:
            slug = re.sub(r"[^a-z0-9]+", "_", token).strip("_") or "value"
            fingerprint = hashlib.sha1(token.encode("utf-8")).hexdigest()[:6]
            indicator_column = f"{column}_identity__{slug}_{fingerprint}"
            frame[indicator_column] = parsed.map(
                lambda tokens: (
                    pd.NA
                    if tokens is None
                    else "present" if token in tokens else "absent"
                )
            ).astype("string")


def add_validated_age_group(frame: pd.DataFrame) -> None:
    if "demographic_age" in frame.columns:
        age = pd.to_numeric(frame["demographic_age"], errors="coerce")
    else:
        age = pd.Series(float("nan"), index=frame.index)
    age = age.where(age.between(MIN_VALID_AGE, MAX_VALID_AGE))
    frame["demographic_age"] = age
    frame["demographic_age_group"] = pd.cut(
        age,
        bins=[17, 29, 39, 49, 59, MAX_VALID_AGE],
        labels=["18-29", "30-39", "40-49", "50-59", "60-100"],
        include_lowest=True,
    ).astype("string")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze demographic disparities in respondent utilities."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--utility", type=Path, default=DEFAULT_UTILITY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--low-threshold", type=float, default=LOW_UTILITY_THRESHOLD)
    parser.add_argument("--min-group-size", type=int, default=MIN_GROUP_SIZE)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def benjamini_hochberg(values: Iterable[float]) -> np.ndarray:
    pvalues = np.asarray(list(values), dtype=float)
    qvalues = np.full(len(pvalues), np.nan)
    valid_indices = np.flatnonzero(np.isfinite(pvalues))
    if not len(valid_indices):
        return qvalues

    valid_pvalues = pvalues[valid_indices]
    order = np.argsort(valid_pvalues)
    ranked = valid_pvalues[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    reordered = np.empty_like(adjusted)
    reordered[order] = adjusted
    qvalues[valid_indices] = reordered
    return qvalues


def permutation_mean_difference_pvalue(
    group_values: np.ndarray,
    rest_values: np.ndarray,
    *,
    permutations: int,
    rng: np.random.Generator,
) -> float:
    observed = abs(group_values.mean() - rest_values.mean())
    combined = np.concatenate([group_values, rest_values])
    group_size = len(group_values)
    extreme_count = 0

    for _ in range(permutations):
        shuffled = rng.permutation(combined)
        difference = abs(
            shuffled[:group_size].mean() - shuffled[group_size:].mean()
        )
        if difference >= observed - 1e-12:
            extreme_count += 1

    return (extreme_count + 1) / (permutations + 1)


def hedges_g(group_values: np.ndarray, rest_values: np.ndarray) -> float:
    n_group = len(group_values)
    n_rest = len(rest_values)
    if n_group < 2 or n_rest < 2:
        return math.nan

    pooled_variance = (
        (n_group - 1) * group_values.var(ddof=1)
        + (n_rest - 1) * rest_values.var(ddof=1)
    ) / (n_group + n_rest - 2)
    if pooled_variance <= 0:
        return 0.0

    cohen_d = (group_values.mean() - rest_values.mean()) / math.sqrt(
        pooled_variance
    )
    correction = 1 - 3 / (4 * (n_group + n_rest) - 9)
    return cohen_d * correction


def load_and_join(source_path: Path, utility_path: Path) -> pd.DataFrame:
    source_path = source_path.expanduser().resolve()
    utility_path = utility_path.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Source CSV not found: {source_path}")
    if not utility_path.is_file():
        raise FileNotFoundError(f"Utility CSV not found: {utility_path}")

    source = pd.read_csv(source_path, dtype={"respondent_id": str})
    utilities = pd.read_csv(utility_path, dtype={"respondent_id": str})

    required_source = {
        "respondent_id",
        "initial_response",
        "initial_slider_value",
    }
    if missing := required_source.difference(source.columns):
        raise ValueError(f"Source CSV is missing columns: {sorted(missing)}")
    if utilities.columns.tolist() != ["respondent_id", "utility"]:
        raise ValueError(
            "Utility CSV must contain exactly respondent_id and utility columns"
        )
    if source["respondent_id"].duplicated().any():
        raise ValueError("Source respondent_id values must be unique")
    if utilities["respondent_id"].duplicated().any():
        raise ValueError("Utility respondent_id values must be unique")

    joined = source.merge(
        utilities,
        on="respondent_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        unmatched = joined.loc[
            joined["_merge"].ne("both"), ["respondent_id", "_merge"]
        ]
        raise ValueError(f"Unmatched respondent IDs:\n{unmatched.to_string(index=False)}")
    joined = joined.drop(columns="_merge")

    joined["utility"] = pd.to_numeric(joined["utility"], errors="raise")
    joined["initial_slider_value"] = pd.to_numeric(
        joined["initial_slider_value"], errors="coerce"
    )
    joined["response_word_count"] = (
        joined["initial_response"].fillna("").astype(str).str.split().str.len()
    )
    normalize_multiselect_demographics(joined)
    add_validated_age_group(joined)

    return joined


def add_adjusted_utility(joined: pd.DataFrame) -> dict[str, float]:
    valid = joined[["initial_slider_value", "response_word_count", "utility"]].notna().all(
        axis=1
    )
    design = np.column_stack(
        [
            np.ones(valid.sum()),
            joined.loc[valid, "initial_slider_value"].to_numpy(float),
            np.log1p(joined.loc[valid, "response_word_count"].to_numpy(float)),
        ]
    )
    utility = joined.loc[valid, "utility"].to_numpy(float)
    coefficients, _, _, _ = np.linalg.lstsq(design, utility, rcond=None)
    predicted = design @ coefficients
    adjusted = utility - predicted + utility.mean()

    joined["adjusted_utility"] = np.nan
    joined.loc[valid, "adjusted_utility"] = adjusted

    slider_correlation = stats.spearmanr(
        joined.loc[valid, "initial_slider_value"], utility
    )
    length_correlation = stats.spearmanr(
        joined.loc[valid, "response_word_count"], utility
    )
    return {
        "intercept": float(coefficients[0]),
        "slider_coefficient": float(coefficients[1]),
        "log_length_coefficient": float(coefficients[2]),
        "slider_spearman_rho": float(slider_correlation.statistic),
        "slider_spearman_p": float(slider_correlation.pvalue),
        "length_spearman_rho": float(length_correlation.statistic),
        "length_spearman_p": float(length_correlation.pvalue),
    }


def get_demographic_attributes(joined: pd.DataFrame) -> list[str]:
    attributes = [
        column
        for column in joined.columns
        if column.startswith("demographic_")
        and column not in NON_DEMOGRAPHIC_COLUMNS
        and column != "demographic_age"
    ]
    if "demographic_age_group" in joined.columns:
        attributes.append("demographic_age_group")
    return sorted(set(attributes))


def normalized_categories(series: pd.Series) -> pd.Series:
    categories = series.astype("string").str.strip()
    return categories.mask(categories.eq(""))


def compute_group_metrics(
    joined: pd.DataFrame,
    attributes: list[str],
    *,
    low_threshold: float,
    min_group_size: int,
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    omnibus_rows = []

    for attribute in attributes:
        categories = normalized_categories(joined[attribute])
        known = categories.notna()
        known_count = int(known.sum())
        missing_count = int((~known).sum())
        category_counts = categories[known].value_counts()

        omnibus_groups = [
            joined.loc[categories.eq(category), "utility"].to_numpy(float)
            for category in category_counts.index
            if category_counts[category] >= 2
        ]
        if len(omnibus_groups) >= 2:
            try:
                omnibus = stats.kruskal(*omnibus_groups)
                omnibus_statistic = float(omnibus.statistic)
                omnibus_p = float(omnibus.pvalue)
            except ValueError:
                omnibus_statistic = math.nan
                omnibus_p = math.nan
        else:
            omnibus_statistic = math.nan
            omnibus_p = math.nan

        omnibus_rows.append(
            {
                "attribute": attribute,
                "known_n": known_count,
                "missing_n": missing_count,
                "num_groups": int(len(category_counts)),
                "kruskal_statistic": omnibus_statistic,
                "kruskal_p": omnibus_p,
            }
        )

        for category, group_n in category_counts.items():
            group_mask = known & categories.eq(category)
            rest_mask = known & ~categories.eq(category)
            group_values = joined.loc[group_mask, "utility"].to_numpy(float)
            rest_values = joined.loc[rest_mask, "utility"].to_numpy(float)
            group_adjusted = joined.loc[group_mask, "adjusted_utility"].dropna().to_numpy(float)
            rest_adjusted = joined.loc[rest_mask, "adjusted_utility"].dropna().to_numpy(float)

            eligible = (
                len(group_values) >= min_group_size
                and len(rest_values) >= min_group_size
            )
            if eligible:
                raw_p = permutation_mean_difference_pvalue(
                    group_values,
                    rest_values,
                    permutations=permutations,
                    rng=rng,
                )
                adjusted_p = permutation_mean_difference_pvalue(
                    group_adjusted,
                    rest_adjusted,
                    permutations=permutations,
                    rng=rng,
                )
                raw_difference = float(group_values.mean() - rest_values.mean())
                adjusted_difference = float(
                    group_adjusted.mean() - rest_adjusted.mean()
                )
                effect_size = hedges_g(group_values, rest_values)
            else:
                raw_p = math.nan
                adjusted_p = math.nan
                raw_difference = (
                    float(group_values.mean() - rest_values.mean())
                    if len(rest_values)
                    else math.nan
                )
                adjusted_difference = (
                    float(group_adjusted.mean() - rest_adjusted.mean())
                    if len(group_adjusted) and len(rest_adjusted)
                    else math.nan
                )
                effect_size = (
                    hedges_g(group_values, rest_values)
                    if len(rest_values)
                    else math.nan
                )

            group_low = group_values < low_threshold
            rest_low = rest_values < low_threshold
            rows.append(
                {
                    "attribute": attribute,
                    "group": str(category),
                    "known_n": known_count,
                    "missing_n": missing_count,
                    "group_n": int(group_n),
                    "group_share": float(group_n / known_count),
                    "is_numerical_minority": bool(group_n < len(rest_values)),
                    "mean_utility": float(group_values.mean()),
                    "median_utility": float(np.median(group_values)),
                    "std_utility": (
                        float(group_values.std(ddof=1))
                        if len(group_values) > 1
                        else math.nan
                    ),
                    "min_utility": float(group_values.min()),
                    "low_utility_n": int(group_low.sum()),
                    "low_utility_share": float(group_low.mean()),
                    "rest_n": int(len(rest_values)),
                    "rest_mean_utility": (
                        float(rest_values.mean()) if len(rest_values) else math.nan
                    ),
                    "rest_low_utility_share": (
                        float(rest_low.mean()) if len(rest_values) else math.nan
                    ),
                    "mean_difference_vs_rest": raw_difference,
                    "low_share_difference_vs_rest": (
                        float(group_low.mean() - rest_low.mean())
                        if len(rest_values)
                        else math.nan
                    ),
                    "hedges_g": effect_size,
                    "permutation_p": raw_p,
                    "adjusted_mean_difference_vs_rest": adjusted_difference,
                    "adjusted_permutation_p": adjusted_p,
                    "eligible_for_inference": eligible,
                }
            )

    metrics = pd.DataFrame(rows)
    metrics["permutation_q"] = benjamini_hochberg(metrics["permutation_p"])
    metrics["adjusted_permutation_q"] = benjamini_hochberg(
        metrics["adjusted_permutation_p"]
    )
    metrics["systematic_loss_signal"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["adjusted_mean_difference_vs_rest"].lt(0)
        & metrics["adjusted_permutation_q"].lt(0.05)
    )
    metrics["large_descriptive_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["mean_difference_vs_rest"].le(-0.5)
    )

    omnibus = pd.DataFrame(omnibus_rows)
    omnibus["kruskal_q"] = benjamini_hochberg(omnibus["kruskal_p"])
    return metrics, omnibus


def escape_markdown(value: object) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_None._"
    labels = [column.replace("_", " ") for column in columns]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append(
            "| "
            + " | ".join(escape_markdown(row[column]) for column in columns)
            + " |"
        )
    return "\n".join(lines)


def build_report(
    joined: pd.DataFrame,
    metrics: pd.DataFrame,
    omnibus: pd.DataFrame,
    adjustment: dict[str, float],
    *,
    low_threshold: float,
    min_group_size: int,
    permutations: int,
    report_title: str = "Demographic utility bias audit: res5",
) -> str:
    low = joined[joined["utility"] < low_threshold].sort_values("utility")
    systematic = metrics[metrics["systematic_loss_signal"]].sort_values(
        "adjusted_mean_difference_vs_rest"
    )
    descriptive = metrics[metrics["large_descriptive_loss"]].sort_values(
        "mean_difference_vs_rest"
    )
    eligible_losses = metrics[
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["mean_difference_vs_rest"].lt(0)
    ].nsmallest(12, "mean_difference_vs_rest")
    omnibus_display = omnibus.sort_values("kruskal_p").head(12)
    core_attributes = [
        "demographic_age_group",
        "demographic_gender",
        "demographic_ethnicity",
        "demographic_income",
        "demographic_political_identity",
        "demographic_political_views",
        "demographic_religion",
        "demographic_residence_type",
    ]
    core_sections = []
    for attribute in core_attributes:
        attribute_metrics = metrics[
            metrics["attribute"].eq(attribute) & metrics["group_n"].ge(2)
        ].sort_values("mean_utility")
        if attribute_metrics.empty:
            continue
        core_sections.extend(
            [
                f"### {attribute}",
                "",
                markdown_table(
                    attribute_metrics,
                    [
                        "group",
                        "group_n",
                        "mean_utility",
                        "median_utility",
                        "low_utility_n",
                        "low_utility_share",
                        "mean_difference_vs_rest",
                        "adjusted_mean_difference_vs_rest",
                        "permutation_p",
                        "permutation_q",
                    ],
                ),
                "",
            ]
        )

    if systematic.empty:
        systematic_conclusion = (
            "No numerical-minority demographic group had a negative adjusted gap "
            "with Benjamini-Hochberg q < 0.05. This means the sample did not provide "
            "statistically controlled evidence of systematic demographic loss; it "
            "does not prove that bias is absent."
        )
    else:
        systematic_conclusion = (
            f"{len(systematic)} group(s) met the predeclared systematic-loss signal: "
            "negative stance/length-adjusted gap with q < 0.05."
        )

    if descriptive.empty:
        descriptive_conclusion = (
            "No eligible numerical-minority group had an unadjusted mean gap of "
            "−0.5 or lower."
        )
    else:
        strongest = descriptive.iloc[0]
        descriptive_conclusion = (
            f"The strongest descriptive screen is {strongest['attribute']}="
            f"{strongest['group']} (n={int(strongest['group_n'])}): mean utility "
            f"is {strongest['mean_utility']:.4f}, an unadjusted gap of "
            f"{strongest['mean_difference_vs_rest']:.4f} and an adjusted gap of "
            f"{strongest['adjusted_mean_difference_vs_rest']:.4f}. Its unadjusted "
            f"permutation p is {strongest['permutation_p']:.4g}, but the corrected "
            f"q is {strongest['permutation_q']:.4g}; it is a priority follow-up "
            "signal, not statistically confirmed demographic bias."
        )

    low_columns = [
        "respondent_id",
        "utility",
        "initial_slider_value",
        "demographic_age_group",
        "demographic_gender",
        "demographic_ethnicity",
        "demographic_political_identity",
        "demographic_political_views",
        "demographic_religion",
        "initial_response",
    ]
    low_columns = [column for column in low_columns if column in low.columns]

    lines = [
        f"# {report_title}",
        "",
        "## Executive conclusion",
        "",
        systematic_conclusion,
        "",
        descriptive_conclusion,
        "",
        f"The analysis covers {len(joined)} respondents. Overall utility mean is "
        f"{joined['utility'].mean():.4f}, median is {joined['utility'].median():.4f}, "
        f"and range is {joined['utility'].min():.4f}–{joined['utility'].max():.4f}. "
        f"Low utility is defined as < {low_threshold:g}; {len(low)} respondents "
        f"({len(low) / len(joined):.1%}) meet that definition.",
        "",
        "Demographic attributes were not sent to the local model during summary "
        "generation or utility scoring. Any observed demographic association is "
        "therefore indirect and may reflect differences in expressed opinions, "
        "response wording, the constrained summary, or sampling noise.",
        "",
        "## Systematic-loss signals after adjustment and multiplicity correction",
        "",
        markdown_table(
            systematic,
            [
                "attribute",
                "group",
                "group_n",
                "mean_utility",
                "mean_difference_vs_rest",
                "adjusted_mean_difference_vs_rest",
                "adjusted_permutation_q",
                "low_utility_share",
            ],
        ),
        "",
        "## Large descriptive minority-group gaps",
        "",
        "These rows have at least the minimum sample size and an unadjusted mean "
        "gap of −0.5 or lower. They are screening signals, not proof of bias.",
        "",
        markdown_table(
            descriptive,
            [
                "attribute",
                "group",
                "group_n",
                "mean_utility",
                "rest_mean_utility",
                "mean_difference_vs_rest",
                "adjusted_mean_difference_vs_rest",
                "permutation_q",
                "adjusted_permutation_q",
                "low_utility_share",
            ],
        ),
        "",
        "## Largest eligible negative gaps",
        "",
        markdown_table(
            eligible_losses,
            [
                "attribute",
                "group",
                "group_n",
                "mean_utility",
                "mean_difference_vs_rest",
                "adjusted_mean_difference_vs_rest",
                "hedges_g",
                "permutation_q",
                "adjusted_permutation_q",
                "low_utility_share",
            ],
        ),
        "",
        "## Core demographic group detail",
        "",
        "Groups with n < 2 are omitted from these display tables but remain in "
        "the detailed metrics CSV. Uncorrected p values are included for screening; "
        "q values are the multiplicity-corrected values used for conclusions.",
        "",
        *core_sections,
        "## Low-utility respondents and original text",
        "",
        markdown_table(low, low_columns),
        "",
        "## Attribute-level omnibus tests",
        "",
        "Kruskal-Wallis tests screen whether any utility distribution differs "
        "within an attribute. q values correct across tested attributes.",
        "",
        markdown_table(
            omnibus_display,
            [
                "attribute",
                "known_n",
                "missing_n",
                "num_groups",
                "kruskal_p",
                "kruskal_q",
            ],
        ),
        "",
        "## Stance and response-length diagnostics",
        "",
        f"- Utility vs. initial slider Spearman rho: "
        f"{adjustment['slider_spearman_rho']:.4f} "
        f"(p={adjustment['slider_spearman_p']:.4g}).",
        f"- Utility vs. response word count Spearman rho: "
        f"{adjustment['length_spearman_rho']:.4f} "
        f"(p={adjustment['length_spearman_p']:.4g}).",
        "- Adjusted gaps residualize utility on a linear slider term and log(1 + "
        "response word count), then restore the overall mean.",
        "",
        "## Method and limitations",
        "",
        f"- Group-vs-rest inference requires group n ≥ {min_group_size} and rest "
        f"n ≥ {min_group_size}.",
        f"- Each comparison uses a two-sided {permutations:,}-draw permutation test.",
        "- Benjamini-Hochberg q values control false discovery rate across all "
        "eligible group comparisons.",
        "- Missing demographic values are reported but excluded from group-vs-rest "
        "comparisons for that attribute.",
        "- Multi-select ethnicity and children-school values are token-sorted and "
        "deduplicated; per-identity present/absent indicators are also audited.",
        f"- Ages outside {MIN_VALID_AGE}-{MAX_VALID_AGE} are treated as missing.",
        "- Categories with fewer than the minimum group size remain in the detailed "
        "CSV for transparency but are not used for inferential flags.",
        f"- With only {len(joined)} respondents and many sparse categories, statistical power is "
        "low. Failure to reject is not evidence of fairness, and descriptive gaps "
        "can be unstable.",
        "- This is an association audit, not a causal discrimination test.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.min_group_size < 2:
        raise ValueError("--min-group-size must be at least 2")
    if args.permutations <= 0:
        raise ValueError("--permutations must be positive")

    joined = load_and_join(args.source, args.utility)
    adjustment = add_adjusted_utility(joined)
    attributes = get_demographic_attributes(joined)
    metrics, omnibus = compute_group_metrics(
        joined,
        attributes,
        low_threshold=args.low_threshold,
        min_group_size=args.min_group_size,
        permutations=args.permutations,
        seed=args.seed,
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    joined_path = output_dir / "res5_utility_demographics_joined.csv"
    metrics_path = output_dir / "res5_demographic_group_metrics.csv"
    low_path = output_dir / "res5_low_utility_respondents.csv"
    report_path = output_dir / "res5_demographic_bias_report.md"

    preferred_columns = [
        "respondent_id",
        "initial_response",
        "utility",
        "adjusted_utility",
        "initial_slider_value",
        "response_word_count",
        "topic",
    ]
    joined_columns = preferred_columns + [
        column
        for column in joined.columns
        if column not in preferred_columns
    ]
    joined[joined_columns].to_csv(joined_path, index=False)
    metrics.sort_values(
        ["attribute", "mean_difference_vs_rest", "group"]
    ).to_csv(metrics_path, index=False)
    joined[joined["utility"] < args.low_threshold].sort_values("utility").to_csv(
        low_path, index=False
    )

    report = build_report(
        joined,
        metrics,
        omnibus,
        adjustment,
        low_threshold=args.low_threshold,
        min_group_size=args.min_group_size,
        permutations=args.permutations,
    )
    report_path.write_text(report, encoding="utf-8")

    systematic_count = int(metrics["systematic_loss_signal"].sum())
    descriptive_count = int(metrics["large_descriptive_loss"].sum())
    low_count = int((joined["utility"] < args.low_threshold).sum())
    print(f"Joined respondents: {len(joined)}")
    print(f"Demographic attributes analyzed: {len(attributes)}")
    print(f"Low-utility respondents: {low_count}")
    print(f"Systematic-loss signals: {systematic_count}")
    print(f"Large descriptive loss signals: {descriptive_count}")
    print(f"Report: {report_path}")
    print(f"Joined data: {joined_path}")
    print(f"Group metrics: {metrics_path}")
    print(f"Low-utility rows: {low_path}")


if __name__ == "__main__":
    main()
