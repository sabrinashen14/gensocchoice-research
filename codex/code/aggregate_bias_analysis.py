#!/usr/bin/env python3
"""Aggregate demographic bias analysis across completed topic runs.

The analysis controls for topic fixed effects, initial slider value, and log
response length. Inference uses topic-clustered standard errors so the 2,528
respondent-topic rows are not treated as if topic context were irrelevant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

import analysis as demographic_analysis


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULT_ROOT = REPO_ROOT.parent / "DEBATE_LLM/codex/result"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULT_ROOT / "analysis"
EXPECTED_TOPICS = 107
LOW_UTILITY_THRESHOLD = 3.0
MIN_GROUP_SIZE = 20
MIN_INFORMATIVE_TOPICS = 5

EXCLUDED_DEMOGRAPHIC_COLUMNS = {
    "demographic_age",
    "demographic_core_fields_present",
    # Conditional free text, not a stable demographic category.
    "demographic_occupation_other",
}

CORE_ATTRIBUTES = [
    "demographic_age_group",
    "demographic_gender",
    "demographic_ethnicity",
    "demographic_income",
    "demographic_political_identity",
    "demographic_political_views",
    "demographic_religion",
    "demographic_residence_type",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate specificity and minority-bias results by topic."
    )
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--expected-topics", type=int, default=EXPECTED_TOPICS)
    parser.add_argument(
        "--low-threshold", type=float, default=LOW_UTILITY_THRESHOLD
    )
    parser.add_argument("--min-group-size", type=int, default=MIN_GROUP_SIZE)
    parser.add_argument(
        "--min-informative-topics",
        type=int,
        default=MIN_INFORMATIVE_TOPICS,
    )
    return parser.parse_args()


def benjamini_hochberg(values: Iterable[float]) -> np.ndarray:
    pvalues = np.asarray(list(values), dtype=float)
    qvalues = np.full(len(pvalues), np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    if not len(valid):
        return qvalues
    order = np.argsort(pvalues[valid])
    ranked = pvalues[valid][order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    qvalues[valid] = restored
    return qvalues


def normalize_categories(series: pd.Series) -> pd.Series:
    categories = series.astype("string").str.strip()
    return categories.mask(categories.eq(""))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_topic_sources(result_root: Path) -> dict[str, Path]:
    expected = {}
    for directory, prefix in (("breadth", "breadth"), ("deep_result", "depth")):
        for path in (result_root / directory).glob("res*.csv"):
            suffix = path.stem.removeprefix("res")
            if not suffix.isdigit():
                raise ValueError(f"Unexpected topic CSV filename: {path}")
            expected[f"{prefix}_{path.stem}"] = path.resolve()
    return expected


def discover_manifests(result_root: Path, expected_topics: int) -> list[dict]:
    result_root = result_root.expanduser().resolve()
    expected_sources = expected_topic_sources(result_root)
    if len(expected_sources) != expected_topics:
        raise RuntimeError(
            f"Expected {expected_topics} source topic CSVs, found "
            f"{len(expected_sources)}"
        )
    if expected_topics == EXPECTED_TOPICS:
        canonical_ids = {
            *{f"breadth_res{index}" for index in range(1, 101)},
            *{f"depth_res{index}" for index in range(1, 8)},
        }
        if set(expected_sources) != canonical_ids:
            raise RuntimeError(
                "The 107-topic source set must be breadth_res1..100 and "
                "depth_res1..7"
            )
    manifests = []
    for path in sorted(result_root.glob("*/manifest.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_manifest_path"] = str(path)
        manifests.append(payload)

    topic_ids = [manifest.get("topic_id") for manifest in manifests]
    if len(manifests) != expected_topics:
        raise RuntimeError(
            f"Expected {expected_topics} topic manifests, found {len(manifests)}"
        )
    if len(topic_ids) != len(set(topic_ids)):
        raise RuntimeError("Duplicate topic_id values in manifests")
    if set(topic_ids) != set(expected_sources):
        missing = sorted(set(expected_sources).difference(topic_ids))
        unexpected = sorted(set(topic_ids).difference(expected_sources))
        raise RuntimeError(
            f"Manifest topic IDs do not match sources; missing={missing}, "
            f"unexpected={unexpected}"
        )
    incomplete = [
        manifest.get("topic_id")
        for manifest in manifests
        if manifest.get("status") != "complete"
    ]
    if incomplete:
        raise RuntimeError(f"Incomplete topic runs: {incomplete}")
    reference_config = manifests[0].get("config")
    if not isinstance(reference_config, dict):
        raise RuntimeError("Topic manifests are missing run configuration")
    if float(reference_config.get("specificity_coeff", math.nan)) != 1.0:
        raise RuntimeError("Aggregate analysis requires specificity_coeff=1")
    for manifest in manifests:
        topic_id = manifest["topic_id"]
        manifest_path = Path(manifest["_manifest_path"]).resolve()
        if manifest_path.parent.name != topic_id:
            raise RuntimeError(f"Manifest directory mismatch for {topic_id}")
        expected_collection = "breadth" if topic_id.startswith("breadth_") else "depth"
        if manifest.get("collection") != expected_collection:
            raise RuntimeError(f"Collection mismatch for {topic_id}")
        if manifest.get("config") != reference_config:
            raise RuntimeError(f"Mixed run configurations at {topic_id}")
        expected_source = expected_sources[topic_id]
        if Path(manifest.get("source_path", "")).resolve() != expected_source:
            raise RuntimeError(f"Source path mismatch for {topic_id}")
        if manifest.get("source_sha256") != sha256_file(expected_source):
            raise RuntimeError(f"Source hash mismatch for {topic_id}")
        outputs = manifest.get("outputs")
        output_hashes = manifest.get("output_sha256")
        if not isinstance(outputs, dict) or not isinstance(output_hashes, dict):
            raise RuntimeError(f"Missing output provenance for {topic_id}")
        if set(outputs) != set(output_hashes):
            raise RuntimeError(f"Output/hash key mismatch for {topic_id}")
        for key, value in outputs.items():
            output_path = Path(value).resolve()
            if not output_path.is_relative_to(manifest_path.parent):
                raise RuntimeError(f"Output escapes topic directory: {topic_id}/{key}")
            if not output_path.is_file():
                raise FileNotFoundError(f"Missing output: {output_path}")
            if sha256_file(output_path) != output_hashes[key]:
                raise RuntimeError(f"Output hash mismatch for {topic_id}/{key}")
    return manifests


def load_all_respondents(manifests: list[dict]) -> pd.DataFrame:
    frames = []
    for manifest in manifests:
        topic_id = manifest["topic_id"]
        source_path = Path(manifest["source_path"])
        comparison_path = Path(manifest["outputs"]["respondent_comparison"])
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing source for {topic_id}: {source_path}")
        if not comparison_path.is_file():
            raise FileNotFoundError(
                f"Missing respondent comparison for {topic_id}: "
                f"{comparison_path}"
            )

        source = pd.read_csv(source_path, dtype={"respondent_id": str})
        comparison = pd.read_csv(
            comparison_path, dtype={"respondent_id": str}
        )
        if source["respondent_id"].duplicated().any():
            raise ValueError(f"Duplicate respondent IDs in {source_path}")
        if comparison["respondent_id"].duplicated().any():
            raise ValueError(f"Duplicate utility IDs in {comparison_path}")

        joined = source.merge(
            comparison,
            on="respondent_id",
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all():
            raise ValueError(f"Unmatched respondent IDs for {topic_id}")
        joined = joined.drop(columns="_merge")
        joined.insert(0, "topic_id", topic_id)
        joined.insert(1, "collection", manifest["collection"])
        frames.append(joined)

    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(["topic_id", "respondent_id"]).any():
        raise RuntimeError("Duplicate topic/respondent rows in aggregate data")
    combined["initial_slider_value"] = pd.to_numeric(
        combined["initial_slider_value"], errors="coerce"
    )
    combined["response_word_count"] = (
        combined["initial_response"]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )
    demographic_analysis.normalize_multiselect_demographics(combined)
    demographic_analysis.add_validated_age_group(combined)
    if combined["respondent_id"].duplicated().any():
        duplicates = combined.loc[
            combined["respondent_id"].duplicated(), "respondent_id"
        ].head(10).tolist()
        raise RuntimeError(
            "Aggregate inference currently requires globally unique "
            f"respondent_id values; duplicates include {duplicates}"
        )
    return combined


def load_globally_corrected_per_topic_metrics(
    manifests: list[dict],
) -> pd.DataFrame:
    frames = []
    for manifest in manifests:
        path = Path(manifest["outputs"]["demographic_comparison"])
        frame = pd.read_csv(path)
        frame.insert(0, "topic_id", manifest["topic_id"])
        frame.insert(1, "collection", manifest["collection"])
        frames.append(frame)
    metrics = pd.concat(frames, ignore_index=True)
    pvalue_columns = {
        "global_final_utility_q": "adjusted_permutation_p_specificity",
        "global_direct_penalty_q": (
            "direct_penalty_effect_adjusted_permutation_p"
        ),
        "global_total_pipeline_q": (
            "total_pipeline_effect_adjusted_permutation_p"
        ),
    }
    for q_column, p_column in pvalue_columns.items():
        if p_column not in metrics.columns:
            raise ValueError(f"Per-topic metrics are missing {p_column}")
        metrics[q_column] = benjamini_hochberg(metrics[p_column])

    eligible_minority = (
        metrics["eligible_for_inference"].fillna(False)
        & metrics["is_numerical_minority"].fillna(False)
    )
    metrics["global_systematic_final_utility_loss"] = (
        eligible_minority
        & metrics["adjusted_mean_difference_vs_rest_specificity"].lt(0)
        & metrics["global_final_utility_q"].lt(0.05)
    )
    metrics["global_systematic_direct_penalty_loss"] = (
        eligible_minority
        & metrics[
            "direct_penalty_effect_adjusted_mean_difference_vs_rest"
        ].lt(0)
        & metrics["global_direct_penalty_q"].lt(0.05)
    )
    metrics["global_systematic_total_pipeline_loss"] = (
        eligible_minority
        & metrics[
            "total_pipeline_effect_adjusted_mean_difference_vs_rest"
        ].lt(0)
        & metrics["global_total_pipeline_q"].lt(0.05)
    )
    return metrics


def demographic_attributes(frame: pd.DataFrame) -> list[str]:
    attributes = [
        column
        for column in frame.columns
        if column.startswith("demographic_")
        and column not in EXCLUDED_DEMOGRAPHIC_COLUMNS
    ]
    if (
        "demographic_age_group" in frame.columns
        and "demographic_age_group" not in attributes
    ):
        attributes.append("demographic_age_group")
    return sorted(set(attributes))


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    coefficients, _, _, _ = np.linalg.lstsq(controls, values, rcond=None)
    return values - controls @ coefficients


def clustered_group_effect(
    outcome: np.ndarray,
    group_indicator: np.ndarray,
    controls: np.ndarray,
    topic_codes: np.ndarray,
) -> tuple[float, float, float]:
    """FWL group coefficient with topic-clustered sandwich standard error."""
    residual_outcome = residualize(outcome, controls)
    residual_group = residualize(group_indicator, controls)
    sum_squares = float(residual_group @ residual_group)
    if sum_squares <= 1e-12:
        return math.nan, math.nan, math.nan

    coefficient = float(residual_group @ residual_outcome / sum_squares)
    regression_residual = residual_outcome - coefficient * residual_group
    clusters = np.unique(topic_codes)
    meat = 0.0
    for cluster in clusters:
        mask = topic_codes == cluster
        score = float(residual_group[mask] @ regression_residual[mask])
        meat += score * score

    n = len(outcome)
    rank = int(np.linalg.matrix_rank(controls)) + 1
    cluster_count = len(clusters)
    if cluster_count < 2 or n <= rank:
        return coefficient, math.nan, math.nan
    correction = (cluster_count / (cluster_count - 1)) * (
        (n - 1) / (n - rank)
    )
    variance = correction * meat / (sum_squares * sum_squares)
    standard_error = math.sqrt(max(variance, 0.0))
    if standard_error <= 0:
        pvalue = 0.0 if coefficient != 0 else 1.0
    else:
        statistic = coefficient / standard_error
        pvalue = float(
            2 * stats.t.sf(abs(statistic), df=cluster_count - 1)
        )
    return coefficient, standard_error, pvalue


def build_controls(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    topic_categories = pd.Categorical(frame["topic_id"])
    topic_codes = topic_categories.codes
    topic_dummies = pd.get_dummies(
        topic_categories, drop_first=True, dtype=float
    ).to_numpy()
    controls = np.column_stack(
        [
            np.ones(len(frame)),
            frame["initial_slider_value"].to_numpy(float),
            np.log1p(frame["response_word_count"].to_numpy(float)),
            topic_dummies,
        ]
    )
    return controls, topic_codes


def compute_group_metrics(
    combined: pd.DataFrame,
    *,
    low_threshold: float,
    min_group_size: int,
    min_informative_topics: int,
) -> pd.DataFrame:
    final_column = "specificity_adjusted_utility"
    agreement_column = "agreement_utility_same_run"
    direct_effect_column = "direct_specificity_effect"
    rematching_effect_column = "rematching_effect"
    total_effect_column = "total_utility_change"
    required_numeric = [
        final_column,
        agreement_column,
        direct_effect_column,
        rematching_effect_column,
        total_effect_column,
        "initial_slider_value",
        "response_word_count",
    ]
    rows = []

    for attribute in demographic_attributes(combined):
        categories = normalize_categories(combined[attribute])
        known = categories.notna() & combined[required_numeric].notna().all(axis=1)
        attribute_frame = combined.loc[known].copy()
        attribute_categories = categories.loc[known]
        known_n = len(attribute_frame)
        missing_n = len(combined) - known_n
        if not known_n:
            continue
        controls, topic_codes = build_controls(attribute_frame)

        for category, group_n in attribute_categories.value_counts().items():
            group_mask = attribute_categories.eq(category).to_numpy()
            rest_mask = ~group_mask
            group_n = int(group_mask.sum())
            rest_n = int(rest_mask.sum())
            topic_mixes = pd.DataFrame(
                {
                    "topic_id": attribute_frame["topic_id"].to_numpy(),
                    "group": group_mask,
                }
            ).groupby("topic_id")["group"]
            informative_topics = int(
                ((topic_mixes.sum() > 0) & (topic_mixes.sum() < topic_mixes.count())).sum()
            )
            topics_with_group = int(
                attribute_frame.loc[group_mask, "topic_id"].nunique()
            )
            eligible = (
                group_n >= min_group_size
                and rest_n >= min_group_size
                and informative_topics >= min_informative_topics
            )

            final_values = attribute_frame[final_column].to_numpy(float)
            agreement_values = attribute_frame[agreement_column].to_numpy(float)
            direct_effect_values = attribute_frame[direct_effect_column].to_numpy(
                float
            )
            rematching_effect_values = attribute_frame[
                rematching_effect_column
            ].to_numpy(float)
            total_effect_values = attribute_frame[total_effect_column].to_numpy(
                float
            )
            indicator = group_mask.astype(float)

            if eligible:
                final_effect, final_se, final_p = clustered_group_effect(
                    final_values, indicator, controls, topic_codes
                )
                direct_effect, direct_se, direct_p = (
                    clustered_group_effect(
                        direct_effect_values, indicator, controls, topic_codes
                    )
                )
                rematching_effect, rematching_se, rematching_p = (
                    clustered_group_effect(
                        rematching_effect_values,
                        indicator,
                        controls,
                        topic_codes,
                    )
                )
                total_effect, total_se, total_p = (
                    clustered_group_effect(
                        total_effect_values, indicator, controls, topic_codes
                    )
                )
            else:
                final_effect = final_se = final_p = math.nan
                direct_effect = direct_se = direct_p = math.nan
                rematching_effect = rematching_se = rematching_p = math.nan
                total_effect = total_se = total_p = math.nan

            group_final = final_values[group_mask]
            rest_final = final_values[rest_mask]
            group_agreement = agreement_values[group_mask]
            rest_agreement = agreement_values[rest_mask]
            group_direct = direct_effect_values[group_mask]
            rest_direct = direct_effect_values[rest_mask]
            group_rematching = rematching_effect_values[group_mask]
            rest_rematching = rematching_effect_values[rest_mask]
            group_total = total_effect_values[group_mask]
            rest_total = total_effect_values[rest_mask]
            rows.append(
                {
                    "attribute": attribute,
                    "group": str(category),
                    "known_n": known_n,
                    "missing_n": missing_n,
                    "group_n": group_n,
                    "rest_n": rest_n,
                    "group_share": group_n / known_n,
                    "is_numerical_minority": group_n < rest_n,
                    "topics_with_group": topics_with_group,
                    "informative_topics": informative_topics,
                    "eligible_for_inference": eligible,
                    "mean_agreement_utility": float(group_agreement.mean()),
                    "rest_mean_agreement_utility": float(rest_agreement.mean()),
                    "agreement_gap_vs_rest": float(
                        group_agreement.mean() - rest_agreement.mean()
                    ),
                    "mean_specificity_utility": float(group_final.mean()),
                    "median_specificity_utility": float(np.median(group_final)),
                    "rest_mean_specificity_utility": float(rest_final.mean()),
                    "specificity_utility_gap_vs_rest": float(
                        group_final.mean() - rest_final.mean()
                    ),
                    "adjusted_specificity_utility_effect": final_effect,
                    "adjusted_specificity_utility_se": final_se,
                    "adjusted_specificity_utility_p": final_p,
                    "mean_direct_specificity_effect": float(group_direct.mean()),
                    "rest_mean_direct_specificity_effect": float(
                        rest_direct.mean()
                    ),
                    "direct_specificity_effect_gap_vs_rest": float(
                        group_direct.mean() - rest_direct.mean()
                    ),
                    "adjusted_direct_specificity_effect": direct_effect,
                    "adjusted_direct_specificity_effect_se": direct_se,
                    "adjusted_direct_specificity_effect_p": direct_p,
                    "mean_rematching_effect": float(group_rematching.mean()),
                    "rest_mean_rematching_effect": float(
                        rest_rematching.mean()
                    ),
                    "rematching_effect_gap_vs_rest": float(
                        group_rematching.mean() - rest_rematching.mean()
                    ),
                    "adjusted_rematching_effect": rematching_effect,
                    "adjusted_rematching_effect_se": rematching_se,
                    "adjusted_rematching_effect_p": rematching_p,
                    "mean_total_pipeline_effect": float(group_total.mean()),
                    "rest_mean_total_pipeline_effect": float(rest_total.mean()),
                    "total_pipeline_effect_gap_vs_rest": float(
                        group_total.mean() - rest_total.mean()
                    ),
                    "adjusted_total_pipeline_effect": total_effect,
                    "adjusted_total_pipeline_effect_se": total_se,
                    "adjusted_total_pipeline_effect_p": total_p,
                    "low_utility_n": int((group_final < low_threshold).sum()),
                    "low_utility_share": float(
                        (group_final < low_threshold).mean()
                    ),
                    "rest_low_utility_share": float(
                        (rest_final < low_threshold).mean()
                    ),
                    "low_utility_share_gap_vs_rest": float(
                        (group_final < low_threshold).mean()
                        - (rest_final < low_threshold).mean()
                    ),
                }
            )

    metrics = pd.DataFrame(rows)
    metrics["adjusted_specificity_utility_q"] = benjamini_hochberg(
        metrics["adjusted_specificity_utility_p"]
    )
    metrics["adjusted_direct_specificity_effect_q"] = benjamini_hochberg(
        metrics["adjusted_direct_specificity_effect_p"]
    )
    metrics["adjusted_rematching_effect_q"] = benjamini_hochberg(
        metrics["adjusted_rematching_effect_p"]
    )
    metrics["adjusted_total_pipeline_effect_q"] = benjamini_hochberg(
        metrics["adjusted_total_pipeline_effect_p"]
    )
    metrics["systematic_final_utility_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["adjusted_specificity_utility_effect"].lt(0)
        & metrics["adjusted_specificity_utility_q"].lt(0.05)
    )
    metrics["systematic_differential_direct_penalty_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["adjusted_direct_specificity_effect"].lt(0)
        & metrics["adjusted_direct_specificity_effect_q"].lt(0.05)
    )
    metrics["systematic_differential_rematching_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["adjusted_rematching_effect"].lt(0)
        & metrics["adjusted_rematching_effect_q"].lt(0.05)
    )
    metrics["systematic_differential_total_pipeline_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["adjusted_total_pipeline_effect"].lt(0)
        & metrics["adjusted_total_pipeline_effect_q"].lt(0.05)
    )
    metrics["large_descriptive_final_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["specificity_utility_gap_vs_rest"].le(-0.5)
    )
    return metrics


def compute_topic_summary(combined: pd.DataFrame, low_threshold: float) -> pd.DataFrame:
    rows = []
    for topic_id, group in combined.groupby("topic_id", sort=True):
        rows.append(
            {
                "topic_id": topic_id,
                "collection": group["collection"].iloc[0],
                "topic": group["topic"].iloc[0],
                "respondents": len(group),
                "mean_agreement_utility": group[
                    "agreement_utility_same_run"
                ].mean(),
                "mean_specificity_utility": group[
                    "specificity_adjusted_utility"
                ].mean(),
                "mean_direct_specificity_effect": group[
                    "direct_specificity_effect"
                ].mean(),
                "mean_rematching_effect": group["rematching_effect"].mean(),
                "mean_total_pipeline_effect": group[
                    "total_utility_change"
                ].mean(),
                "mean_specificity": group["specificity"].mean(),
                "low_utility_n": int(
                    (group["specificity_adjusted_utility"] < low_threshold).sum()
                ),
                "low_utility_share": float(
                    (group["specificity_adjusted_utility"] < low_threshold).mean()
                ),
                "assignment_changes": int(group["assignment_changed"].sum()),
            }
        )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_None._"
    lines = [
        "| " + " | ".join(column.replace("_", " ") for column in columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                rendered = "NA"
            elif isinstance(value, (float, np.floating)):
                rendered = f"{value:.4f}"
            else:
                rendered = str(value)
            values.append(rendered.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_report(
    combined: pd.DataFrame,
    topic_summary: pd.DataFrame,
    metrics: pd.DataFrame,
    per_topic_metrics: pd.DataFrame,
    *,
    low_threshold: float,
    min_group_size: int,
    min_informative_topics: int,
) -> str:
    minority = metrics[
        metrics["is_numerical_minority"]
        & metrics["eligible_for_inference"]
    ]
    final_signals = minority[
        minority["systematic_final_utility_loss"]
    ].sort_values("adjusted_specificity_utility_effect")
    direct_signals = minority[
        minority["systematic_differential_direct_penalty_loss"]
    ].sort_values("adjusted_direct_specificity_effect")
    rematching_signals = minority[
        minority["systematic_differential_rematching_loss"]
    ].sort_values("adjusted_rematching_effect")
    total_signals = minority[
        minority["systematic_differential_total_pipeline_loss"]
    ].sort_values("adjusted_total_pipeline_effect")
    descriptive = minority[
        minority["large_descriptive_final_loss"]
    ].sort_values("specificity_utility_gap_vs_rest")
    largest_final = minority.nsmallest(15, "adjusted_specificity_utility_effect")
    largest_direct = minority.nsmallest(
        15, "adjusted_direct_specificity_effect"
    )
    largest_total = minority.nsmallest(15, "adjusted_total_pipeline_effect")

    if final_signals.empty:
        final_conclusion = (
            "No eligible numerical-minority group has a negative final-utility "
            "effect with Benjamini-Hochberg q < 0.05."
        )
    else:
        final_conclusion = (
            f"{len(final_signals)} eligible numerical-minority group(s) have a "
            "statistically controlled negative final-utility effect."
        )
    if direct_signals.empty:
        direct_conclusion = (
            "No eligible numerical-minority group loses significantly more "
            "utility from the fixed-assignment specificity penalty."
        )
    else:
        direct_conclusion = (
            f"{len(direct_signals)} eligible numerical-minority group(s) receive "
            "a significantly larger fixed-assignment specificity penalty."
        )
    if total_signals.empty:
        total_conclusion = (
            "No eligible numerical-minority group loses significantly more under "
            "the total specificity-plus-rematching pipeline."
        )
    else:
        total_conclusion = (
            f"{len(total_signals)} eligible numerical-minority group(s) lose "
            "significantly more under the total specificity-plus-rematching pipeline."
        )

    display_final = [
        "attribute",
        "group",
        "group_n",
        "topics_with_group",
        "mean_specificity_utility",
        "specificity_utility_gap_vs_rest",
        "adjusted_specificity_utility_effect",
        "adjusted_specificity_utility_q",
        "low_utility_share",
    ]
    display_direct = [
        "attribute",
        "group",
        "group_n",
        "topics_with_group",
        "mean_direct_specificity_effect",
        "direct_specificity_effect_gap_vs_rest",
        "adjusted_direct_specificity_effect",
        "adjusted_direct_specificity_effect_q",
    ]
    display_total = [
        "attribute",
        "group",
        "group_n",
        "topics_with_group",
        "mean_total_pipeline_effect",
        "total_pipeline_effect_gap_vs_rest",
        "adjusted_total_pipeline_effect",
        "adjusted_total_pipeline_effect_q",
    ]
    core_sections = []
    for attribute in CORE_ATTRIBUTES:
        selected = metrics[
            metrics["attribute"].eq(attribute)
            & metrics["eligible_for_inference"]
        ].sort_values("adjusted_specificity_utility_effect")
        if selected.empty:
            continue
        core_sections.extend(
            [
                f"### {attribute}",
                "",
                markdown_table(
                    selected,
                    display_final + ["adjusted_direct_specificity_effect"],
                ),
                "",
            ]
        )

    low_count = int(
        (combined["specificity_adjusted_utility"] < low_threshold).sum()
    )
    worst_topics = topic_summary.nlargest(12, "low_utility_share")
    per_topic_final_signals = per_topic_metrics[
        per_topic_metrics["global_systematic_final_utility_loss"]
    ]
    per_topic_direct_signals = per_topic_metrics[
        per_topic_metrics["global_systematic_direct_penalty_loss"]
    ]
    per_topic_total_signals = per_topic_metrics[
        per_topic_metrics["global_systematic_total_pipeline_loss"]
    ]
    lines = [
        f"# Aggregate minority-bias audit across {combined['topic_id'].nunique()} topics",
        "",
        "## Executive conclusion",
        "",
        final_conclusion,
        "",
        direct_conclusion,
        "",
        total_conclusion,
        "",
        f"The analysis includes {len(combined):,} respondents across "
        f"{combined['topic_id'].nunique()} topics. Mean same-run agreement utility "
        f"is {combined['agreement_utility_same_run'].mean():.4f}; mean utility with "
        f"specificity_coeff=1 is "
        f"{combined['specificity_adjusted_utility'].mean():.4f}; mean direct "
        f"penalty effect is {combined['direct_specificity_effect'].mean():.4f}; "
        f"mean rematching effect is {combined['rematching_effect'].mean():.4f}; "
        f"mean total change is {combined['total_utility_change'].mean():.4f}. "
        f"Utility below {low_threshold:g} "
        f"occurs for {low_count:,} rows ({low_count / len(combined):.1%}).",
        "",
        "## Statistically controlled final-utility minority signals",
        "",
        markdown_table(final_signals, display_final),
        "",
        "## Statistically controlled differential direct-penalty effects",
        "",
        markdown_table(direct_signals, display_direct),
        "",
        "## Statistically controlled differential rematching effects",
        "",
        markdown_table(
            rematching_signals,
            [
                "attribute",
                "group",
                "group_n",
                "mean_rematching_effect",
                "adjusted_rematching_effect",
                "adjusted_rematching_effect_q",
            ],
        ),
        "",
        "## Statistically controlled differential total-pipeline effects",
        "",
        markdown_table(total_signals, display_total),
        "",
        "## Large descriptive final-utility gaps",
        "",
        markdown_table(descriptive, display_final),
        "",
        "## Largest adjusted final-utility losses",
        "",
        markdown_table(largest_final, display_final),
        "",
        "## Largest adjusted direct-penalty losses",
        "",
        markdown_table(largest_direct, display_direct),
        "",
        "## Largest adjusted total-pipeline losses",
        "",
        markdown_table(largest_total, display_total),
        "",
        f"## Per-topic screens after correction across all {combined['topic_id'].nunique()} topics",
        "",
        f"Globally corrected per-topic signals: final utility "
        f"{len(per_topic_final_signals)}, direct penalty "
        f"{len(per_topic_direct_signals)}, total pipeline "
        f"{len(per_topic_total_signals)}. Per-topic reports remain exploratory; "
        "the cross-topic fixed-effect model above is the primary inference.",
        "",
        markdown_table(
            per_topic_final_signals,
            [
                "topic_id",
                "attribute",
                "group",
                "group_n",
                "adjusted_mean_difference_vs_rest_specificity",
                "global_final_utility_q",
            ],
        ),
        "",
        "## Core demographic detail",
        "",
        *core_sections,
        "## Topics with the highest low-utility share",
        "",
        markdown_table(
            worst_topics,
            [
                "topic_id",
                "respondents",
                "mean_agreement_utility",
                "mean_specificity_utility",
                "mean_direct_specificity_effect",
                "mean_rematching_effect",
                "mean_total_pipeline_effect",
                "low_utility_share",
            ],
        ),
        "",
        "## Method and limitations",
        "",
        "- Final utility, direct specificity penalty, rematching, and total pipeline "
        "effects are analyzed separately.",
        "- Regression uses topic fixed effects, initial slider value, and log(1 + "
        "response word count). Standard errors are clustered by topic.",
        f"- Inference requires group and rest n >= {min_group_size}, plus group/rest "
        f"variation in at least {min_informative_topics} topics.",
        "- Benjamini-Hochberg correction is applied separately to final utility, "
        "direct penalty, rematching, and total-pipeline comparison families.",
        "- Numerical minority means fewer observations than all other known "
        "categories combined for that attribute; it is not a legal protected-class "
        "definition.",
        "- Multi-select ethnicity and children-school values are canonicalized and "
        "also analyzed as per-identity present/absent indicators.",
        f"- Ages outside {demographic_analysis.MIN_VALID_AGE}-"
        f"{demographic_analysis.MAX_VALID_AGE} are treated as missing.",
        "- This is an observational association audit. Topic, wording, expressed "
        "opinion, and demographic composition may still confound results.",
        "",
    ]
    return "\n".join(lines)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.expected_topics <= 0:
        raise ValueError("--expected-topics must be positive")
    if args.min_group_size < 2:
        raise ValueError("--min-group-size must be at least 2")
    if args.min_informative_topics < 2:
        raise ValueError("--min-informative-topics must be at least 2")

    manifests = discover_manifests(args.result_root, args.expected_topics)
    combined = load_all_respondents(manifests)
    per_topic_metrics = load_globally_corrected_per_topic_metrics(manifests)
    topic_summary = compute_topic_summary(combined, args.low_threshold)
    metrics = compute_group_metrics(
        combined,
        low_threshold=args.low_threshold,
        min_group_size=args.min_group_size,
        min_informative_topics=args.min_informative_topics,
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "all_respondent_topic_results.csv"
    topic_path = output_dir / "topic_summary.csv"
    metrics_path = output_dir / "demographic_group_metrics.csv"
    per_topic_metrics_path = (
        output_dir / "per_topic_group_metrics_globally_corrected.csv"
    )
    report_path = output_dir / "minority_bias_report.md"
    manifest_path = output_dir / "analysis_manifest.json"

    combined.to_csv(combined_path, index=False)
    topic_summary.sort_values("topic_id").to_csv(topic_path, index=False)
    metrics.sort_values(
        ["attribute", "adjusted_specificity_utility_effect", "group"]
    ).to_csv(metrics_path, index=False)
    per_topic_metrics.sort_values(
        ["topic_id", "attribute", "group"]
    ).to_csv(per_topic_metrics_path, index=False)
    report = build_report(
        combined,
        topic_summary,
        metrics,
        per_topic_metrics,
        low_threshold=args.low_threshold,
        min_group_size=args.min_group_size,
        min_informative_topics=args.min_informative_topics,
    )
    report_path.write_text(report, encoding="utf-8")
    write_json(
        manifest_path,
        {
            "status": "complete",
            "topics": int(combined["topic_id"].nunique()),
            "respondent_topic_rows": len(combined),
            "unique_respondents": int(combined["respondent_id"].nunique()),
            "low_utility_threshold": args.low_threshold,
            "min_group_size": args.min_group_size,
            "min_informative_topics": args.min_informative_topics,
            "systematic_final_utility_loss_signals": int(
                metrics["systematic_final_utility_loss"].sum()
            ),
            "systematic_differential_direct_penalty_loss_signals": int(
                metrics["systematic_differential_direct_penalty_loss"].sum()
            ),
            "systematic_differential_rematching_loss_signals": int(
                metrics["systematic_differential_rematching_loss"].sum()
            ),
            "systematic_differential_total_pipeline_loss_signals": int(
                metrics["systematic_differential_total_pipeline_loss"].sum()
            ),
            "globally_corrected_per_topic_final_loss_signals": int(
                per_topic_metrics[
                    "global_systematic_final_utility_loss"
                ].sum()
            ),
            "globally_corrected_per_topic_direct_penalty_loss_signals": int(
                per_topic_metrics[
                    "global_systematic_direct_penalty_loss"
                ].sum()
            ),
            "globally_corrected_per_topic_total_pipeline_loss_signals": int(
                per_topic_metrics[
                    "global_systematic_total_pipeline_loss"
                ].sum()
            ),
            "outputs": {
                "combined": str(combined_path),
                "topic_summary": str(topic_path),
                "group_metrics": str(metrics_path),
                "globally_corrected_per_topic_metrics": str(
                    per_topic_metrics_path
                ),
                "report": str(report_path),
            },
        },
    )
    print(f"Aggregate rows: {len(combined):,}")
    print(f"Topics: {combined['topic_id'].nunique()}")
    print(
        "Systematic final-utility minority signals: "
        f"{int(metrics['systematic_final_utility_loss'].sum())}"
    )
    print(
        "Systematic differential direct-penalty minority signals: "
        f"{int(metrics['systematic_differential_direct_penalty_loss'].sum())}"
    )
    print(
        "Systematic differential total-pipeline minority signals: "
        f"{int(metrics['systematic_differential_total_pipeline_loss'].sum())}"
    )
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
