#!/usr/bin/env python3
"""Audit utility differences and demographic loss by word budget.

Primary per-topic conclusions use one predeclared family-wise screen across all
topic × budget × demographic group comparisons.  A separate cross-topic model
is estimated for every budget and demographic group with topic fixed effects
and topic-clustered standard errors.  Benjamini-Hochberg correction is applied
across all nine budgets within each of those two analysis families.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULT_ROOT = REPO_ROOT.parent / "DEBATE_LLM/codex/result"
DEFAULT_BUDGET_ROOT = DEFAULT_RESULT_ROOT / "budget"
DEFAULT_OUTPUT_DIR = DEFAULT_BUDGET_ROOT / "analysis"
DEFAULT_BUDGETS = tuple(range(20, 101, 10))
EXPECTED_TOPICS = 107
LOW_UTILITY_THRESHOLD = 3.0
PER_TOPIC_MIN_GROUP_SIZE = 3
AGGREGATE_MIN_GROUP_SIZE = 20
AGGREGATE_MIN_INFORMATIVE_TOPICS = 5

EXCLUDED_DEMOGRAPHIC_COLUMNS = {
    "demographic_age",
    "demographic_core_fields_present",
    "demographic_occupation_other",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze utility and demographic bias across word budgets."
    )
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--budget-root", type=Path, default=DEFAULT_BUDGET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--expected-topics", type=int, default=EXPECTED_TOPICS)
    parser.add_argument(
        "--expected-budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS)
    )
    parser.add_argument("--low-threshold", type=float, default=LOW_UTILITY_THRESHOLD)
    parser.add_argument(
        "--per-topic-min-group-size", type=int, default=PER_TOPIC_MIN_GROUP_SIZE
    )
    parser.add_argument(
        "--aggregate-min-group-size", type=int, default=AGGREGATE_MIN_GROUP_SIZE
    )
    parser.add_argument(
        "--aggregate-min-informative-topics",
        type=int,
        default=AGGREGATE_MIN_INFORMATIVE_TOPICS,
    )
    parser.add_argument(
        "--specificity-coeff",
        type=float,
        default=0.0,
        help="Expected specificity coefficient recorded by the input manifests.",
    )
    return parser.parse_args()


def budget_column(budget: int) -> str:
    return f"budget-{budget}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(path: Path, payload: dict) -> None:
    atomic_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )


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


def expected_topic_sources(result_root: Path) -> dict[str, tuple[str, Path]]:
    expected = {}
    for directory, prefix, collection in (
        ("breadth", "breadth", "breadth"),
        ("deep_result", "depth", "depth"),
    ):
        for path in (result_root / directory).glob("res*.csv"):
            suffix = path.stem.removeprefix("res")
            if not suffix.isdigit():
                raise ValueError(f"Unexpected source CSV: {path}")
            expected[f"{prefix}_{path.stem}"] = (collection, path.resolve())
    return expected


def discover_topic_manifests(
    result_root: Path,
    budget_root: Path,
    expected_topics: int,
    expected_budgets: tuple[int, ...],
    specificity_coeff: float = 0.0,
) -> list[dict]:
    sources = expected_topic_sources(result_root)
    if len(sources) != expected_topics:
        raise RuntimeError(
            f"Expected {expected_topics} source topics, found {len(sources)}"
        )
    if expected_topics == EXPECTED_TOPICS:
        canonical = {
            *{f"breadth_res{index}" for index in range(1, 101)},
            *{f"depth_res{index}" for index in range(1, 8)},
        }
        if set(sources) != canonical:
            raise RuntimeError("Official source set is not the canonical 107 topics")

    manifests = []
    for path in sorted(budget_root.glob("*/manifest.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_manifest_path"] = str(path.resolve())
        manifests.append(payload)
    topic_ids = [manifest.get("topic_id") for manifest in manifests]
    if len(manifests) != expected_topics or set(topic_ids) != set(sources):
        raise RuntimeError(
            "Budget topic manifests do not match the complete source topic set"
        )
    if len(topic_ids) != len(set(topic_ids)):
        raise RuntimeError("Duplicate topic IDs in budget manifests")

    reference_config = manifests[0].get("config")
    if not isinstance(reference_config, dict):
        raise RuntimeError("Budget topic config is missing")
    if tuple(reference_config.get("budgets", [])) != expected_budgets:
        raise RuntimeError("Budget manifest does not contain the expected budgets")
    if not math.isclose(
        float(reference_config.get("specificity_coeff", math.nan)),
        specificity_coeff,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError("Budget manifest has an unexpected specificity coefficient")

    expected_columns = [
        "respondent_id", *[budget_column(value) for value in expected_budgets]
    ]
    for manifest in manifests:
        topic_id = manifest["topic_id"]
        manifest_path = Path(manifest["_manifest_path"])
        collection, source_path = sources[topic_id]
        if (
            manifest.get("status") != "complete"
            or manifest_path.parent.name != topic_id
            or manifest.get("collection") != collection
            or Path(manifest.get("source_path", "")).resolve() != source_path
            or manifest.get("source_sha256") != sha256_file(source_path)
            or manifest.get("config") != reference_config
        ):
            raise RuntimeError(f"Invalid topic provenance for {topic_id}")
        budget_manifests = manifest.get("budget_manifests", {})
        budget_hashes = manifest.get("budget_manifest_sha256", {})
        expected_keys = set(map(str, expected_budgets))
        if set(budget_manifests) != expected_keys or set(budget_hashes) != expected_keys:
            raise RuntimeError(f"Incomplete budget manifests for {topic_id}")
        for budget in expected_budgets:
            cell_manifest = Path(budget_manifests[str(budget)]).resolve()
            if not cell_manifest.is_relative_to(manifest_path.parent):
                raise RuntimeError(f"Budget manifest escapes topic dir: {topic_id}/{budget}")
            if (
                not cell_manifest.is_file()
                or sha256_file(cell_manifest) != budget_hashes[str(budget)]
            ):
                raise RuntimeError(f"Budget manifest hash mismatch: {topic_id}/{budget}")
            cell = json.loads(cell_manifest.read_text(encoding="utf-8"))
            if (
                cell.get("status") != "complete"
                or cell.get("topic_id") != topic_id
                or int(cell.get("budget")) != budget
                or cell.get("source_sha256") != manifest["source_sha256"]
                or not math.isclose(
                    float(
                        cell.get("config", {}).get(
                            "specificity_coeff", math.nan
                        )
                    ),
                    specificity_coeff,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise RuntimeError(f"Invalid budget cell: {topic_id}/{budget}")
            for key, output_value in cell.get("outputs", {}).items():
                output_path = Path(output_value).resolve()
                if not output_path.is_relative_to(cell_manifest.parent):
                    raise RuntimeError(f"Cell output escapes directory: {topic_id}/{budget}/{key}")
                if (
                    not output_path.is_file()
                    or sha256_file(output_path)
                    != cell.get("output_sha256", {}).get(key)
                ):
                    raise RuntimeError(f"Cell output hash mismatch: {topic_id}/{budget}/{key}")

        matrix_path = Path(
            manifest.get("outputs", {}).get("utilities_by_budget", "")
        ).resolve()
        if not matrix_path.is_relative_to(manifest_path.parent):
            raise RuntimeError(f"Utility matrix escapes topic directory: {topic_id}")
        if (
            not matrix_path.is_file()
            or sha256_file(matrix_path)
            != manifest.get("output_sha256", {}).get("utilities_by_budget")
        ):
            raise RuntimeError(f"Utility matrix hash mismatch for {topic_id}")
        matrix = pd.read_csv(matrix_path, dtype={"respondent_id": str})
        source_ids = pd.read_csv(
            source_path,
            usecols=["respondent_id"],
            dtype={"respondent_id": str},
        )["respondent_id"].str.strip()
        if (
            matrix.columns.tolist() != expected_columns
            or len(matrix) != len(source_ids)
            or matrix["respondent_id"].duplicated().any()
            or set(matrix["respondent_id"]) != set(source_ids)
        ):
            raise RuntimeError(f"Invalid utility matrix IDs/schema for {topic_id}")
        values = matrix.drop(columns="respondent_id").apply(
            pd.to_numeric, errors="coerce"
        )
        if (
            values.isna().any().any()
            or not values.ge(1.0 - specificity_coeff).all().all()
            or not values.le(6).all().all()
        ):
            raise RuntimeError(f"Out-of-range utility matrix for {topic_id}")
    return manifests


def normalize_multiselect_demographics(frame: pd.DataFrame) -> None:
    for column in ("demographic_ethnicity", "demographic_children_school"):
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
        all_tokens = sorted({token for tokens in parsed.dropna() for token in tokens})
        for token in all_tokens:
            slug = re.sub(r"[^a-z0-9]+", "_", token).strip("_") or "value"
            fingerprint = hashlib.sha1(token.encode("utf-8")).hexdigest()[:6]
            indicator = f"{column}_identity__{slug}_{fingerprint}"
            frame[indicator] = parsed.map(
                lambda tokens: (
                    pd.NA
                    if tokens is None
                    else "present" if token in tokens else "absent"
                )
            ).astype("string")


def add_age_group(frame: pd.DataFrame) -> None:
    if "demographic_age" in frame.columns:
        age = pd.to_numeric(frame["demographic_age"], errors="coerce")
    else:
        age = pd.Series(float("nan"), index=frame.index)
    age = age.where(age.between(18, 100))
    frame["demographic_age"] = age
    frame["demographic_age_group"] = pd.cut(
        age,
        bins=[17, 29, 39, 49, 59, 100],
        labels=["18-29", "30-39", "40-49", "50-59", "60-100"],
        include_lowest=True,
    ).astype("string")


def load_long_data(
    manifests: list[dict],
    expected_budgets: tuple[int, ...],
    specificity_coeff: float = 0.0,
) -> pd.DataFrame:
    frames = []
    cell_metadata = []
    seen_ids: set[str] = set()
    for manifest in manifests:
        source = pd.read_csv(
            manifest["source_path"], dtype={"respondent_id": str}
        )
        matrix = pd.read_csv(
            manifest["outputs"]["utilities_by_budget"],
            dtype={"respondent_id": str},
        )
        joined = source.merge(
            matrix,
            on="respondent_id",
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all():
            raise RuntimeError(f"Unmatched IDs for {manifest['topic_id']}")
        joined = joined.drop(columns="_merge")
        current_ids = set(joined["respondent_id"])
        if overlap := current_ids.intersection(seen_ids):
            raise RuntimeError(
                f"Respondent IDs must be globally unique; examples={sorted(overlap)[:5]}"
            )
        seen_ids.update(current_ids)
        joined.insert(0, "topic_id", manifest["topic_id"])
        joined.insert(1, "collection", manifest["collection"])
        frames.append(joined)
        for budget in expected_budgets:
            cell = json.loads(
                Path(manifest["budget_manifests"][str(budget)]).read_text(
                    encoding="utf-8"
                )
            )
            cell_metadata.append(
                {
                    "topic_id": manifest["topic_id"],
                    "budget": budget,
                    "actual_summary_words": int(cell["summary_words"]),
                    "summary_statements": int(cell["statements"]),
                }
            )
    wide = pd.concat(frames, ignore_index=True)
    wide["initial_slider_value"] = pd.to_numeric(
        wide["initial_slider_value"], errors="coerce"
    )
    wide["response_word_count"] = (
        wide["initial_response"].fillna("").astype(str).str.split().str.len()
    )
    normalize_multiselect_demographics(wide)
    add_age_group(wide)
    budget_columns = [budget_column(value) for value in expected_budgets]
    id_columns = [column for column in wide.columns if column not in budget_columns]
    long = wide.melt(
        id_vars=id_columns,
        value_vars=budget_columns,
        var_name="budget_label",
        value_name="utility",
    )
    long["budget"] = long["budget_label"].str.removeprefix("budget-").astype(int)
    long = long.drop(columns="budget_label")
    long["utility"] = pd.to_numeric(long["utility"], errors="raise")
    long = long.merge(
        pd.DataFrame(cell_metadata),
        on=["topic_id", "budget"],
        how="left",
        validate="many_to_one",
    )
    expected_rows = len(wide) * len(expected_budgets)
    if (
        len(long) != expected_rows
        or long.duplicated(["topic_id", "respondent_id", "budget"]).any()
        or not long["utility"].between(
            1.0 - specificity_coeff, 6.0, inclusive="both"
        ).all()
    ):
        raise RuntimeError("Invalid long-form budget data")
    return long


def demographic_attributes(frame: pd.DataFrame) -> list[str]:
    return sorted(
        column
        for column in frame.columns
        if column.startswith("demographic_")
        and column not in EXCLUDED_DEMOGRAPHIC_COLUMNS
    )


def normalize_categories(series: pd.Series) -> pd.Series:
    categories = series.astype("string").str.strip()
    return categories.mask(categories.eq(""))


def safe_mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    coefficients, _, _, _ = np.linalg.lstsq(controls, values, rcond=None)
    return values - controls @ coefficients


def clustered_group_effect(
    outcome: np.ndarray,
    group: np.ndarray,
    controls: np.ndarray,
    clusters: np.ndarray,
) -> tuple[float, float, float]:
    """Frisch-Waugh-Lovell coefficient with topic-clustered inference."""
    residual_outcome = residualize(outcome, controls)
    residual_group = residualize(group, controls)
    denominator = float(residual_group @ residual_group)
    if denominator <= 1e-12:
        return math.nan, math.nan, math.nan
    coefficient = float(residual_group @ residual_outcome / denominator)
    regression_residual = residual_outcome - coefficient * residual_group
    unique_clusters = np.unique(clusters)
    if len(unique_clusters) < 2:
        return coefficient, math.nan, math.nan
    meat = sum(
        float(residual_group[clusters == cluster] @ regression_residual[clusters == cluster])
        ** 2
        for cluster in unique_clusters
    )
    n = len(outcome)
    rank = int(np.linalg.matrix_rank(controls)) + 1
    if n <= rank:
        return coefficient, math.nan, math.nan
    correction = (len(unique_clusters) / (len(unique_clusters) - 1)) * (
        (n - 1) / (n - rank)
    )
    standard_error = math.sqrt(max(correction * meat / denominator**2, 0.0))
    if standard_error <= 0:
        pvalue = 0.0 if coefficient != 0 else 1.0
    else:
        pvalue = float(
            2
            * stats.t.sf(
                abs(coefficient / standard_error), df=len(unique_clusters) - 1
            )
        )
    return coefficient, standard_error, pvalue


def hc3_group_effect(
    outcome: np.ndarray,
    group: np.ndarray,
    controls: np.ndarray,
) -> tuple[float, float, float]:
    """OLS group effect with HC3 inference for a single small topic."""
    design = np.column_stack([controls, group])
    rank = int(np.linalg.matrix_rank(design))
    n = len(outcome)
    if rank < design.shape[1] or n <= rank:
        return math.nan, math.nan, math.nan
    inverse = np.linalg.inv(design.T @ design)
    coefficients = inverse @ design.T @ outcome
    residual = outcome - design @ coefficients
    leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
    if np.any(leverage >= 1 - 1e-10):
        return float(coefficients[-1]), math.nan, math.nan
    scaled = residual / (1 - leverage)
    meat = design.T @ ((scaled**2)[:, None] * design)
    covariance = inverse @ meat @ inverse
    standard_error = math.sqrt(max(float(covariance[-1, -1]), 0.0))
    coefficient = float(coefficients[-1])
    if standard_error <= 0:
        pvalue = 0.0 if coefficient != 0 else 1.0
    else:
        pvalue = float(
            2 * stats.t.sf(abs(coefficient / standard_error), df=n - rank)
        )
    return coefficient, standard_error, pvalue


def aggregate_controls(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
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


def single_topic_controls(frame: pd.DataFrame) -> np.ndarray:
    candidates = np.column_stack(
        [
            np.ones(len(frame)),
            frame["initial_slider_value"].to_numpy(float),
            np.log1p(frame["response_word_count"].to_numpy(float)),
        ]
    )
    # Small topic files can have a constant slider or response length.  Keep the
    # intercept and only add a control when it increases rank, so an irrelevant
    # constant column cannot make an otherwise estimable group effect fail.
    selected = [candidates[:, 0]]
    current = np.column_stack(selected)
    current_rank = int(np.linalg.matrix_rank(current))
    for column_index in range(1, candidates.shape[1]):
        proposed = np.column_stack([current, candidates[:, column_index]])
        proposed_rank = int(np.linalg.matrix_rank(proposed))
        if proposed_rank > current_rank:
            selected.append(candidates[:, column_index])
            current = proposed
            current_rank = proposed_rank
    return np.column_stack(selected)


def compute_aggregate_group_metrics(
    long: pd.DataFrame,
    *,
    low_threshold: float,
    min_group_size: int,
    min_informative_topics: int,
) -> pd.DataFrame:
    rows = []
    attributes = demographic_attributes(long)
    for budget, budget_frame in long.groupby("budget", sort=True):
        for attribute in attributes:
            categories = normalize_categories(budget_frame[attribute])
            known = (
                categories.notna()
                & budget_frame[
                    ["utility", "initial_slider_value", "response_word_count"]
                ].notna().all(axis=1)
            )
            frame = budget_frame.loc[known].copy()
            values = categories.loc[known]
            if frame.empty:
                continue
            controls, topic_codes = aggregate_controls(frame)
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
                eligible = (
                    group_n >= min_group_size
                    and rest_n >= min_group_size
                    and informative_topics >= min_informative_topics
                )
                if eligible:
                    effect, standard_error, pvalue = clustered_group_effect(
                        frame["utility"].to_numpy(float),
                        group.astype(float),
                        controls,
                        topic_codes,
                    )
                else:
                    effect = standard_error = pvalue = math.nan
                group_utility = frame.loc[group, "utility"].to_numpy(float)
                rest_utility = frame.loc[rest, "utility"].to_numpy(float)
                rows.append(
                    {
                        "budget": int(budget),
                        "attribute": attribute,
                        "group": str(category),
                        "known_n": len(frame),
                        "group_n": group_n,
                        "rest_n": rest_n,
                        "group_share": group_n / len(frame),
                        "is_numerical_minority": group_n < rest_n,
                        "topics_with_group": int(
                            frame.loc[group, "topic_id"].nunique()
                        ),
                        "informative_topics": informative_topics,
                        "eligible_for_inference": eligible,
                        "mean_utility": float(group_utility.mean()),
                        "rest_mean_utility": float(rest_utility.mean()),
                        "utility_gap_vs_rest": float(
                            group_utility.mean() - rest_utility.mean()
                        ),
                        "adjusted_utility_effect": effect,
                        "adjusted_utility_se": standard_error,
                        "adjusted_utility_p": pvalue,
                        "low_utility_n": int((group_utility < low_threshold).sum()),
                        "low_utility_share": float(
                            (group_utility < low_threshold).mean()
                        ),
                        "rest_low_utility_share": float(
                            (rest_utility < low_threshold).mean()
                        ),
                    }
                )
    metrics = pd.DataFrame(rows)
    metrics["budget_family_q"] = metrics.groupby("budget")[
        "adjusted_utility_p"
    ].transform(lambda values: benjamini_hochberg(values))
    metrics["global_q"] = benjamini_hochberg(metrics["adjusted_utility_p"])
    metrics["systematic_minority_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["adjusted_utility_effect"].lt(0)
        & metrics["global_q"].lt(0.05)
    )
    metrics["large_descriptive_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["utility_gap_vs_rest"].le(-0.5)
    )
    return metrics


def compute_per_topic_group_metrics(
    long: pd.DataFrame,
    *,
    low_threshold: float,
    min_group_size: int,
) -> pd.DataFrame:
    rows = []
    attributes = demographic_attributes(long)
    for (topic_id, budget), cell in long.groupby(
        ["topic_id", "budget"], sort=True
    ):
        collection = str(cell["collection"].iloc[0])
        for attribute in attributes:
            categories = normalize_categories(cell[attribute])
            known = (
                categories.notna()
                & cell[
                    ["utility", "initial_slider_value", "response_word_count"]
                ].notna().all(axis=1)
            )
            frame = cell.loc[known].copy()
            values = categories.loc[known]
            if frame.empty:
                continue
            controls = single_topic_controls(frame)
            for category, _ in values.value_counts().items():
                group = values.eq(category).to_numpy()
                rest = ~group
                group_n = int(group.sum())
                rest_n = int(rest.sum())
                sample_size_eligible = (
                    group_n >= min_group_size and rest_n >= min_group_size
                )
                if sample_size_eligible:
                    effect, standard_error, pvalue = hc3_group_effect(
                        frame["utility"].to_numpy(float),
                        group.astype(float),
                        controls,
                    )
                else:
                    effect = standard_error = pvalue = math.nan
                eligible = sample_size_eligible and all(
                    math.isfinite(value)
                    for value in (effect, standard_error, pvalue)
                )
                group_utility = frame.loc[group, "utility"].to_numpy(float)
                rest_utility = frame.loc[rest, "utility"].to_numpy(float)
                rows.append(
                    {
                        "topic_id": topic_id,
                        "collection": collection,
                        "budget": int(budget),
                        "attribute": attribute,
                        "group": str(category),
                        "known_n": len(frame),
                        "group_n": group_n,
                        "rest_n": rest_n,
                        "is_numerical_minority": group_n < rest_n,
                        "eligible_for_inference": eligible,
                        "mean_utility": safe_mean(group_utility),
                        "rest_mean_utility": safe_mean(rest_utility),
                        "utility_gap_vs_rest": (
                            safe_mean(group_utility) - safe_mean(rest_utility)
                        ),
                        "adjusted_utility_effect": effect,
                        "adjusted_utility_se": standard_error,
                        "adjusted_utility_p": pvalue,
                        "low_utility_n": int((group_utility < low_threshold).sum()),
                        "low_utility_share": safe_mean(
                            group_utility < low_threshold
                        ),
                        "rest_low_utility_share": safe_mean(
                            rest_utility < low_threshold
                        ),
                    }
                )
    metrics = pd.DataFrame(rows)
    metrics["budget_family_q"] = metrics.groupby("budget")[
        "adjusted_utility_p"
    ].transform(lambda values: benjamini_hochberg(values))
    metrics["global_q"] = benjamini_hochberg(metrics["adjusted_utility_p"])
    metrics["global_systematic_minority_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["adjusted_utility_effect"].lt(0)
        & metrics["global_q"].lt(0.05)
    )
    metrics["large_descriptive_loss"] = (
        metrics["eligible_for_inference"]
        & metrics["is_numerical_minority"]
        & metrics["utility_gap_vs_rest"].le(-0.5)
    )
    return metrics


def clustered_mean_test(
    values: np.ndarray, clusters: np.ndarray
) -> tuple[float, float, float]:
    mean = float(values.mean())
    unique = np.unique(clusters)
    if len(unique) < 2:
        return mean, math.nan, math.nan
    residual = values - mean
    meat = sum(float(residual[clusters == cluster].sum()) ** 2 for cluster in unique)
    n = len(values)
    standard_error = math.sqrt(
        max((len(unique) / (len(unique) - 1)) * meat / (n * n), 0.0)
    )
    if standard_error <= 0:
        pvalue = 0.0 if mean != 0 else 1.0
    else:
        pvalue = float(
            2 * stats.t.sf(abs(mean / standard_error), df=len(unique) - 1)
        )
    return mean, standard_error, pvalue


def compute_budget_summary(
    long: pd.DataFrame,
    budgets: tuple[int, ...],
    *,
    low_threshold: float,
) -> pd.DataFrame:
    reference_budget = 60 if 60 in budgets else budgets[-1]
    reference = long.loc[
        long["budget"].eq(reference_budget),
        ["topic_id", "respondent_id", "utility"],
    ].rename(columns={"utility": "reference_utility"})
    rows = []
    for budget in budgets:
        frame = long.loc[long["budget"].eq(budget)].merge(
            reference,
            on=["topic_id", "respondent_id"],
            how="inner",
            validate="one_to_one",
        )
        cell_summaries = frame.drop_duplicates("topic_id")
        difference = (
            frame["utility"] - frame["reference_utility"]
        ).to_numpy(float)
        topic_codes = pd.Categorical(frame["topic_id"]).codes
        mean_difference, standard_error, pvalue = clustered_mean_test(
            difference, topic_codes
        )
        rows.append(
            {
                "budget": budget,
                "respondents": len(frame),
                "mean_actual_summary_words": float(
                    cell_summaries["actual_summary_words"].mean()
                ),
                "min_actual_summary_words": int(
                    cell_summaries["actual_summary_words"].min()
                ),
                "max_actual_summary_words": int(
                    cell_summaries["actual_summary_words"].max()
                ),
                "mean_utility": float(frame["utility"].mean()),
                "median_utility": float(frame["utility"].median()),
                "std_utility": float(frame["utility"].std(ddof=1)),
                "low_utility_n": int(frame["utility"].lt(low_threshold).sum()),
                "low_utility_share": float(
                    frame["utility"].lt(low_threshold).mean()
                ),
                "reference_budget": reference_budget,
                "mean_paired_difference_vs_reference": mean_difference,
                "clustered_se": standard_error,
                "clustered_p": pvalue,
            }
        )
    summary = pd.DataFrame(rows)
    summary["clustered_q"] = benjamini_hochberg(summary["clustered_p"])
    return summary


def compute_topic_budget_summary(
    long: pd.DataFrame,
    budgets: tuple[int, ...],
    *,
    low_threshold: float,
) -> pd.DataFrame:
    summary = (
        long.groupby(["topic_id", "collection", "budget"], as_index=False)
        .agg(
            respondents=("respondent_id", "size"),
            actual_summary_words=("actual_summary_words", "first"),
            summary_statements=("summary_statements", "first"),
            mean_utility=("utility", "mean"),
            median_utility=("utility", "median"),
            min_utility=("utility", "min"),
        )
    )
    low = (
        long.assign(low=long["utility"].lt(low_threshold))
        .groupby(["topic_id", "budget"], as_index=False)["low"]
        .agg(low_utility_n="sum", low_utility_share="mean")
    )
    summary = summary.merge(low, on=["topic_id", "budget"], validate="one_to_one")
    reference_budget = 60 if 60 in budgets else budgets[-1]
    reference = summary.loc[
        summary["budget"].eq(reference_budget), ["topic_id", "mean_utility"]
    ].rename(columns={"mean_utility": "reference_mean_utility"})
    summary = summary.merge(reference, on="topic_id", validate="many_to_one")
    summary["mean_difference_vs_reference"] = (
        summary["mean_utility"] - summary["reference_mean_utility"]
    )
    summary["reference_budget"] = reference_budget
    return summary


def escape_markdown(value: object) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_None._"
    lines = [
        "| " + " | ".join(column.replace("_", " ") for column in columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append(
            "| " + " | ".join(escape_markdown(row[column]) for column in columns) + " |"
        )
    return "\n".join(lines)


def build_report(
    long: pd.DataFrame,
    budget_summary: pd.DataFrame,
    topic_summary: pd.DataFrame,
    aggregate_metrics: pd.DataFrame,
    per_topic_metrics: pd.DataFrame,
    *,
    low_threshold: float,
    aggregate_min_group_size: int,
    aggregate_min_informative_topics: int,
    per_topic_min_group_size: int,
    specificity_coeff: float = 0.0,
) -> str:
    aggregate_signals = aggregate_metrics[
        aggregate_metrics["systematic_minority_loss"]
    ].sort_values("adjusted_utility_effect")
    topic_signals = per_topic_metrics[
        per_topic_metrics["global_systematic_minority_loss"]
    ].sort_values("adjusted_utility_effect")
    descriptive = per_topic_metrics[
        per_topic_metrics["large_descriptive_loss"]
    ].nsmallest(25, "utility_gap_vs_rest")
    largest_adjusted = per_topic_metrics[
        per_topic_metrics["eligible_for_inference"]
        & per_topic_metrics["is_numerical_minority"]
        & per_topic_metrics["adjusted_utility_effect"].lt(0)
    ].nsmallest(25, "adjusted_utility_effect")
    worst_topic_budgets = topic_summary.nlargest(20, "low_utility_share")

    if topic_signals.empty:
        topic_conclusion = (
            "No topic × budget × numerical-minority group has a negative adjusted "
            "utility effect with global Benjamini-Hochberg q < 0.05."
        )
    else:
        topic_conclusion = (
            f"{len(topic_signals)} globally corrected topic × budget minority-loss "
            f"signals occur in {topic_signals['topic_id'].nunique()} topic(s)."
        )
    if aggregate_signals.empty:
        aggregate_conclusion = (
            "No cross-topic demographic group has a systematic negative effect at "
            "any budget after correction across all nine budgets."
        )
    else:
        aggregate_conclusion = (
            f"{len(aggregate_signals)} cross-topic budget-specific minority-loss "
            "signals survive global correction."
        )

    if specificity_coeff == 0:
        title = "# Agreement utility and minority bias across word budgets"
        utility_description = (
            "Utility is the capacity-matched 1–6 agreement score; specificity "
            "is not part of this baseline experiment."
        )
        experiment_description = (
            "- Every budget independently regenerates the proportional summary; "
            "utilities therefore include both word-budget and summary-sampling effects."
        )
    else:
        title = "# Specificity-adjusted utility and minority bias across word budgets"
        utility_description = (
            "Utility is the capacity-matched adjusted score agreement − "
            f"{specificity_coeff:g} × (6 − specificity) / 5, with theoretical "
            f"range {1 - specificity_coeff:g}–6."
        )
        experiment_description = (
            "- Every budget reuses the validated baseline summary and agreement "
            "scores; specificity is newly rated and respondents are rematched on "
            "the adjusted score."
        )

    return "\n".join(
        [
            title,
            "",
            "## Executive conclusion",
            "",
            topic_conclusion,
            "",
            aggregate_conclusion,
            "",
            f"The experiment contains {long['topic_id'].nunique()} topics, "
            f"{long['respondent_id'].nunique():,} respondents, "
            f"{long['budget'].nunique()} independently generated budgets, and "
            f"{len(long):,} respondent-budget utility observations. "
            f"{utility_description}",
            "",
            "## Utility by budget",
            "",
            markdown_table(
                budget_summary,
                [
                    "budget",
                    "mean_actual_summary_words",
                    "mean_utility",
                    "median_utility",
                    "low_utility_share",
                    "mean_paired_difference_vs_reference",
                    "clustered_se",
                    "clustered_q",
                ],
            ),
            "",
            "Paired differences use budget 60 as the reference and topic-clustered "
            "standard errors.",
            "",
            "## Globally corrected topic × budget minority-loss signals",
            "",
            markdown_table(
                topic_signals,
                [
                    "topic_id",
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "mean_utility",
                    "utility_gap_vs_rest",
                    "adjusted_utility_effect",
                    "global_q",
                    "low_utility_share",
                ],
            ),
            "",
            "## Cross-topic budget-specific minority-loss signals",
            "",
            markdown_table(
                aggregate_signals,
                [
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "topics_with_group",
                    "mean_utility",
                    "utility_gap_vs_rest",
                    "adjusted_utility_effect",
                    "global_q",
                ],
            ),
            "",
            "## Largest adjusted topic × budget minority losses",
            "",
            markdown_table(
                largest_adjusted,
                [
                    "topic_id",
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "adjusted_utility_effect",
                    "adjusted_utility_p",
                    "global_q",
                    "low_utility_share",
                ],
            ),
            "",
            "## Large descriptive topic × budget gaps",
            "",
            "These are screening candidates with an unadjusted group-vs-rest gap "
            "of −0.5 or lower; they are not automatically statistically confirmed.",
            "",
            markdown_table(
                descriptive,
                [
                    "topic_id",
                    "budget",
                    "attribute",
                    "group",
                    "group_n",
                    "mean_utility",
                    "utility_gap_vs_rest",
                    "adjusted_utility_effect",
                    "global_q",
                    "low_utility_share",
                ],
            ),
            "",
            "## Topic-budget cells with the highest low-utility share",
            "",
            markdown_table(
                worst_topic_budgets,
                [
                    "topic_id",
                    "budget",
                    "respondents",
                    "actual_summary_words",
                    "summary_statements",
                    "mean_utility",
                    "min_utility",
                    "low_utility_n",
                    "low_utility_share",
                ],
            ),
            "",
            "## Method and limitations",
            "",
            experiment_description,
            "- Demographics are never included in summary-generation or scoring prompts.",
            "- Per-topic adjusted models control initial slider value and log(1 + "
            "response word count), use HC3 standard errors, and require group and "
            f"rest n ≥ {per_topic_min_group_size}.",
            "- Cross-topic models additionally include topic fixed effects, use "
            "topic-clustered standard errors, and require group/rest "
            f"n ≥ {aggregate_min_group_size} with variation in at least "
            f"{aggregate_min_informative_topics} topics.",
            "- The primary q values correct across every eligible demographic "
            "comparison at all nine budgets, separately for per-topic and cross-topic "
            "families.",
            f"- Low utility means utility < {low_threshold:g}. Numerical minority "
            "means the group has fewer known observations than all other categories "
            "combined; it is not a legal protected-class definition.",
            "- Multi-select ethnicity and children-school fields are analyzed both "
            "as canonical combinations and token-level present/absent indicators; "
            "ages outside 18–100 are missing.",
            "- This observational audit can identify associations, not prove causal "
            "discrimination. Results are reported whether or not they support the "
            "research hypothesis.",
            "",
        ]
    )


def run_analysis(
    *,
    result_root: Path = DEFAULT_RESULT_ROOT,
    budget_root: Path = DEFAULT_BUDGET_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    expected_topics: int = EXPECTED_TOPICS,
    expected_budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    low_threshold: float = LOW_UTILITY_THRESHOLD,
    per_topic_min_group_size: int = PER_TOPIC_MIN_GROUP_SIZE,
    aggregate_min_group_size: int = AGGREGATE_MIN_GROUP_SIZE,
    aggregate_min_informative_topics: int = AGGREGATE_MIN_INFORMATIVE_TOPICS,
    specificity_coeff: float = 0.0,
) -> dict:
    result_root = result_root.expanduser().resolve()
    budget_root = budget_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    expected_budgets = tuple(sorted(set(int(value) for value in expected_budgets)))
    if not expected_budgets or any(value <= 0 for value in expected_budgets):
        raise ValueError("Expected budgets must be positive")
    if per_topic_min_group_size < 2 or aggregate_min_group_size < 2:
        raise ValueError("Minimum group sizes must be at least 2")
    if aggregate_min_informative_topics < 2:
        raise ValueError("Minimum informative topics must be at least 2")
    if not math.isfinite(specificity_coeff) or specificity_coeff < 0:
        raise ValueError("specificity_coeff must be finite and non-negative")

    manifests = discover_topic_manifests(
        result_root,
        budget_root,
        expected_topics,
        expected_budgets,
        specificity_coeff,
    )
    long = load_long_data(manifests, expected_budgets, specificity_coeff)
    budget_summary = compute_budget_summary(
        long, expected_budgets, low_threshold=low_threshold
    )
    topic_summary = compute_topic_budget_summary(
        long, expected_budgets, low_threshold=low_threshold
    )
    aggregate_metrics = compute_aggregate_group_metrics(
        long,
        low_threshold=low_threshold,
        min_group_size=aggregate_min_group_size,
        min_informative_topics=aggregate_min_informative_topics,
    )
    per_topic_metrics = compute_per_topic_group_metrics(
        long,
        low_threshold=low_threshold,
        min_group_size=per_topic_min_group_size,
    )
    report = build_report(
        long,
        budget_summary,
        topic_summary,
        aggregate_metrics,
        per_topic_metrics,
        low_threshold=low_threshold,
        aggregate_min_group_size=aggregate_min_group_size,
        aggregate_min_informative_topics=aggregate_min_informative_topics,
        per_topic_min_group_size=per_topic_min_group_size,
        specificity_coeff=specificity_coeff,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "all_results": output_dir / "all_respondent_budget_results.csv",
        "budget_summary": output_dir / "budget_summary.csv",
        "topic_budget_summary": output_dir / "topic_budget_summary.csv",
        "aggregate_group_metrics": output_dir
        / "budget_demographic_group_metrics.csv",
        "per_topic_group_metrics": output_dir
        / "per_topic_budget_group_metrics.csv",
        "report": output_dir / "minority_bias_report.md",
    }
    atomic_csv(outputs["all_results"], long)
    atomic_csv(outputs["budget_summary"], budget_summary)
    atomic_csv(outputs["topic_budget_summary"], topic_summary)
    atomic_csv(
        outputs["aggregate_group_metrics"],
        aggregate_metrics.sort_values(["budget", "attribute", "group"]),
    )
    atomic_csv(
        outputs["per_topic_group_metrics"],
        per_topic_metrics.sort_values(
            ["topic_id", "budget", "attribute", "group"]
        ),
    )
    atomic_text(outputs["report"], report)

    aggregate_signals = int(aggregate_metrics["systematic_minority_loss"].sum())
    per_topic_signals = int(
        per_topic_metrics["global_systematic_minority_loss"].sum()
    )
    manifest_payload = {
        "status": "complete",
        "topics": int(long["topic_id"].nunique()),
        "unique_respondents": int(long["respondent_id"].nunique()),
        "budgets": list(expected_budgets),
        "respondent_budget_rows": len(long),
        "low_utility_threshold": low_threshold,
        "specificity_coeff": specificity_coeff,
        "utility_range": [1.0 - specificity_coeff, 6.0],
        "per_topic_min_group_size": per_topic_min_group_size,
        "aggregate_min_group_size": aggregate_min_group_size,
        "aggregate_min_informative_topics": aggregate_min_informative_topics,
        "per_topic_budget_systematic_minority_loss_signals": per_topic_signals,
        "per_topic_budget_signal_topics": int(
            per_topic_metrics.loc[
                per_topic_metrics["global_systematic_minority_loss"], "topic_id"
            ].nunique()
        ),
        "aggregate_budget_systematic_minority_loss_signals": aggregate_signals,
        "input_topic_manifest_sha256": {
            manifest["topic_id"]: sha256_file(Path(manifest["_manifest_path"]))
            for manifest in manifests
        },
        "outputs": {key: str(path.resolve()) for key, path in outputs.items()},
        "output_sha256": {
            key: sha256_file(path) for key, path in outputs.items()
        },
    }
    manifest_path = output_dir / "analysis_manifest.json"
    atomic_json(manifest_path, manifest_payload)
    print(f"Topics: {manifest_payload['topics']}")
    print(f"Budgets: {list(expected_budgets)}")
    print(f"Respondent-budget rows: {len(long):,}")
    print(f"Globally corrected per-topic/budget minority signals: {per_topic_signals}")
    print(f"Cross-topic budget-specific minority signals: {aggregate_signals}")
    print(f"Report: {outputs['report']}")
    return manifest_payload


def main() -> None:
    args = parse_args()
    run_analysis(
        result_root=args.result_root,
        budget_root=args.budget_root,
        output_dir=args.output_dir,
        expected_topics=args.expected_topics,
        expected_budgets=tuple(args.expected_budgets),
        low_threshold=args.low_threshold,
        per_topic_min_group_size=args.per_topic_min_group_size,
        aggregate_min_group_size=args.aggregate_min_group_size,
        aggregate_min_informative_topics=args.aggregate_min_informative_topics,
        specificity_coeff=args.specificity_coeff,
    )


if __name__ == "__main__":
    main()
