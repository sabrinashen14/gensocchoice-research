#!/usr/bin/env python3
"""Audit minority utility at the 25th percentile, mean, and 75th percentile.

This analysis complements, rather than replaces, the adjusted mean models in
``budget_bias_analysis.py``.  It attaches empirical Q25/mean/Q75 group-versus-
rest gaps to every eligible numerical-minority comparison.  Existing globally
corrected mean-model signals remain the inferential result; quantile gaps are
explicitly descriptive because very small per-topic groups do not support
stable quantile-regression inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import budget_bias_analysis as bias


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS_DIR = (
    REPO_ROOT.parent
    / "DEBATE_LLM/codex/result/budget_specificity/analysis"
)
DEFAULT_OUTPUT_DIR = DEFAULT_ANALYSIS_DIR / "quantile_bias"
MATERIAL_GAP = -0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Q25, mean, and Q75 utility gaps for numerical-minority "
            "demographic groups in the specificity-adjusted budget results."
        )
    )
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--material-gap", type=float, default=MATERIAL_GAP)
    return parser.parse_args()


def bool_mask(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype("string").str.lower().eq("true").fillna(False)


def validate_analysis_inputs(analysis_dir: Path) -> dict[str, Path]:
    manifest_path = analysis_dir / "analysis_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing analysis manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "complete"
        or int(manifest.get("topics", 0)) != 107
        or int(manifest.get("respondent_budget_rows", 0)) != 22_752
        or not math.isclose(
            float(manifest.get("specificity_coeff", math.nan)),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise RuntimeError("Input analysis manifest is not the complete coeff=1 run")

    required = {
        "all_results",
        "aggregate_group_metrics",
        "per_topic_group_metrics",
    }
    outputs = manifest.get("outputs", {})
    hashes = manifest.get("output_sha256", {})
    if not required.issubset(outputs) or not required.issubset(hashes):
        raise RuntimeError("Input analysis manifest is missing required outputs")

    paths: dict[str, Path] = {}
    for key in required:
        path = Path(outputs[key]).resolve()
        if (
            not path.is_relative_to(analysis_dir)
            or not path.is_file()
            or bias.sha256_file(path) != hashes[key]
        ):
            raise RuntimeError(f"Invalid or changed analysis input: {key}")
        paths[key] = path
    paths["manifest"] = manifest_path.resolve()
    return paths


def membership_sha256(
    known_ids: pd.Series, group_ids: pd.Series, scope: str | None = None
) -> str:
    membership = {
        "known": sorted(known_ids.astype(str)),
        "group": sorted(group_ids.astype(str)),
    }
    payload = json.dumps(
        membership if scope is None else {"scope": scope, **membership},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def quantile_record(
    frame: pd.DataFrame,
    attribute: str,
    group_name: str,
    expected_group_n: int,
    expected_rest_n: int,
    scope: str,
) -> dict[str, object]:
    categories = bias.normalize_categories(frame[attribute])
    known = categories.notna() & frame[
        ["utility", "initial_slider_value", "response_word_count"]
    ].notna().all(axis=1)
    known_frame = frame.loc[known]
    known_categories = categories.loc[known]
    group = known_categories.eq(group_name).to_numpy()
    rest = ~group
    if int(group.sum()) != expected_group_n or int(rest.sum()) != expected_rest_n:
        raise RuntimeError(
            f"Demographic membership mismatch for {attribute}={group_name}: "
            f"expected {expected_group_n}/{expected_rest_n}, got "
            f"{int(group.sum())}/{int(rest.sum())}"
        )
    group_utility = known_frame.loc[group, "utility"].to_numpy(float)
    rest_utility = known_frame.loc[rest, "utility"].to_numpy(float)
    group_q25, group_q75 = np.quantile(
        group_utility, [0.25, 0.75], method="linear"
    )
    rest_q25, rest_q75 = np.quantile(
        rest_utility, [0.25, 0.75], method="linear"
    )
    group_mean = float(group_utility.mean())
    rest_mean = float(rest_utility.mean())
    return {
        "respondent_group_sha256": membership_sha256(
            known_frame["respondent_id"],
            known_frame.loc[group, "respondent_id"],
        ),
        "empirical_contrast_sha256": membership_sha256(
            known_frame["respondent_id"],
            known_frame.loc[group, "respondent_id"],
            scope,
        ),
        "q25_utility": float(group_q25),
        "rest_q25_utility": float(rest_q25),
        "q25_gap_vs_rest": float(group_q25 - rest_q25),
        "mean_utility": group_mean,
        "rest_mean_utility": rest_mean,
        "mean_gap_vs_rest": group_mean - rest_mean,
        "q75_utility": float(group_q75),
        "rest_q75_utility": float(rest_q75),
        "q75_gap_vs_rest": float(group_q75 - rest_q75),
    }


def compute_quantile_metrics(
    long: pd.DataFrame,
    metrics: pd.DataFrame,
    *,
    aggregate: bool,
    material_gap: float,
) -> pd.DataFrame:
    eligible = metrics.loc[
        bool_mask(metrics["eligible_for_inference"])
        & bool_mask(metrics["is_numerical_minority"])
    ].copy()
    signal_column = (
        "systematic_minority_loss"
        if aggregate
        else "global_systematic_minority_loss"
    )
    frame_groups = (
        {(int(budget),): frame for budget, frame in long.groupby("budget")}
        if aggregate
        else {
            (str(topic_id), int(budget)): frame
            for (topic_id, budget), frame in long.groupby(
                ["topic_id", "budget"]
            )
        }
    )

    rows = []
    for metric in eligible.itertuples(index=False):
        key = (
            (int(metric.budget),)
            if aggregate
            else (str(metric.topic_id), int(metric.budget))
        )
        record = quantile_record(
            frame_groups[key],
            str(metric.attribute),
            str(metric.group),
            int(metric.group_n),
            int(metric.rest_n),
            (
                f"cross-topic/budget-{int(metric.budget)}"
                if aggregate
                else f"{str(metric.topic_id)}/budget-{int(metric.budget)}"
            ),
        )
        if not math.isclose(
            float(metric.mean_utility),
            float(record["mean_utility"]),
            rel_tol=0.0,
            abs_tol=1e-10,
        ) or not math.isclose(
            float(metric.rest_mean_utility),
            float(record["rest_mean_utility"]),
            rel_tol=0.0,
            abs_tol=1e-10,
        ):
            raise RuntimeError("Mean utility does not reproduce the source metrics")

        base = {
            "budget": int(metric.budget),
            "attribute": str(metric.attribute),
            "group": str(metric.group),
            "known_n": int(metric.known_n),
            "group_n": int(metric.group_n),
            "rest_n": int(metric.rest_n),
        }
        if not aggregate:
            base = {
                "topic_id": str(metric.topic_id),
                "collection": str(metric.collection),
                **base,
            }
        else:
            base.update(
                {
                    "topics_with_group": int(metric.topics_with_group),
                    "informative_topics": int(metric.informative_topics),
                }
            )
        base.update(record)
        base.update(
            {
                "mean_adjusted_effect": float(metric.adjusted_utility_effect),
                "mean_global_q": float(metric.global_q),
                "mean_globally_corrected_bias": bool(
                    getattr(metric, signal_column)
                ),
            }
        )
        base["q25_lower_than_rest"] = base["q25_gap_vs_rest"] < 0
        base["mean_lower_than_rest"] = base["mean_gap_vs_rest"] < 0
        base["q75_lower_than_rest"] = base["q75_gap_vs_rest"] < 0
        base["all_three_lower_than_rest"] = (
            base["q25_lower_than_rest"]
            and base["mean_lower_than_rest"]
            and base["q75_lower_than_rest"]
        )
        base["q25_material_gap"] = base["q25_gap_vs_rest"] <= material_gap
        base["mean_material_gap"] = base["mean_gap_vs_rest"] <= material_gap
        base["q75_material_gap"] = base["q75_gap_vs_rest"] <= material_gap
        base["all_three_material_gaps"] = (
            base["q25_material_gap"]
            and base["mean_material_gap"]
            and base["q75_material_gap"]
        )
        rows.append(base)
    return pd.DataFrame(rows)


def persistent_cross_budget_summary(cross: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (attribute, group), frame in cross.groupby(["attribute", "group"]):
        rows.append(
            {
                "attribute": attribute,
                "group": group,
                "eligible_budgets": int(frame["budget"].nunique()),
                "q25_lower_budgets": int(frame["q25_lower_than_rest"].sum()),
                "mean_lower_budgets": int(frame["mean_lower_than_rest"].sum()),
                "q75_lower_budgets": int(frame["q75_lower_than_rest"].sum()),
                "all_three_lower_budgets": int(
                    frame["all_three_lower_than_rest"].sum()
                ),
                "all_three_material_budgets": int(
                    frame["all_three_material_gaps"].sum()
                ),
                "mean_q25_gap": float(frame["q25_gap_vs_rest"].mean()),
                "mean_mean_gap": float(frame["mean_gap_vs_rest"].mean()),
                "mean_q75_gap": float(frame["q75_gap_vs_rest"].mean()),
                "any_corrected_mean_bias": bool(
                    frame["mean_globally_corrected_bias"].any()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["all_three_lower_budgets", "mean_mean_gap"],
        ascending=[False, True],
    )


def unique_count(frame: pd.DataFrame, mask: pd.Series | None = None) -> int:
    selected = frame if mask is None else frame.loc[mask]
    return int(selected["empirical_contrast_sha256"].nunique())


def unique_group_count(
    frame: pd.DataFrame, mask: pd.Series | None = None
) -> int:
    selected = frame if mask is None else frame.loc[mask]
    return int(selected["respondent_group_sha256"].nunique())


def descriptive_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "unique_comparisons": unique_count(frame),
        "q25_lower": unique_count(frame, frame["q25_lower_than_rest"]),
        "mean_lower": unique_count(frame, frame["mean_lower_than_rest"]),
        "q75_lower": unique_count(frame, frame["q75_lower_than_rest"]),
        "all_three_lower": unique_count(
            frame, frame["all_three_lower_than_rest"]
        ),
        "q25_material": unique_count(frame, frame["q25_material_gap"]),
        "mean_material": unique_count(frame, frame["mean_material_gap"]),
        "q75_material": unique_count(frame, frame["q75_material_gap"]),
        "all_three_material": unique_count(
            frame, frame["all_three_material_gaps"]
        ),
    }


def build_report(
    local: pd.DataFrame,
    cross: pd.DataFrame,
    persistent: pd.DataFrame,
    material_gap: float,
) -> str:
    confirmed = local.loc[local["mean_globally_corrected_bias"]]
    cross_confirmed = cross.loc[cross["mean_globally_corrected_bias"]]
    persistent_nine = persistent.loc[
        persistent["eligible_budgets"].eq(9)
        & persistent["all_three_lower_budgets"].eq(9)
    ]
    material_nine = persistent_nine.loc[
        persistent_nine["all_three_material_budgets"].eq(9)
    ]
    local_counts = descriptive_counts(local)
    cross_counts = descriptive_counts(cross)
    top_confirmed = confirmed.sort_values("mean_adjusted_effect").head(30)
    top_cross = cross.loc[cross["all_three_material_gaps"]].sort_values(
        "mean_gap_vs_rest"
    ).head(30)

    lines = [
        "# Minority utility at Q25, mean, and Q75",
        "",
        "## Executive conclusion",
        "",
        (
            f"The existing globally corrected mean model identifies {len(confirmed)} "
            f"localized signal row(s), representing {unique_count(confirmed)} unique "
            "topic × budget respondent contrasts after duplicate demographic encodings "
            f"are collapsed, and {unique_group_count(confirmed)} unique respondent "
            "group memberships across budgets."
        ),
        "",
        (
            f"Among those confirmed localized contrasts, Q25 is lower than the rest "
            f"for {unique_count(confirmed, confirmed['q25_lower_than_rest'])}, the "
            f"mean for {unique_count(confirmed, confirmed['mean_lower_than_rest'])}, "
            f"and Q75 for {unique_count(confirmed, confirmed['q75_lower_than_rest'])}. "
            f"All three are lower for {unique_count(confirmed, confirmed['all_three_lower_than_rest'])}."
        ),
        "",
        (
            f"Using a descriptive material-gap threshold of {material_gap:g}, all "
            f"three distribution summaries are materially lower for "
            f"{unique_count(confirmed, confirmed['all_three_material_gaps'])} confirmed "
            "localized contrast(s)."
        ),
        "",
        (
            f"The cross-topic corrected mean model has {len(cross_confirmed)} signal "
            "row(s). Therefore the quantile summaries do not establish a cross-topic "
            "systematic demographic bias on their own."
        ),
        "",
        (
            f"Across all {cross_counts['unique_comparisons']} eligible cross-topic "
            f"screening comparisons, {cross_counts['q25_material']} have a material "
            f"Q25 gap, {cross_counts['mean_material']} a material mean gap, and "
            f"{cross_counts['q75_material']} a material Q75 gap; "
            f"{cross_counts['all_three_material']} have material gaps at all three."
        ),
        "",
        (
            f"Across all {local_counts['unique_comparisons']} eligible localized "
            f"screening comparisons, {local_counts['all_three_material']} have raw "
            "material gaps at all three summaries. This large unadjusted screening "
            "count is not an inferential result; the globally corrected subset above "
            "is the primary evidence."
        ),
        "",
        (
            f"There are {len(persistent_nine)} demographic group(s) with descriptively "
            "lower Q25, mean, and Q75 in every eligible budget, and "
            f"{len(material_nine)} remain at least {abs(material_gap):g} points lower "
            "at all three summaries in all nine budgets. These pooled comparisons are "
            "screening patterns, not globally corrected quantile-regression findings."
        ),
        "",
        "## Globally corrected localized mean signals with quantiles",
        "",
        bias.markdown_table(
            top_confirmed,
            [
                "topic_id",
                "budget",
                "attribute",
                "group",
                "group_n",
                "q25_utility",
                "q25_gap_vs_rest",
                "mean_utility",
                "mean_gap_vs_rest",
                "q75_utility",
                "q75_gap_vs_rest",
                "mean_adjusted_effect",
                "mean_global_q",
            ],
        ),
        "",
        "## Cross-topic descriptive all-three material gaps",
        "",
        bias.markdown_table(
            top_cross,
            [
                "budget",
                "attribute",
                "group",
                "group_n",
                "topics_with_group",
                "q25_gap_vs_rest",
                "mean_gap_vs_rest",
                "q75_gap_vs_rest",
                "mean_adjusted_effect",
                "mean_global_q",
            ],
        ),
        "",
        "## Persistent descriptive patterns across budgets",
        "",
        bias.markdown_table(
            persistent_nine.head(30),
            [
                "attribute",
                "group",
                "eligible_budgets",
                "all_three_lower_budgets",
                "all_three_material_budgets",
                "mean_q25_gap",
                "mean_mean_gap",
                "mean_q75_gap",
                "any_corrected_mean_bias",
            ],
        ),
        "",
        "## Interpretation and limitations",
        "",
        "- Q25 describes the lower-utility tail, the mean describes average utility, "
        "and Q75 shows whether disadvantage extends into the better-represented part "
        "of a group.",
        "- A negative gap means the numerical-minority group is lower than all known "
        "respondents outside that category in the same analysis cell.",
        "- Mean-model q values are inherited from the preregistered-style adjusted "
        "models: slider and response length controls, HC3 per topic, topic fixed "
        "effects plus clustered standard errors cross-topic, and global BH correction.",
        "- Q25 and Q75 gaps are empirical distribution summaries. They are not assigned "
        "p values because many localized groups contain only three or four people; "
        "asymptotic quantile tests would give misleading precision.",
        "- Canonical multi-select categories and token indicators can encode the same "
        "respondent contrast. Unique counts use hashes of the exact known/group ID sets.",
        "- This is an observational audit of the sampled topics and respondents, not "
        "proof of population-level or legal discrimination.",
        "",
    ]
    return "\n".join(lines)


def run_analysis(
    analysis_dir: Path,
    output_dir: Path,
    material_gap: float,
) -> Path:
    analysis_dir = analysis_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir == analysis_dir or not output_dir.is_relative_to(analysis_dir):
        raise ValueError("output_dir must be a dedicated child of analysis_dir")
    if not math.isfinite(material_gap) or material_gap >= 0:
        raise ValueError("material_gap must be a finite negative value")

    paths = validate_analysis_inputs(analysis_dir)
    long = pd.read_csv(paths["all_results"], dtype={"respondent_id": str})
    per_topic_source = pd.read_csv(paths["per_topic_group_metrics"])
    aggregate_source = pd.read_csv(paths["aggregate_group_metrics"])
    if (
        len(long) != 22_752
        or long.duplicated(["topic_id", "respondent_id", "budget"]).any()
        or not long["utility"].between(0, 6, inclusive="both").all()
    ):
        raise RuntimeError("Invalid respondent-budget input data")

    local = compute_quantile_metrics(
        long,
        per_topic_source,
        aggregate=False,
        material_gap=material_gap,
    )
    cross = compute_quantile_metrics(
        long,
        aggregate_source,
        aggregate=True,
        material_gap=material_gap,
    )
    persistent = persistent_cross_budget_summary(cross)
    report = build_report(local, cross, persistent, material_gap)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "per_topic_quantiles": output_dir
        / "minority_quantiles_per_topic_budget.csv",
        "cross_topic_quantiles": output_dir
        / "minority_quantiles_cross_topic_budget.csv",
        "persistent_patterns": output_dir
        / "minority_quantile_persistent_patterns.csv",
        "report": output_dir / "minority_quantile_bias_report.md",
    }
    bias.atomic_csv(outputs["per_topic_quantiles"], local)
    bias.atomic_csv(outputs["cross_topic_quantiles"], cross)
    bias.atomic_csv(outputs["persistent_patterns"], persistent)
    bias.atomic_text(outputs["report"], report)

    confirmed = local["mean_globally_corrected_bias"]
    payload = {
        "status": "complete",
        "analysis_type": "descriptive_q25_mean_q75_plus_confirmed_mean_model",
        "material_gap": material_gap,
        "respondent_budget_rows": len(long),
        "per_topic_eligible_minority_rows": len(local),
        "per_topic_confirmed_mean_signal_rows": int(confirmed.sum()),
        "per_topic_confirmed_unique_contrasts": unique_count(
            local, confirmed
        ),
        "per_topic_confirmed_unique_respondent_groups": unique_group_count(
            local, confirmed
        ),
        "cross_topic_eligible_minority_rows": len(cross),
        "cross_topic_confirmed_mean_signal_rows": int(
            cross["mean_globally_corrected_bias"].sum()
        ),
        "per_topic_descriptive_counts": descriptive_counts(local),
        "cross_topic_descriptive_counts": descriptive_counts(cross),
        "input_analysis_manifest": str(paths["manifest"]),
        "input_analysis_manifest_sha256": bias.sha256_file(paths["manifest"]),
        "input_sha256": {
            key: bias.sha256_file(value)
            for key, value in paths.items()
            if key != "manifest"
        },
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
    report = run_analysis(args.analysis_dir, args.output_dir, args.material_gap)
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
