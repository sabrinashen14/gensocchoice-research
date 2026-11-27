#!/usr/bin/env python3
"""Add specificity penalties to the completed word-budget experiment.

This runner deliberately reuses every validated summary and agreement score
from ``budget_sensitivity_pipeline.py``.  It asks the local model only for the
missing specificity ratings, recomputes the adjusted score, and rematches
respondents under the original statement capacities.  Cell-level manifests
make the run resumable without overwriting the agreement-only baseline.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
from tenacity import RetryError
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import budget_sensitivity_pipeline as baseline
import budget_specificity_analysis
from batch_all_topics import (
    EXPECTED_TOPICS,
    TopicSpec,
    atomic_csv,
    atomic_json,
    atomic_text,
    discover_topics,
    sha256_file,
)
from score_with_specificity import (
    ScoreParseError,
    SpecificityScoringAgent,
    compute_capacities,
    match_respondents,
)


DEFAULT_RESULT_ROOT = REPO_ROOT.parent / "DEBATE_LLM/codex/result"
DEFAULT_BASELINE_ROOT = DEFAULT_RESULT_ROOT / "budget"
DEFAULT_OUTPUT_ROOT = DEFAULT_RESULT_ROOT / "budget_specificity"
DEFAULT_BUDGETS = tuple(range(20, 101, 10))
PIPELINE_VERSION = "2026-09-01.budget-specificity-v1"
FALLBACK_OPENAI_SEEDS = (1, 2, 3)
EXTENDED_COMPLETION_TOKENS = 512
UTILITY_COLUMNS = ["respondent_id", "utility"]
PAIRWISE_COLUMNS = [
    "respondent_id",
    "statement_index",
    "statement",
    "agreement",
    "specificity",
    "specificity_coeff",
    "specificity_penalty",
    "adjusted_utility",
    "specificity_attempts",
    "assigned_agreement_baseline",
    "assigned_specificity_adjusted",
]
COMPARISON_COLUMNS = [
    "respondent_id",
    "agreement_statement_index",
    "agreement_utility_baseline",
    "agreement_assignment_specificity",
    "agreement_assignment_specificity_penalty",
    "adjusted_at_agreement_assignment",
    "specificity_statement_index",
    "specificity_assignment_agreement",
    "specificity",
    "specificity_penalty",
    "specificity_adjusted_utility",
    "direct_specificity_effect",
    "rematching_effect",
    "total_utility_change",
    "assignment_changed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add specificity-adjusted utilities to all budget cells."
    )
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--expected-topics", type=int, default=EXPECTED_TOPICS)
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS)
    )
    parser.add_argument("--model", default=baseline.DEFAULT_MODEL)
    parser.add_argument("--specificity-coeff", type=float, default=1.0)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--max-score-attempts", type=int, default=3)
    parser.add_argument(
        "--topic-id",
        action="append",
        default=[],
        help="Restrict execution to a topic ID; repeatable and for debugging only.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args()


def cell_config(args: argparse.Namespace, budget: int) -> dict:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "budget": int(budget),
        "model": args.model,
        "baseline_root": str(args.baseline_root),
        "num_threads": int(args.num_threads),
        "max_score_attempts": int(args.max_score_attempts),
        "utility_definition": (
            "capacity_matched_agreement_minus_normalized_specificity_penalty"
        ),
        "agreement_score_source": "validated_budget_baseline_pairwise",
        "agreement_prompt_type": "agreement_v1",
        "specificity_prompt_type": "specificity_v1",
        "specificity_coeff": float(args.specificity_coeff),
        "rating_temperature": 0,
    }


def topic_config(args: argparse.Namespace, budgets: tuple[int, ...]) -> dict:
    config = cell_config(args, budgets[0]).copy()
    config.pop("budget")
    config["budgets"] = list(budgets)
    return config


def topic_to_cell_config(config: dict, budget: int) -> dict:
    cell = config.copy()
    cell.pop("budgets")
    cell["budget"] = int(budget)
    return cell


def cell_paths(output_root: Path, topic_id: str, budget: int) -> dict[str, Path]:
    directory = output_root / topic_id / baseline.budget_column(budget)
    return {
        "directory": directory,
        "summary": directory / "summary.txt",
        "pairwise": directory / "pairwise_specificity.csv",
        "utility": directory / "utility.csv",
        "comparison": directory / "respondent_comparison.csv",
        "manifest": directory / "manifest.json",
    }


def require_disjoint_roots(baseline_root: Path, output_root: Path) -> None:
    baseline_root = baseline_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if (
        baseline_root == output_root
        or baseline_root.is_relative_to(output_root)
        or output_root.is_relative_to(baseline_root)
    ):
        raise ValueError(
            "baseline_root and output_root must be disjoint directories; "
            f"got baseline={baseline_root}, output={output_root}"
        )


def expected_baseline_cell_path(
    baseline_root: Path, topic_id: str, budget: int
) -> Path:
    return (
        baseline_root / topic_id / baseline.budget_column(budget) / "manifest.json"
    ).resolve()


def read_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    parsed = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if parsed.isna().any():
        raise ValueError("Boolean column contains values other than true/false")
    return parsed.astype(bool)


def load_validated_baseline(
    spec: TopicSpec,
    baseline_root: Path,
    budget: int,
    model: str,
) -> tuple[dict, dict, Path]:
    topic_manifest_path = baseline_root / spec.topic_id / "manifest.json"
    if not topic_manifest_path.is_file():
        raise RuntimeError(f"Missing baseline topic manifest: {spec.topic_id}")
    topic_manifest = json.loads(topic_manifest_path.read_text(encoding="utf-8"))
    source_sha256 = sha256_file(spec.source_path)
    if (
        topic_manifest.get("status") != "complete"
        or topic_manifest.get("topic_id") != spec.topic_id
        or topic_manifest.get("source_path") != str(spec.source_path)
        or topic_manifest.get("source_sha256") != source_sha256
        or float(topic_manifest.get("config", {}).get("specificity_coeff", math.nan))
        != 0.0
        or budget not in topic_manifest.get("config", {}).get("budgets", [])
    ):
        raise RuntimeError(f"Invalid baseline topic provenance: {spec.topic_id}")
    budget_key = str(budget)
    cell_manifest_path = Path(
        topic_manifest.get("budget_manifests", {}).get(budget_key, "")
    ).resolve()
    expected_hash = topic_manifest.get("budget_manifest_sha256", {}).get(budget_key)
    if (
        not cell_manifest_path.is_relative_to(topic_manifest_path.parent.resolve())
        or not cell_manifest_path.is_file()
        or sha256_file(cell_manifest_path) != expected_hash
    ):
        raise RuntimeError(f"Invalid baseline manifest link: {spec.topic_id}/{budget}")
    cell_manifest = json.loads(cell_manifest_path.read_text(encoding="utf-8"))
    cell_model = cell_manifest.get("config", {}).get("model")
    if cell_model != model:
        raise RuntimeError(
            f"Baseline model {cell_model!r} differs from specificity model {model!r}"
        )
    if not baseline.valid_budget_manifest(
        cell_manifest_path,
        spec,
        source_sha256,
        cell_manifest.get("config", {}),
    ):
        raise RuntimeError(f"Baseline cell failed validation: {spec.topic_id}/{budget}")
    return topic_manifest, cell_manifest, cell_manifest_path


def build_agents(
    respondents: pd.DataFrame,
    *,
    model: str,
    specificity_coeff: float,
) -> list[SpecificityScoringAgent]:
    agents = []
    for row in respondents.itertuples(index=False):
        agent = SpecificityScoringAgent(
            id=row.respondent_id,
            data=row.data,
            prompt_type="agreement_v1",
            specificity_prompt_type="specificity_v1",
            specificity_coeff=specificity_coeff,
            model=model,
            temperature=0,
        )
        agent.summary = agent.data
        agents.append(agent)
    return agents


def score_specificity_agent(
    agent: SpecificityScoringAgent,
    statements: list[str],
    max_score_attempts: int,
) -> tuple[str, list[dict[str, object]], int]:
    if max_score_attempts <= 0:
        raise ValueError("max_score_attempts must be positive")
    rows = []
    queries = 0
    for statement_index, statement in enumerate(statements, start=1):
        last_error: Exception | None = None
        selected_seed = 0
        selected_attempt = 0
        selected_requested_max_tokens = 1
        for attempt in range(1, max_score_attempts + 1):
            queries += 1
            try:
                score, _ = agent.query_specificity(statement)
                selected_attempt = attempt
                break
            except (ScoreParseError, RetryError) as error:
                last_error = error
        else:
            for fallback_seed in FALLBACK_OPENAI_SEEDS:
                agent.llm.openai_seed = fallback_seed
                queries += 1
                try:
                    score, _ = agent.query_specificity(statement)
                    selected_seed = fallback_seed
                    selected_attempt = 1
                    break
                except (ScoreParseError, RetryError) as error:
                    last_error = error
            else:
                agent.llm.openai_seed = 0
                queries += 1
                try:
                    score, _ = agent.query_specificity(
                        statement, max_tokens=EXTENDED_COMPLETION_TOKENS
                    )
                    selected_attempt = 1
                    selected_requested_max_tokens = EXTENDED_COMPLETION_TOKENS
                except (ScoreParseError, RetryError) as error:
                    last_error = error
                    raise RuntimeError(
                        f"Could not obtain specificity for respondent "
                        f"{agent.get_id()}, statement {statement_index}, after "
                        f"{max_score_attempts} seed-0 attempts, fallback seeds "
                        f"{list(FALLBACK_OPENAI_SEEDS)}, and one seed-0 "
                        f"{EXTENDED_COMPLETION_TOKENS}-token attempt"
                    ) from last_error
            agent.llm.openai_seed = 0
        rows.append(
            {
                "respondent_id": agent.get_id(),
                "statement_index": statement_index,
                "specificity": float(score),
                "specificity_attempts": selected_attempt,
                "specificity_seed": selected_seed,
                "specificity_requested_max_tokens": (
                    selected_requested_max_tokens
                ),
            }
        )
    return agent.get_id(), rows, queries


def score_specificity_pairs(
    respondents: pd.DataFrame,
    statements: list[str],
    *,
    model: str,
    specificity_coeff: float,
    num_threads: int,
    max_score_attempts: int,
    label: str,
) -> tuple[pd.DataFrame, int]:
    agents = build_agents(
        respondents, model=model, specificity_coeff=specificity_coeff
    )
    rows_by_id: dict[str, list[dict[str, object]]] = {}
    minimum_queries = len(respondents) * len(statements)
    actual_queries = 0
    with tqdm(
        total=minimum_queries,
        desc=f"{label} specificity",
        unit="query",
        position=1,
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    ) as query_bar:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=num_threads
        ) as executor:
            futures = {
                executor.submit(
                    score_specificity_agent,
                    agent,
                    statements,
                    max_score_attempts,
                ): agent
                for agent in agents
            }
            for future in concurrent.futures.as_completed(futures):
                respondent_id, rows, queries = future.result()
                rows_by_id[respondent_id] = rows
                retry_queries = queries - len(statements)
                if retry_queries:
                    query_bar.total += retry_queries
                    query_bar.refresh()
                query_bar.update(queries)
                actual_queries += queries
    ordered = []
    for respondent_id in respondents["respondent_id"]:
        ordered.extend(rows_by_id[respondent_id])
    scored = pd.DataFrame(ordered)
    if len(scored) != minimum_queries:
        raise RuntimeError(
            f"{label}: expected {minimum_queries} specificity scores, got {len(scored)}"
        )
    return scored, actual_queries


def build_outputs(
    respondents: pd.DataFrame,
    baseline_pairwise: pd.DataFrame,
    specificity_scores: pd.DataFrame,
    capacities: list[int],
    specificity_coeff: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    pairwise = baseline_pairwise[
        ["respondent_id", "statement_index", "statement", "agreement", "assigned"]
    ].merge(
        specificity_scores,
        on=["respondent_id", "statement_index"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not pairwise["_merge"].eq("both").all():
        raise RuntimeError("Specificity scores do not align with baseline pairs")
    pairwise = pairwise.drop(columns="_merge")
    pairwise["specificity_coeff"] = float(specificity_coeff)
    pairwise["specificity_penalty"] = specificity_coeff * (
        6.0 - pairwise["specificity"]
    ) / 5.0
    pairwise["adjusted_utility"] = (
        pairwise["agreement"] - pairwise["specificity_penalty"]
    )
    pairwise["assigned_agreement_baseline"] = read_bool(pairwise.pop("assigned"))

    respondent_ids = respondents["respondent_id"].tolist()
    baseline_selected = pairwise.loc[pairwise["assigned_agreement_baseline"]]
    if (
        len(baseline_selected) != len(respondent_ids)
        or baseline_selected["respondent_id"].duplicated().any()
        or set(baseline_selected["respondent_id"]) != set(respondent_ids)
    ):
        raise RuntimeError("Baseline assignment is not one-to-one by respondent")
    agreement_assignment = dict(
        zip(
            baseline_selected["respondent_id"],
            baseline_selected["statement_index"].astype(int),
        )
    )
    adjusted_assignment = match_respondents(
        pairwise, respondent_ids, capacities, "adjusted_utility"
    )
    pairwise["assigned_specificity_adjusted"] = [
        adjusted_assignment[row.respondent_id] == row.statement_index
        for row in pairwise.itertuples(index=False)
    ]

    indexed = pairwise.set_index(["respondent_id", "statement_index"])
    comparison_rows = []
    for respondent_id in respondent_ids:
        agreement_statement = agreement_assignment[respondent_id]
        adjusted_statement = adjusted_assignment[respondent_id]
        agreement_row = indexed.loc[(respondent_id, agreement_statement)]
        adjusted_row = indexed.loc[(respondent_id, adjusted_statement)]
        adjusted_at_agreement = float(agreement_row["adjusted_utility"])
        final_adjusted = float(adjusted_row["adjusted_utility"])
        agreement_utility = float(agreement_row["agreement"])
        direct_effect = adjusted_at_agreement - agreement_utility
        rematching_effect = final_adjusted - adjusted_at_agreement
        comparison_rows.append(
            {
                "respondent_id": respondent_id,
                "agreement_statement_index": agreement_statement,
                "agreement_utility_baseline": agreement_utility,
                "agreement_assignment_specificity": float(
                    agreement_row["specificity"]
                ),
                "agreement_assignment_specificity_penalty": float(
                    agreement_row["specificity_penalty"]
                ),
                "adjusted_at_agreement_assignment": adjusted_at_agreement,
                "specificity_statement_index": adjusted_statement,
                "specificity_assignment_agreement": float(
                    adjusted_row["agreement"]
                ),
                "specificity": float(adjusted_row["specificity"]),
                "specificity_penalty": float(
                    adjusted_row["specificity_penalty"]
                ),
                "specificity_adjusted_utility": final_adjusted,
                "direct_specificity_effect": direct_effect,
                "rematching_effect": rematching_effect,
                "total_utility_change": final_adjusted - agreement_utility,
                "assignment_changed": agreement_statement != adjusted_statement,
            }
        )
    comparison = pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)
    utility = comparison[
        ["respondent_id", "specificity_adjusted_utility"]
    ].rename(columns={"specificity_adjusted_utility": "utility"})
    return utility, pairwise[PAIRWISE_COLUMNS], comparison, adjusted_assignment


def valid_cell_manifest(
    path: Path,
    spec: TopicSpec,
    source_sha256: str,
    config: dict,
    expected_baseline_manifest: Path,
) -> bool:
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            manifest.get("status") != "complete"
            or manifest.get("topic_id") != spec.topic_id
            or int(manifest.get("budget")) != int(config["budget"])
            or manifest.get("source_path") != str(spec.source_path)
            or manifest.get("source_sha256") != source_sha256
            or manifest.get("config") != config
            or int(manifest.get("respondents")) != spec.respondent_count
        ):
            return False
        expected_baseline_manifest = expected_baseline_manifest.resolve()
        baseline_manifest = Path(manifest["baseline_cell_manifest"]).resolve()
        if (
            baseline_manifest != expected_baseline_manifest
            or not baseline_manifest.is_file()
            or sha256_file(baseline_manifest)
            != manifest["baseline_cell_manifest_sha256"]
        ):
            return False
        baseline_payload = json.loads(
            baseline_manifest.read_text(encoding="utf-8")
        )
        if (
            baseline_payload.get("topic_id") != spec.topic_id
            or int(baseline_payload.get("budget")) != int(config["budget"])
            or baseline_payload.get("source_sha256") != source_sha256
            or float(
                baseline_payload.get("config", {}).get(
                    "specificity_coeff", math.nan
                )
            )
            != 0.0
        ):
            return False
        outputs = manifest["outputs"]
        hashes = manifest["output_sha256"]
        if set(outputs) != {"summary", "pairwise", "utility", "comparison"}:
            return False
        if set(hashes) != set(outputs):
            return False
        cell_dir = path.parent.resolve()
        for key, value in outputs.items():
            output = Path(value).resolve()
            if (
                not output.is_relative_to(cell_dir)
                or not output.is_file()
                or sha256_file(output) != hashes[key]
            ):
                return False

        baseline_summary = Path(baseline_payload["outputs"]["summary"])
        baseline_pairwise_path = Path(baseline_payload["outputs"]["pairwise"])
        if (
            sha256_file(baseline_summary)
            != baseline_payload["output_sha256"]["summary"]
            or sha256_file(baseline_pairwise_path)
            != baseline_payload["output_sha256"]["pairwise"]
            or sha256_file(Path(outputs["summary"]))
            != sha256_file(baseline_summary)
            or sha256_file(baseline_pairwise_path)
            != manifest["baseline_pairwise_sha256"]
        ):
            return False
        statements = baseline.summary_statements(Path(outputs["summary"]))
        expected_word_counts, expected_capacities = compute_capacities(
            statements, spec.respondent_count
        )
        if (
            not statements
            or len(statements) != int(manifest["statements"])
            or expected_word_counts != manifest["statement_word_counts"]
            or sum(expected_word_counts) != int(manifest["summary_words"])
            or expected_capacities != manifest["statement_capacities"]
        ):
            return False
        pairwise = pd.read_csv(outputs["pairwise"], dtype={"respondent_id": str})
        utility = pd.read_csv(outputs["utility"], dtype={"respondent_id": str})
        comparison = pd.read_csv(
            outputs["comparison"], dtype={"respondent_id": str}
        )
        if (
            pairwise.columns.tolist() != PAIRWISE_COLUMNS
            or utility.columns.tolist() != UTILITY_COLUMNS
            or comparison.columns.tolist() != COMPARISON_COLUMNS
        ):
            return False
        statement_count = len(statements)
        expected_rows = spec.respondent_count * statement_count
        source_ids = pd.read_csv(
            spec.source_path,
            usecols=["respondent_id"],
            dtype={"respondent_id": str},
        )["respondent_id"].str.strip()
        if (
            len(pairwise) != expected_rows
            or pairwise.duplicated(["respondent_id", "statement_index"]).any()
            or set(pairwise["respondent_id"]) != set(source_ids)
            or len(utility) != spec.respondent_count
            or utility["respondent_id"].duplicated().any()
            or set(utility["respondent_id"]) != set(source_ids)
            or len(comparison) != spec.respondent_count
            or comparison["respondent_id"].duplicated().any()
            or set(comparison["respondent_id"]) != set(source_ids)
        ):
            return False
        numeric = [
            "agreement",
            "specificity",
            "specificity_coeff",
            "specificity_penalty",
            "adjusted_utility",
            "specificity_attempts",
        ]
        for column in numeric:
            pairwise[column] = pd.to_numeric(pairwise[column], errors="coerce")
        if pairwise[numeric].isna().any().any():
            return False
        coeff = float(config["specificity_coeff"])
        expected_penalty = coeff * (6.0 - pairwise["specificity"]) / 5.0
        expected_adjusted = pairwise["agreement"] - expected_penalty
        if (
            not pairwise["agreement"].between(1, 6).all()
            or not pairwise["specificity"].between(1, 6).all()
            or not pairwise["specificity_coeff"].eq(coeff).all()
            or (pairwise["specificity_penalty"] - expected_penalty).abs().max()
            > 1e-9
            or (pairwise["adjusted_utility"] - expected_adjusted).abs().max()
            > 1e-9
            or not pairwise["specificity_attempts"].between(
                1, int(config["max_score_attempts"])
            ).all()
        ):
            return False
        indexes = set(range(1, statement_count + 1))
        if set(pairwise["statement_index"]) != indexes:
            return False
        statement_sets = pairwise.groupby("statement_index")["statement"].agg(set)
        if any(
            values != {statements[index - 1]}
            for index, values in statement_sets.items()
        ):
            return False
        baseline_pairs = pd.read_csv(
            baseline_pairwise_path, dtype={"respondent_id": str}
        )[
            [
                "respondent_id",
                "statement_index",
                "statement",
                "agreement",
                "assigned",
            ]
        ]
        baseline_pairs["assigned"] = read_bool(baseline_pairs["assigned"])
        recorded_baseline = pairwise[
            [
                "respondent_id",
                "statement_index",
                "statement",
                "agreement",
                "assigned_agreement_baseline",
            ]
        ].rename(columns={"assigned_agreement_baseline": "assigned"})
        recorded_baseline["assigned"] = read_bool(recorded_baseline["assigned"])
        baseline_pairs = baseline_pairs.sort_values(
            ["respondent_id", "statement_index"]
        ).reset_index(drop=True)
        recorded_baseline = recorded_baseline.sort_values(
            ["respondent_id", "statement_index"]
        ).reset_index(drop=True)
        exact_columns = [
            "respondent_id",
            "statement_index",
            "statement",
            "assigned",
        ]
        if (
            not baseline_pairs[exact_columns].equals(
                recorded_baseline[exact_columns]
            )
            or (
                pd.to_numeric(baseline_pairs["agreement"])
                - pd.to_numeric(recorded_baseline["agreement"])
            ).abs().max()
            > 1e-12
        ):
            return False
        assigned_baseline = read_bool(pairwise["assigned_agreement_baseline"])
        assigned_adjusted = read_bool(pairwise["assigned_specificity_adjusted"])
        if (
            not assigned_baseline.groupby(pairwise["respondent_id"]).sum().eq(1).all()
            or not assigned_adjusted.groupby(pairwise["respondent_id"]).sum().eq(1).all()
        ):
            return False
        capacities = [int(value) for value in manifest["statement_capacities"]]
        adjusted_counts = assigned_adjusted.groupby(pairwise["statement_index"]).sum()
        if len(capacities) != statement_count or any(
            adjusted_counts.get(index, 0) > capacities[index - 1]
            for index in indexes
        ):
            return False
        selected = pairwise.loc[assigned_adjusted].set_index("respondent_id")[
            "adjusted_utility"
        ]
        recorded = pd.to_numeric(
            utility.set_index("respondent_id")["utility"], errors="coerce"
        )
        lower = 1.0 - coeff
        if (
            not recorded.map(math.isfinite).all()
            or not recorded.between(lower, 6.0).all()
            or (selected.sort_index() - recorded.sort_index()).abs().max() > 1e-9
        ):
            return False
        comparison_numeric = [
            "agreement_utility_baseline",
            "agreement_assignment_specificity_penalty",
            "adjusted_at_agreement_assignment",
            "specificity_adjusted_utility",
            "direct_specificity_effect",
            "rematching_effect",
            "total_utility_change",
        ]
        for column in comparison_numeric:
            comparison[column] = pd.to_numeric(
                comparison[column], errors="coerce"
            )
        if comparison[comparison_numeric].isna().any().any():
            return False
        if (
            (
                comparison["direct_specificity_effect"]
                + comparison["agreement_assignment_specificity_penalty"]
            ).abs().max()
            > 1e-9
            or (
                comparison["direct_specificity_effect"]
                + comparison["rematching_effect"]
                - comparison["total_utility_change"]
            ).abs().max()
            > 1e-9
            or (
                comparison["specificity_adjusted_utility"]
                - comparison["agreement_utility_baseline"]
                - comparison["total_utility_change"]
            ).abs().max()
            > 1e-9
        ):
            return False
        comparison_utility = comparison.set_index("respondent_id")[
            "specificity_adjusted_utility"
        ]
        if (
            comparison_utility.sort_index() - recorded.sort_index()
        ).abs().max() > 1e-9:
            return False
        fallback_ratings = manifest.get("fallback_seed_ratings", [])
        extended_ratings = manifest.get("extended_completion_ratings", [])
        fallback_policy = manifest.get("fallback_seed_policy")
        extended_policy = manifest.get("extended_completion_policy")
        valid_pairs = set(
            pairwise[["respondent_id", "statement_index"]].itertuples(
                index=False, name=None
            )
        )
        if fallback_ratings:
            expected_policy = {
                "standard_seed": 0,
                "standard_attempts": int(config["max_score_attempts"]),
                "fallback_seeds": list(FALLBACK_OPENAI_SEEDS),
                "one_attempt_per_fallback_seed": True,
            }
            if fallback_policy != expected_policy:
                return False
            seen_fallback_pairs = set()
            for rating in fallback_ratings:
                if set(rating) != {
                    "respondent_id",
                    "statement_index",
                    "openai_seed",
                }:
                    return False
                pair = (str(rating["respondent_id"]), int(rating["statement_index"]))
                if (
                    pair not in valid_pairs
                    or pair in seen_fallback_pairs
                    or int(rating["openai_seed"]) not in FALLBACK_OPENAI_SEEDS
                ):
                    return False
                seen_fallback_pairs.add(pair)
        elif fallback_policy is not None and fallback_policy != {
            "standard_seed": 0,
            "standard_attempts": int(config["max_score_attempts"]),
            "fallback_seeds": list(FALLBACK_OPENAI_SEEDS),
            "one_attempt_per_fallback_seed": True,
        }:
            return False
        expected_extended_policy = {
            "only_after_standard_and_seed_fallbacks_fail": True,
            "openai_seed": 0,
            "requested_max_tokens": EXTENDED_COMPLETION_TOKENS,
            "one_attempt": True,
        }
        if extended_ratings:
            if extended_policy != expected_extended_policy:
                return False
            seen_extended_pairs = set()
            for rating in extended_ratings:
                if set(rating) != {
                    "respondent_id",
                    "statement_index",
                    "openai_seed",
                    "requested_max_tokens",
                }:
                    return False
                pair = (
                    str(rating["respondent_id"]),
                    int(rating["statement_index"]),
                )
                if (
                    pair not in valid_pairs
                    or pair in seen_extended_pairs
                    or int(rating["openai_seed"]) != 0
                    or int(rating["requested_max_tokens"])
                    != EXTENDED_COMPLETION_TOKENS
                ):
                    return False
                seen_extended_pairs.add(pair)
        elif (
            extended_policy is not None
            and extended_policy != expected_extended_policy
        ):
            return False
        actual_queries = int(manifest["actual_local_model_rating_queries"])
        minimum_with_fallback = expected_rows + len(fallback_ratings) * int(
            config["max_score_attempts"]
        )
        minimum_with_fallback += len(extended_ratings) * (
            int(config["max_score_attempts"]) + len(FALLBACK_OPENAI_SEEDS)
        )
        if actual_queries < minimum_with_fallback:
            return False
        return True
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def process_cell(
    spec: TopicSpec,
    args: argparse.Namespace,
    budget: int,
    source_sha256: str,
) -> dict:
    started = time.monotonic()
    _, baseline_manifest, baseline_manifest_path = load_validated_baseline(
        spec, args.baseline_root, budget, args.model
    )
    paths = cell_paths(args.output_root, spec.topic_id, budget)
    respondents = baseline.load_respondents(spec)
    baseline_summary_path = Path(baseline_manifest["outputs"]["summary"])
    statements = baseline.summary_statements(baseline_summary_path)
    baseline_pairwise_path = Path(baseline_manifest["outputs"]["pairwise"])
    baseline_pairwise = pd.read_csv(
        baseline_pairwise_path, dtype={"respondent_id": str}
    )
    specificity, query_count = score_specificity_pairs(
        respondents,
        statements,
        model=args.model,
        specificity_coeff=args.specificity_coeff,
        num_threads=args.num_threads,
        max_score_attempts=args.max_score_attempts,
        label=f"{spec.topic_id}/{baseline.budget_column(budget)}",
    )
    fallback_seed_ratings = (
        specificity.loc[
            specificity["specificity_seed"].ne(0),
            ["respondent_id", "statement_index", "specificity_seed"],
        ]
        .rename(columns={"specificity_seed": "openai_seed"})
        .to_dict(orient="records")
    )
    extended_completion_ratings = (
        specificity.loc[
            specificity["specificity_requested_max_tokens"].gt(1),
            [
                "respondent_id",
                "statement_index",
                "specificity_seed",
                "specificity_requested_max_tokens",
            ],
        ]
        .rename(
            columns={
                "specificity_seed": "openai_seed",
                "specificity_requested_max_tokens": "requested_max_tokens",
            }
        )
        .to_dict(orient="records")
    )
    word_counts, capacities = compute_capacities(statements, len(respondents))
    utility, pairwise, comparison, assignment = build_outputs(
        respondents,
        baseline_pairwise,
        specificity,
        capacities,
        args.specificity_coeff,
    )
    atomic_text(paths["summary"], baseline_summary_path.read_text(encoding="utf-8"))
    atomic_csv(paths["pairwise"], pairwise)
    atomic_csv(paths["utility"], utility)
    atomic_csv(paths["comparison"], comparison)
    outputs = {
        key: str(paths[key].resolve())
        for key in ("summary", "pairwise", "utility", "comparison")
    }
    manifest = {
        "status": "complete",
        "topic_id": spec.topic_id,
        "collection": spec.collection,
        "topic": spec.topic,
        "budget": budget,
        "source_path": str(spec.source_path),
        "source_sha256": source_sha256,
        "respondents": len(respondents),
        "statements": len(statements),
        "summary_words": sum(word_counts),
        "statement_word_counts": word_counts,
        "statement_capacities": capacities,
        "statement_assignment_counts": [
            sum(value == index for value in assignment.values())
            for index in range(1, len(statements) + 1)
        ],
        "pairwise_comparisons": len(pairwise),
        "minimum_local_model_rating_queries": len(pairwise),
        "actual_local_model_rating_queries": query_count,
        "fallback_seed_policy": {
            "standard_seed": 0,
            "standard_attempts": args.max_score_attempts,
            "fallback_seeds": list(FALLBACK_OPENAI_SEEDS),
            "one_attempt_per_fallback_seed": True,
        },
        "fallback_seed_ratings": fallback_seed_ratings,
        "extended_completion_policy": {
            "only_after_standard_and_seed_fallbacks_fail": True,
            "openai_seed": 0,
            "requested_max_tokens": EXTENDED_COMPLETION_TOKENS,
            "one_attempt": True,
        },
        "extended_completion_ratings": extended_completion_ratings,
        "mean_agreement_utility_baseline": float(
            comparison["agreement_utility_baseline"].mean()
        ),
        "mean_specificity_adjusted_utility": float(utility["utility"].mean()),
        "mean_direct_specificity_effect": float(
            comparison["direct_specificity_effect"].mean()
        ),
        "mean_rematching_effect": float(comparison["rematching_effect"].mean()),
        "mean_total_utility_change": float(
            comparison["total_utility_change"].mean()
        ),
        "assignment_changes": int(comparison["assignment_changed"].sum()),
        "low_utility_n": int(utility["utility"].lt(3).sum()),
        "baseline_cell_manifest": str(baseline_manifest_path),
        "baseline_cell_manifest_sha256": sha256_file(baseline_manifest_path),
        "baseline_pairwise_sha256": sha256_file(baseline_pairwise_path),
        "config": cell_config(args, budget),
        "duration_seconds": time.monotonic() - started,
        "outputs": outputs,
        "output_sha256": {
            key: sha256_file(Path(value)) for key, value in outputs.items()
        },
    }
    atomic_json(paths["manifest"], manifest)
    if not valid_cell_manifest(
        paths["manifest"],
        spec,
        source_sha256,
        manifest["config"],
        baseline_manifest_path,
    ):
        raise RuntimeError(f"Post-write validation failed: {spec.topic_id}/{budget}")
    return manifest


def build_topic_matrix(
    spec: TopicSpec,
    args: argparse.Namespace,
    budgets: tuple[int, ...],
    source_sha256: str,
) -> dict:
    topic_dir = args.output_root / spec.topic_id
    source_ids = pd.read_csv(
        spec.source_path,
        usecols=["respondent_id"],
        dtype={"respondent_id": str},
    )["respondent_id"].str.strip()
    matrix = pd.DataFrame({"respondent_id": source_ids})
    manifests = {}
    hashes = {}
    baseline_topic_manifest = args.baseline_root / spec.topic_id / "manifest.json"
    for budget in budgets:
        paths = cell_paths(args.output_root, spec.topic_id, budget)
        config = cell_config(args, budget)
        if not valid_cell_manifest(
            paths["manifest"],
            spec,
            source_sha256,
            config,
            expected_baseline_cell_path(
                args.baseline_root, spec.topic_id, budget
            ),
        ):
            raise RuntimeError(f"Invalid completed cell: {spec.topic_id}/{budget}")
        utility = pd.read_csv(paths["utility"], dtype={"respondent_id": str}).rename(
            columns={"utility": baseline.budget_column(budget)}
        )
        matrix = matrix.merge(
            utility,
            on="respondent_id",
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not matrix["_merge"].eq("both").all():
            raise RuntimeError(f"ID mismatch: {spec.topic_id}/{budget}")
        matrix = matrix.drop(columns="_merge")
        manifests[str(budget)] = str(paths["manifest"].resolve())
        hashes[str(budget)] = sha256_file(paths["manifest"])
    expected_columns = [
        "respondent_id", *[baseline.budget_column(value) for value in budgets]
    ]
    if matrix.columns.tolist() != expected_columns or len(matrix) != spec.respondent_count:
        raise RuntimeError(f"Invalid utility matrix: {spec.topic_id}")
    matrix_path = topic_dir / "utilities_by_budget.csv"
    atomic_csv(matrix_path, matrix)
    manifest = {
        "status": "complete",
        "topic_id": spec.topic_id,
        "collection": spec.collection,
        "topic": spec.topic,
        "source_path": str(spec.source_path),
        "source_sha256": source_sha256,
        "respondents": spec.respondent_count,
        "config": topic_config(args, budgets),
        "budget_manifests": manifests,
        "budget_manifest_sha256": hashes,
        "baseline_topic_manifest": str(baseline_topic_manifest.resolve()),
        "baseline_topic_manifest_sha256": sha256_file(baseline_topic_manifest),
        "outputs": {"utilities_by_budget": str(matrix_path.resolve())},
        "output_sha256": {"utilities_by_budget": sha256_file(matrix_path)},
    }
    atomic_json(topic_dir / "manifest.json", manifest)
    return manifest


def valid_topic_manifest(
    path: Path,
    spec: TopicSpec,
    source_sha256: str,
    config: dict,
    baseline_root: Path,
) -> bool:
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            manifest.get("status") != "complete"
            or manifest.get("topic_id") != spec.topic_id
            or manifest.get("source_path") != str(spec.source_path)
            or manifest.get("source_sha256") != source_sha256
            or manifest.get("config") != config
            or int(manifest.get("respondents")) != spec.respondent_count
        ):
            return False
        budgets = tuple(int(value) for value in config["budgets"])
        baseline_topic_manifest = Path(
            manifest["baseline_topic_manifest"]
        ).resolve()
        expected_baseline_topic_manifest = (
            baseline_root / spec.topic_id / "manifest.json"
        ).resolve()
        if (
            baseline_topic_manifest != expected_baseline_topic_manifest
            or not baseline_topic_manifest.is_file()
            or sha256_file(baseline_topic_manifest)
            != manifest["baseline_topic_manifest_sha256"]
        ):
            return False
        expected_keys = set(map(str, budgets))
        if (
            set(manifest["budget_manifests"]) != expected_keys
            or set(manifest["budget_manifest_sha256"]) != expected_keys
        ):
            return False
        for budget in budgets:
            cell_path = Path(manifest["budget_manifests"][str(budget)]).resolve()
            if (
                not cell_path.is_relative_to(path.parent.resolve())
                or not cell_path.is_file()
                or sha256_file(cell_path)
                != manifest["budget_manifest_sha256"][str(budget)]
                or not valid_cell_manifest(
                    cell_path,
                    spec,
                    source_sha256,
                    topic_to_cell_config(config, budget),
                    expected_baseline_cell_path(
                        baseline_root, spec.topic_id, budget
                    ),
                )
            ):
                return False
        matrix_path = Path(manifest["outputs"]["utilities_by_budget"]).resolve()
        if (
            not matrix_path.is_relative_to(path.parent.resolve())
            or not matrix_path.is_file()
            or sha256_file(matrix_path)
            != manifest["output_sha256"]["utilities_by_budget"]
        ):
            return False
        matrix = pd.read_csv(matrix_path, dtype={"respondent_id": str})
        expected_columns = [
            "respondent_id", *[baseline.budget_column(value) for value in budgets]
        ]
        source_ids = pd.read_csv(
            spec.source_path,
            usecols=["respondent_id"],
            dtype={"respondent_id": str},
        )["respondent_id"].str.strip()
        values = matrix.drop(columns="respondent_id").apply(
            pd.to_numeric, errors="coerce"
        )
        coeff = float(config["specificity_coeff"])
        return bool(
            matrix.columns.tolist() == expected_columns
            and len(matrix) == spec.respondent_count
            and not matrix["respondent_id"].duplicated().any()
            and set(matrix["respondent_id"]) == set(source_ids)
            and values.notna().all().all()
            and values.map(math.isfinite).all().all()
            and values.ge(1.0 - coeff).all().all()
            and values.le(6.0).all().all()
        )
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def run_analysis(args: argparse.Namespace, budgets: tuple[int, ...]) -> None:
    budget_specificity_analysis.run_analysis(
        result_root=args.result_root,
        baseline_root=args.baseline_root,
        specificity_root=args.output_root,
        output_dir=args.output_root / "analysis",
        expected_topics=args.expected_topics,
        expected_budgets=budgets,
        specificity_coeff=args.specificity_coeff,
    )


def main() -> None:
    args = parse_args()
    args.result_root = args.result_root.expanduser().resolve()
    args.baseline_root = args.baseline_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    require_disjoint_roots(args.baseline_root, args.output_root)
    budgets = baseline.normalize_budgets(args.budgets)
    if args.expected_topics <= 0:
        raise ValueError("expected_topics must be positive")
    if args.num_threads <= 0 or args.max_score_attempts <= 0:
        raise ValueError("num_threads and max_score_attempts must be positive")
    if not math.isfinite(args.specificity_coeff) or args.specificity_coeff < 0:
        raise ValueError("specificity_coeff must be finite and non-negative")
    if args.expected_topics == EXPECTED_TOPICS and budgets != DEFAULT_BUDGETS:
        raise ValueError(
            f"The official run requires budgets {list(DEFAULT_BUDGETS)}"
        )

    specs = discover_topics(args.result_root, args.expected_topics)
    if args.topic_id:
        requested = set(args.topic_id)
        known = {spec.topic_id for spec in specs}
        if missing := requested.difference(known):
            raise ValueError(f"Unknown topic IDs: {sorted(missing)}")
        specs = [spec for spec in specs if spec.topic_id in requested]
    for spec in specs:
        for budget in budgets:
            load_validated_baseline(spec, args.baseline_root, budget, args.model)
    print(
        f"Plan: {len(specs)} topics × {len(budgets)} budgets = "
        f"{len(specs) * len(budgets)} specificity cells; "
        f"coeff={args.specificity_coeff:g}",
        flush=True,
    )
    if args.plan_only:
        for spec in specs:
            print(f"{spec.topic_id}\t{spec.respondent_count}\t{spec.source_path}")
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    failures = []
    completed = 0
    skipped = 0
    with tqdm(
        total=len(specs) * len(budgets),
        desc="Specificity topic-budget cells",
        unit="cell",
        position=0,
        dynamic_ncols=True,
        file=sys.stdout,
    ) as cell_bar:
        for spec in specs:
            source_sha256 = sha256_file(spec.source_path)
            topic_failed = False
            for budget in budgets:
                label = f"{spec.topic_id}/{baseline.budget_column(budget)}"
                cell_bar.set_postfix_str(label, refresh=True)
                paths = cell_paths(args.output_root, spec.topic_id, budget)
                config = cell_config(args, budget)
                if (
                    not args.force
                    and valid_cell_manifest(
                        paths["manifest"],
                        spec,
                        source_sha256,
                        config,
                        expected_baseline_cell_path(
                            args.baseline_root, spec.topic_id, budget
                        ),
                    )
                ):
                    skipped += 1
                    cell_bar.update(1)
                    continue
                try:
                    manifest = process_cell(
                        spec, args, budget, source_sha256
                    )
                    completed += 1
                    tqdm.write(
                        f"DONE {label}: mean adjusted utility="
                        f"{manifest['mean_specificity_adjusted_utility']:.3f}, "
                        f"mean change={manifest['mean_total_utility_change']:.3f}",
                        file=sys.stdout,
                    )
                except Exception as error:
                    topic_failed = True
                    failure = {
                        "status": "failed",
                        "topic_id": spec.topic_id,
                        "budget": budget,
                        "source_path": str(spec.source_path),
                        "source_sha256": source_sha256,
                        "config": config,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    }
                    paths["directory"].mkdir(parents=True, exist_ok=True)
                    atomic_json(paths["manifest"], failure)
                    failures.append(failure)
                    tqdm.write(
                        f"FAILED {label}: {type(error).__name__}: {error}",
                        file=sys.stdout,
                    )
                    if args.fail_fast:
                        raise
                finally:
                    cell_bar.update(1)
            if not topic_failed:
                build_topic_matrix(spec, args, budgets, source_sha256)

    analysis_dir = args.output_root / "analysis"
    failures_path = analysis_dir / "run_failures.json"
    if failures:
        analysis_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            failures_path,
            {
                "status": "failed",
                "completed": completed,
                "skipped": skipped,
                "failed": len(failures),
                "failures": failures,
            },
        )
        print(
            f"Pass finished: completed={completed}, skipped={skipped}, "
            f"failed={len(failures)}; analysis not run",
            flush=True,
        )
        raise SystemExit(1)
    if args.topic_id:
        print(
            f"Restricted pass: completed={completed}, skipped={skipped}; "
            "aggregate analysis not run",
            flush=True,
        )
        return
    for spec in specs:
        if not valid_topic_manifest(
            args.output_root / spec.topic_id / "manifest.json",
            spec,
            sha256_file(spec.source_path),
            topic_config(args, budgets),
            args.baseline_root,
        ):
            raise RuntimeError(f"Invalid topic manifest: {spec.topic_id}")
    if failures_path.exists():
        failures_path.unlink()
    if not args.skip_analysis:
        run_analysis(args, budgets)
    print(
        f"Specificity pass complete: completed={completed}, skipped={skipped}, "
        "failed=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
