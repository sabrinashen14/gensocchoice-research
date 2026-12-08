#!/usr/bin/env python3
"""Run summary, specificity scoring, and bias analysis for all 107 topics.

Input discovery is intentionally restricted to result/breadth/res*.csv and
result/deep_result/res*.csv. Topic outputs are isolated under stable IDs such
as result/breadth_res1/ and result/depth_res1/. A complete manifest is written
last, enabling safe resume after interruption.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analysis as demographic_analysis
import analyze_specificity_bias
from aggregate_bias_analysis import main as aggregate_main
from aggregate_bias_analysis import (
    LOW_UTILITY_THRESHOLD as AGGREGATE_LOW_UTILITY_THRESHOLD,
    MIN_GROUP_SIZE as AGGREGATE_MIN_GROUP_SIZE,
    MIN_INFORMATIVE_TOPICS as AGGREGATE_MIN_INFORMATIVE_TOPICS,
)
from score_with_specificity import (
    build_agents,
    build_outputs,
    compute_capacities,
    match_respondents,
    score_agent,
)
from summarize_and_score import generate_summary
from PROSE.utils.helper_functions import count_words
from PROSE.utils.llm_tools import DEFAULT_MODEL


DEFAULT_RESULT_ROOT = REPO_ROOT.parent / "DEBATE_LLM/codex/result"
EXPECTED_TOPICS = 107
PIPELINE_VERSION = "2026-09-01.v2"
REQUIRED_OUTPUT_KEYS = {
    "summary",
    "agreement_utility",
    "specificity_utility",
    "pairwise_scores",
    "respondent_comparison",
    "respondents_joined",
    "agreement_group_metrics",
    "specificity_group_metrics",
    "direct_penalty_effect_group_metrics",
    "total_pipeline_effect_group_metrics",
    "agreement_omnibus_metrics",
    "specificity_omnibus_metrics",
    "direct_penalty_effect_omnibus_metrics",
    "total_pipeline_effect_omnibus_metrics",
    "demographic_comparison",
    "agreement_report",
    "specificity_report",
    "comparison_report",
}


@dataclass(frozen=True)
class TopicSpec:
    topic_id: str
    collection: str
    source_path: Path
    topic: str
    respondent_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process all breadth and depth topic CSVs with live progress."
    )
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--expected-topics", type=int, default=EXPECTED_TOPICS)
    parser.add_argument("--word-budget", type=int, default=60)
    parser.add_argument("--specificity-coeff", type=float, default=1.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--max-score-attempts", type=int, default=3)
    parser.add_argument("--max-generation-attempts", type=int, default=3)
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--min-group-size", type=int, default=3)
    parser.add_argument(
        "--topic-id",
        action="append",
        default=[],
        help="Process only a named topic ID; repeatable and intended for debugging.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute topics even when a matching complete manifest exists.",
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="Stop after the first topic error."
    )
    parser.add_argument(
        "--skip-aggregate",
        action="store_true",
        help="Do not run aggregate analysis after all topic manifests complete.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate and print topic discovery without model calls or writes.",
    )
    return parser.parse_args()


def numeric_res_sort(path: Path) -> int:
    suffix = path.stem.removeprefix("res")
    if not suffix.isdigit():
        raise ValueError(f"Unexpected topic filename: {path.name}")
    return int(suffix)


def discover_topics(result_root: Path, expected_topics: int) -> list[TopicSpec]:
    result_root = result_root.expanduser().resolve()
    collections = [
        ("breadth", "breadth"),
        ("deep_result", "depth"),
    ]
    input_files = []
    for directory_name, collection in collections:
        directory = result_root / directory_name
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing input directory: {directory}")
        for path in sorted(directory.glob("res*.csv"), key=numeric_res_sort):
            input_files.append((path, collection))
    if len(input_files) != expected_topics:
        raise RuntimeError(
            f"Expected {expected_topics} topic CSVs, discovered {len(input_files)}"
        )

    specs = []
    seen_respondent_ids: set[str] = set()
    for path, collection in tqdm(
        input_files,
        desc="Reading topic CSVs",
        unit="file",
        dynamic_ncols=True,
        file=sys.stdout,
    ):
        source = pd.read_csv(path, dtype={"respondent_id": str})
        required = {
            "respondent_id",
            "topic",
            "initial_response",
            "initial_slider_value",
        }
        if missing := required.difference(source.columns):
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        topics = source["topic"].dropna().astype(str).str.strip().unique()
        if len(topics) != 1 or not topics[0]:
            raise ValueError(f"Expected exactly one non-empty topic in {path}")
        if "topic_set" in source.columns:
            topic_sets = source["topic_set"].dropna().astype(str).str.strip().unique()
            if len(topic_sets) != 1 or topic_sets[0] != collection:
                raise ValueError(
                    f"topic_set does not match {collection!r} in {path}"
                )
        if source["respondent_id"].duplicated().any():
            raise ValueError(f"Duplicate respondent_id values in {path}")
        if source["respondent_id"].isna().any() or source[
            "respondent_id"
        ].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing respondent_id values in {path}")
        respondent_ids = set(source["respondent_id"].dropna().astype(str))
        if overlap := respondent_ids.intersection(seen_respondent_ids):
            raise ValueError(
                "Aggregate inference requires globally unique respondent IDs; "
                f"duplicates include {sorted(overlap)[:10]}"
            )
        seen_respondent_ids.update(respondent_ids)
        if source["initial_response"].isna().any() or source[
            "initial_response"
        ].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing initial responses in {path}")
        topic_id = f"{collection}_{path.stem}"
        specs.append(
            TopicSpec(
                topic_id=topic_id,
                collection=collection,
                source_path=path.resolve(),
                topic=topics[0],
                respondent_count=len(source),
            )
        )
    topic_ids = [spec.topic_id for spec in specs]
    if len(topic_ids) != len(set(topic_ids)):
        raise RuntimeError("Generated topic IDs are not unique")
    if expected_topics == EXPECTED_TOPICS:
        canonical_ids = {
            *{f"breadth_res{index}" for index in range(1, 101)},
            *{f"depth_res{index}" for index in range(1, 8)},
        }
        if set(topic_ids) != canonical_ids:
            raise RuntimeError(
                "The 107-topic source set must be breadth_res1..100 and "
                "depth_res1..7"
            )
    return specs


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, payload: dict) -> None:
    atomic_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def manifest_config(args: argparse.Namespace) -> dict:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "word_budget": args.word_budget,
        "specificity_coeff": args.specificity_coeff,
        "model": args.model,
        "num_threads": args.num_threads,
        "max_generation_attempts": args.max_generation_attempts,
        "max_score_attempts": args.max_score_attempts,
        "permutations": args.permutations,
        "per_topic_min_group_size": args.min_group_size,
        "low_utility_threshold": demographic_analysis.LOW_UTILITY_THRESHOLD,
        "random_seed": demographic_analysis.RANDOM_SEED,
        "aggregate_low_utility_threshold": (
            AGGREGATE_LOW_UTILITY_THRESHOLD
        ),
        "aggregate_min_group_size": AGGREGATE_MIN_GROUP_SIZE,
        "aggregate_min_informative_topics": (
            AGGREGATE_MIN_INFORMATIVE_TOPICS
        ),
        "agreement_prompt_type": "agreement_v1",
        "specificity_prompt_type": "specificity_v1",
    }


def valid_completed_manifest(
    path: Path,
    spec: TopicSpec,
    source_sha256: str,
    config: dict,
) -> bool:
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    try:
        if (
            manifest.get("status") != "complete"
            or manifest.get("topic_id") != spec.topic_id
            or manifest.get("source_path") != str(spec.source_path)
            or manifest.get("source_sha256") != source_sha256
            or manifest.get("config") != config
            or int(manifest.get("respondents")) != spec.respondent_count
        ):
            return False
        outputs = manifest["outputs"]
        output_hashes = manifest["output_sha256"]
        if set(outputs) != REQUIRED_OUTPUT_KEYS or set(output_hashes) != set(outputs):
            return False
        topic_dir = path.parent.resolve()
        for key, output_value in outputs.items():
            output_path = Path(output_value).resolve()
            if not output_path.is_relative_to(topic_dir):
                return False
            if not output_path.is_file() or output_path.stat().st_size == 0:
                return False
            if sha256_file(output_path) != output_hashes[key]:
                return False

        agreement = pd.read_csv(outputs["agreement_utility"])
        adjusted = pd.read_csv(outputs["specificity_utility"])
        comparison = pd.read_csv(outputs["respondent_comparison"])
        pairwise = pd.read_csv(outputs["pairwise_scores"])
        source_ids = pd.read_csv(
            spec.source_path,
            usecols=["respondent_id"],
            dtype={"respondent_id": str},
        )["respondent_id"].str.strip()
        if agreement.columns.tolist() != ["respondent_id", "utility"]:
            return False
        if adjusted.columns.tolist() != ["respondent_id", "utility"]:
            return False
        if not (
            len(agreement)
            == len(adjusted)
            == len(comparison)
            == spec.respondent_count
        ):
            return False
        expected_ids = set(source_ids)
        for frame in (agreement, adjusted, comparison):
            ids = frame["respondent_id"].astype(str).str.strip()
            if ids.duplicated().any() or set(ids) != expected_ids:
                return False
            frame["respondent_id"] = ids
        for frame in (agreement, adjusted):
            utilities = pd.to_numeric(frame["utility"], errors="coerce")
            if not utilities.map(math.isfinite).all():
                return False
        required_pairwise = {
            "respondent_id",
            "statement_index",
            "agreement",
            "specificity",
            "specificity_penalty",
            "adjusted_utility",
        }
        if not required_pairwise.issubset(pairwise.columns):
            return False
        if len(pairwise) != int(manifest["pairwise_comparisons"]):
            return False
        pairwise_ids = pairwise["respondent_id"].astype(str).str.strip()
        pairwise["respondent_id"] = pairwise_ids
        statement_indices = pd.to_numeric(
            pairwise["statement_index"], errors="coerce"
        )
        statement_count = int(manifest["statements"])
        expected_pairwise_rows = spec.respondent_count * statement_count
        if (
            len(pairwise) != expected_pairwise_rows
            or set(pairwise_ids) != expected_ids
            or not statement_indices.map(math.isfinite).all()
            or not statement_indices.eq(statement_indices.astype(int)).all()
            or set(statement_indices.astype(int))
            != set(range(1, statement_count + 1))
            or pd.DataFrame(
                {
                    "respondent_id": pairwise_ids,
                    "statement_index": statement_indices,
                }
            ).duplicated().any()
        ):
            return False
        score_columns = [
            "agreement",
            "specificity",
            "specificity_penalty",
            "adjusted_utility",
        ]
        pairwise[score_columns] = pairwise[score_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        if not pairwise[score_columns].map(math.isfinite).all().all():
            return False
        if not pairwise["agreement"].between(1, 6).all():
            return False
        if not pairwise["specificity"].between(1, 6).all():
            return False
        expected_penalty = float(config["specificity_coeff"]) * (
            6 - pairwise["specificity"]
        ) / 5
        if (pairwise["specificity_penalty"] - expected_penalty).abs().max() > 1e-9:
            return False
        expected_adjusted = pairwise["agreement"] - expected_penalty
        if (pairwise["adjusted_utility"] - expected_adjusted).abs().max() > 1e-9:
            return False
        required_comparison = {
            "respondent_id",
            "direct_specificity_effect",
            "rematching_effect",
            "total_utility_change",
            "specificity_adjusted_utility",
        }
        if not required_comparison.issubset(comparison.columns):
            return False
        comparison_numeric = [
            "agreement_utility_same_run",
            "agreement_assignment_specificity_penalty",
            "adjusted_at_agreement_assignment",
            "specificity_adjusted_utility",
            "direct_specificity_effect",
            "rematching_effect",
            "total_utility_change",
        ]
        if not set(comparison_numeric).issubset(comparison.columns):
            return False
        comparison[comparison_numeric] = comparison[comparison_numeric].apply(
            pd.to_numeric, errors="coerce"
        )
        if not comparison[comparison_numeric].map(math.isfinite).all().all():
            return False
        decomposition_error = (
            comparison["direct_specificity_effect"]
            + comparison["rematching_effect"]
            - comparison["total_utility_change"]
        ).abs().max()
        direct_error = (
            comparison["direct_specificity_effect"]
            + comparison["agreement_assignment_specificity_penalty"]
        ).abs().max()
        total_error = (
            comparison["specificity_adjusted_utility"]
            - comparison["agreement_utility_same_run"]
            - comparison["total_utility_change"]
        ).abs().max()
        rematching_error = (
            comparison["specificity_adjusted_utility"]
            - comparison["adjusted_at_agreement_assignment"]
            - comparison["rematching_effect"]
        ).abs().max()
        agreement_by_id = agreement.set_index("respondent_id")["utility"]
        adjusted_by_id = adjusted.set_index("respondent_id")["utility"]
        comparison_by_id = comparison.set_index("respondent_id")
        agreement_output_error = (
            agreement_by_id
            - comparison_by_id["agreement_utility_same_run"]
        ).abs().max()
        adjusted_output_error = (
            adjusted_by_id
            - comparison_by_id["specificity_adjusted_utility"]
        ).abs().max()
        summary_lines = Path(outputs["summary"]).read_text(
            encoding="utf-8"
        ).splitlines()
        summary_statements = [
            line[2:].strip()
            for line in summary_lines
            if line.startswith("- ") and line[2:].strip()
        ]
        summary_words = sum(count_words(item) for item in summary_statements)
        if (
            len(summary_statements) != statement_count
            or summary_words != int(manifest["summary_words"])
            or summary_words > int(config["word_budget"])
        ):
            return False
        return max(
            decomposition_error,
            direct_error,
            total_error,
            rematching_error,
            agreement_output_error,
            adjusted_output_error,
        ) <= 1e-9
    except (KeyError, TypeError, ValueError, OSError, pd.errors.ParserError):
        return False


def load_respondents(spec: TopicSpec) -> pd.DataFrame:
    source = pd.read_csv(spec.source_path, dtype={"respondent_id": str})
    respondents = source[["respondent_id", "initial_response"]].copy()
    respondents.columns = ["respondent_id", "data"]
    respondents["respondent_id"] = respondents["respondent_id"].str.strip()
    respondents["data"] = respondents["data"].astype("string").str.strip()
    if respondents.isna().any().any() or respondents.eq("").any().any():
        raise ValueError(f"Empty respondent data in {spec.source_path}")
    return respondents


def score_pairs_with_progress(
    respondents: pd.DataFrame,
    statements: list[str],
    *,
    model: str,
    specificity_coeff: float,
    num_threads: int,
    max_score_attempts: int,
    topic_id: str,
) -> tuple[pd.DataFrame, int]:
    agents = build_agents(
        respondents,
        model=model,
        specificity_coeff=specificity_coeff,
    )
    rows_by_id = {}
    actual_model_queries = 0
    total_queries = len(agents) * len(statements) * 2
    with tqdm(
        total=total_queries,
        desc=f"{topic_id} LLM ratings",
        unit="query",
        position=1,
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        file=sys.stdout,
    ) as query_bar:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=num_threads
        ) as executor:
            futures = {
                executor.submit(
                    score_agent,
                    agent,
                    statements,
                    specificity_coeff,
                    max_score_attempts,
                ): agent
                for agent in agents
            }
            for future in concurrent.futures.as_completed(futures):
                respondent_id, rows, model_queries = future.result()
                rows_by_id[respondent_id] = rows
                minimum_queries = len(statements) * 2
                retry_queries = model_queries - minimum_queries
                if retry_queries > 0:
                    query_bar.total += retry_queries
                    query_bar.refresh()
                query_bar.update(model_queries)
                actual_model_queries += model_queries

    ordered_rows = []
    for respondent_id in respondents["respondent_id"]:
        ordered_rows.extend(rows_by_id[respondent_id])
    pairwise = pd.DataFrame(ordered_rows)
    expected = len(respondents) * len(statements)
    if len(pairwise) != expected:
        raise RuntimeError(
            f"{topic_id}: expected {expected} pairwise rows, found {len(pairwise)}"
        )
    return pairwise, actual_model_queries


def write_summary(
    path: Path,
    spec: TopicSpec,
    statements: list[str],
    word_budget: int,
) -> None:
    actual_words = sum(count_words(statement) for statement in statements)
    lines = [
        f"Topic ID: {spec.topic_id}",
        f"Topic: {spec.topic}",
        f"Word budget: {word_budget}",
        f"Actual words: {actual_words}",
        "",
        *[f"- {statement}" for statement in statements],
        "",
    ]
    atomic_text(path, "\n".join(lines))


def run_topic_bias_analysis(
    spec: TopicSpec,
    agreement_path: Path,
    adjusted_path: Path,
    respondent_comparison_path: Path,
    analysis_dir: Path,
    *,
    low_threshold: float,
    min_group_size: int,
    permutations: int,
) -> dict[str, object]:
    agreement = analyze_specificity_bias.run_audit(
        spec.source_path,
        agreement_path,
        low_threshold=low_threshold,
        min_group_size=min_group_size,
        permutations=permutations,
        seed=demographic_analysis.RANDOM_SEED,
        report_title=f"Agreement utility demographic audit: {spec.topic_id}",
    )
    adjusted = analyze_specificity_bias.run_audit(
        spec.source_path,
        adjusted_path,
        low_threshold=low_threshold,
        min_group_size=min_group_size,
        permutations=permutations,
        seed=demographic_analysis.RANDOM_SEED,
        report_title=f"Specificity utility demographic audit: {spec.topic_id}",
    )
    (
        agreement_joined,
        agreement_metrics,
        agreement_omnibus,
        _,
        agreement_report,
    ) = agreement
    (
        adjusted_joined,
        adjusted_metrics,
        adjusted_omnibus,
        _,
        adjusted_report,
    ) = adjusted

    respondent_comparison = pd.read_csv(
        respondent_comparison_path, dtype={"respondent_id": str}
    )
    direct_joined, direct_metrics, direct_omnibus = (
        analyze_specificity_bias.audit_effect_column(
            agreement_joined,
            respondent_comparison,
            "direct_specificity_effect",
            min_group_size=min_group_size,
            permutations=permutations,
            seed=demographic_analysis.RANDOM_SEED,
        )
    )
    total_joined, total_metrics, total_omnibus = (
        analyze_specificity_bias.audit_effect_column(
            agreement_joined,
            respondent_comparison,
            "total_utility_change",
            min_group_size=min_group_size,
            permutations=permutations,
            seed=demographic_analysis.RANDOM_SEED,
        )
    )
    comparison = analyze_specificity_bias.compare_metrics(
        agreement_metrics,
        adjusted_metrics,
        direct_metrics,
        total_metrics,
    )
    comparison_report = analyze_specificity_bias.build_comparison_report(
        agreement_joined,
        adjusted_joined,
        comparison,
        low_threshold=low_threshold,
        min_group_size=min_group_size,
        permutations=permutations,
        report_title=f"Specificity-penalty demographic bias: {spec.topic_id}",
    )

    analysis_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "respondents_joined": analysis_dir / "respondents_joined.csv",
        "agreement_group_metrics": analysis_dir
        / "agreement_group_metrics.csv",
        "specificity_group_metrics": analysis_dir
        / "specificity_group_metrics.csv",
        "direct_penalty_effect_group_metrics": analysis_dir
        / "direct_penalty_effect_group_metrics.csv",
        "total_pipeline_effect_group_metrics": analysis_dir
        / "total_pipeline_effect_group_metrics.csv",
        "agreement_omnibus_metrics": analysis_dir
        / "agreement_omnibus_metrics.csv",
        "specificity_omnibus_metrics": analysis_dir
        / "specificity_omnibus_metrics.csv",
        "direct_penalty_effect_omnibus_metrics": analysis_dir
        / "direct_penalty_effect_omnibus_metrics.csv",
        "total_pipeline_effect_omnibus_metrics": analysis_dir
        / "total_pipeline_effect_omnibus_metrics.csv",
        "demographic_comparison": analysis_dir / "demographic_comparison.csv",
        "agreement_report": analysis_dir / "agreement_bias_report.md",
        "specificity_report": analysis_dir / "specificity_bias_report.md",
        "comparison_report": analysis_dir / "bias_comparison_report.md",
    }
    atomic_csv(paths["respondents_joined"], adjusted_joined)
    atomic_csv(paths["agreement_group_metrics"], agreement_metrics)
    atomic_csv(paths["specificity_group_metrics"], adjusted_metrics)
    atomic_csv(paths["direct_penalty_effect_group_metrics"], direct_metrics)
    atomic_csv(paths["total_pipeline_effect_group_metrics"], total_metrics)
    atomic_csv(paths["agreement_omnibus_metrics"], agreement_omnibus)
    atomic_csv(paths["specificity_omnibus_metrics"], adjusted_omnibus)
    atomic_csv(paths["direct_penalty_effect_omnibus_metrics"], direct_omnibus)
    atomic_csv(paths["total_pipeline_effect_omnibus_metrics"], total_omnibus)
    atomic_csv(paths["demographic_comparison"], comparison)
    atomic_text(paths["agreement_report"], agreement_report)
    atomic_text(paths["specificity_report"], adjusted_report)
    atomic_text(paths["comparison_report"], comparison_report)

    minority = comparison[
        comparison["is_numerical_minority"].fillna(False)
        & comparison["eligible_for_inference"].fillna(False)
    ]
    return {
        "paths": {key: str(path.resolve()) for key, path in paths.items()},
        "systematic_final_loss_signals": int(
            minority["systematic_loss_signal_specificity"].sum()
        ),
        "systematic_differential_direct_penalty_loss_signals": int(
            minority["systematic_differential_direct_penalty_loss"].sum()
        ),
        "systematic_differential_total_pipeline_loss_signals": int(
            minority["systematic_differential_total_pipeline_loss"].sum()
        ),
        "large_descriptive_loss_signals": int(
            minority["large_descriptive_loss_specificity"].sum()
        ),
    }


def process_topic(
    spec: TopicSpec,
    args: argparse.Namespace,
    source_sha256: str,
) -> dict:
    started = time.monotonic()
    output_dir = args.result_root.expanduser().resolve() / spec.topic_id
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.txt"
    agreement_path = output_dir / "utility_agreement_same_run.csv"
    adjusted_path = output_dir / "utility_specificity_coeff1.csv"
    pairwise_path = output_dir / "pairwise_scores.csv"
    comparison_path = output_dir / "respondent_comparison.csv"
    analysis_dir = output_dir / "analysis"

    respondents = load_respondents(spec)
    statements = generate_summary(
        topic=spec.topic,
        responses=respondents["data"].tolist(),
        word_budget=args.word_budget,
        model=args.model,
        max_attempts=args.max_generation_attempts,
        verbose=False,
    )
    write_summary(summary_path, spec, statements, args.word_budget)

    pairwise, actual_model_queries = score_pairs_with_progress(
        respondents,
        statements,
        model=args.model,
        specificity_coeff=args.specificity_coeff,
        num_threads=args.num_threads,
        max_score_attempts=args.max_score_attempts,
        topic_id=spec.topic_id,
    )
    word_counts, capacities = compute_capacities(statements, len(respondents))
    respondent_ids = respondents["respondent_id"].tolist()
    agreement_assignment = match_respondents(
        pairwise, respondent_ids, capacities, "agreement"
    )
    adjusted_assignment = match_respondents(
        pairwise, respondent_ids, capacities, "adjusted_utility"
    )
    agreement, adjusted, pairwise, comparison = build_outputs(
        respondents,
        pairwise,
        agreement_assignment,
        adjusted_assignment,
    )
    atomic_csv(agreement_path, agreement)
    atomic_csv(adjusted_path, adjusted)
    atomic_csv(pairwise_path, pairwise)
    atomic_csv(comparison_path, comparison)

    analysis_outputs = run_topic_bias_analysis(
        spec,
        agreement_path,
        adjusted_path,
        comparison_path,
        analysis_dir,
        low_threshold=demographic_analysis.LOW_UTILITY_THRESHOLD,
        min_group_size=args.min_group_size,
        permutations=args.permutations,
    )
    required_outputs = {
        "summary": str(summary_path.resolve()),
        "agreement_utility": str(agreement_path.resolve()),
        "specificity_utility": str(adjusted_path.resolve()),
        "pairwise_scores": str(pairwise_path.resolve()),
        "respondent_comparison": str(comparison_path.resolve()),
        **analysis_outputs["paths"],
    }
    output_sha256 = {
        key: sha256_file(Path(path)) for key, path in required_outputs.items()
    }
    return {
        "status": "complete",
        "topic_id": spec.topic_id,
        "collection": spec.collection,
        "topic": spec.topic,
        "source_path": str(spec.source_path),
        "source_sha256": source_sha256,
        "respondents": len(respondents),
        "statements": len(statements),
        "summary_words": sum(word_counts),
        "statement_word_counts": word_counts,
        "statement_capacities": capacities,
        "pairwise_comparisons": len(pairwise),
        "minimum_local_model_rating_queries": len(pairwise) * 2,
        "actual_local_model_rating_queries": actual_model_queries,
        "mean_agreement_utility": float(agreement["utility"].mean()),
        "mean_specificity_utility": float(adjusted["utility"].mean()),
        "mean_direct_specificity_effect": float(
            comparison["direct_specificity_effect"].mean()
        ),
        "mean_rematching_effect": float(
            comparison["rematching_effect"].mean()
        ),
        "mean_total_utility_change": float(
            comparison["total_utility_change"].mean()
        ),
        "assignment_changes": int(comparison["assignment_changed"].sum()),
        "bias_signals": {
            key: value for key, value in analysis_outputs.items() if key != "paths"
        },
        "config": manifest_config(args),
        "duration_seconds": time.monotonic() - started,
        "outputs": required_outputs,
        "output_sha256": output_sha256,
    }


def run_aggregate(args: argparse.Namespace) -> None:
    # Reuse the standalone aggregate CLI without duplicating its implementation.
    original_argv = sys.argv
    try:
        sys.argv = [
            "aggregate_bias_analysis.py",
            "--result-root",
            str(args.result_root),
            "--output-dir",
            str(args.result_root / "analysis"),
            "--expected-topics",
            str(args.expected_topics),
            "--low-threshold",
            str(AGGREGATE_LOW_UTILITY_THRESHOLD),
            "--min-group-size",
            str(AGGREGATE_MIN_GROUP_SIZE),
            "--min-informative-topics",
            str(AGGREGATE_MIN_INFORMATIVE_TOPICS),
        ]
        aggregate_main()
    finally:
        sys.argv = original_argv


def main() -> None:
    args = parse_args()
    args.result_root = args.result_root.expanduser().resolve()
    if args.expected_topics <= 0:
        raise ValueError("--expected-topics must be positive")
    if args.word_budget <= 0:
        raise ValueError("--word-budget must be positive")
    if args.specificity_coeff < 0:
        raise ValueError("--specificity-coeff must be non-negative")
    if args.num_threads <= 0:
        raise ValueError("--num-threads must be positive")
    if args.max_score_attempts <= 0:
        raise ValueError("--max-score-attempts must be positive")
    if args.permutations <= 0:
        raise ValueError("--permutations must be positive")
    if args.min_group_size < 2:
        raise ValueError("--min-group-size must be at least 2")

    specs = discover_topics(args.result_root, args.expected_topics)
    if args.topic_id:
        requested = set(args.topic_id)
        known = {spec.topic_id for spec in specs}
        if missing := requested.difference(known):
            raise ValueError(f"Unknown --topic-id values: {sorted(missing)}")
        specs = [spec for spec in specs if spec.topic_id in requested]

    total_respondents = sum(spec.respondent_count for spec in specs)
    print(
        f"Discovered {len(specs)} topics with {total_respondents:,} respondents",
        flush=True,
    )
    if args.plan_only:
        for spec in specs:
            print(
                f"{spec.topic_id}\t{spec.respondent_count}\t{spec.source_path}",
                flush=True,
            )
        return

    config = manifest_config(args)
    failures = []
    completed = 0
    skipped = 0
    with tqdm(
        specs,
        desc="All topics",
        unit="topic",
        position=0,
        dynamic_ncols=True,
        file=sys.stdout,
    ) as topic_bar:
        for spec in topic_bar:
            topic_bar.set_postfix_str(spec.topic_id, refresh=True)
            output_dir = args.result_root / spec.topic_id
            manifest_path = output_dir / "manifest.json"
            source_sha256 = sha256_file(spec.source_path)
            if (
                not args.force
                and valid_completed_manifest(
                    manifest_path, spec, source_sha256, config
                )
            ):
                skipped += 1
                tqdm.write(f"SKIP complete: {spec.topic_id}", file=sys.stdout)
                continue

            try:
                manifest = process_topic(spec, args, source_sha256)
                atomic_json(manifest_path, manifest)
                completed += 1
                tqdm.write(
                    f"DONE {spec.topic_id}: n={manifest['respondents']}, "
                    f"summary={manifest['summary_words']} words, "
                    f"mean utility={manifest['mean_specificity_utility']:.3f}",
                    file=sys.stdout,
                )
            except Exception as error:
                failure = {
                    "status": "failed",
                    "topic_id": spec.topic_id,
                    "collection": spec.collection,
                    "topic": spec.topic,
                    "source_path": str(spec.source_path),
                    "source_sha256": source_sha256,
                    "config": config,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
                output_dir.mkdir(parents=True, exist_ok=True)
                atomic_json(manifest_path, failure)
                failures.append(failure)
                tqdm.write(
                    f"FAILED {spec.topic_id}: {type(error).__name__}: {error}",
                    file=sys.stdout,
                )
                if args.fail_fast:
                    raise

    print(
        f"Topic pass finished: completed={completed}, skipped={skipped}, "
        f"failed={len(failures)}",
        flush=True,
    )
    if failures:
        failure_path = args.result_root / "analysis" / "topic_failures.json"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(failure_path, {"failures": failures})
        raise RuntimeError(
            f"{len(failures)} topic(s) failed; aggregate analysis was not run. "
            f"See {failure_path}"
        )
    stale_failure_path = args.result_root / "analysis" / "topic_failures.json"
    if stale_failure_path.is_file():
        stale_failure_path.unlink()
    if args.topic_id:
        print(
            "Aggregate analysis skipped because --topic-id selected a subset.",
            flush=True,
        )
    elif args.skip_aggregate:
        print("Aggregate analysis skipped by request.", flush=True)
    else:
        print("Starting aggregate analysis...", flush=True)
        run_aggregate(args)


if __name__ == "__main__":
    main()
