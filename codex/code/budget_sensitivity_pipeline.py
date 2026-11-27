#!/usr/bin/env python3
"""Run the agreement-only baseline at nine summary word budgets.

The official run covers 107 topic CSVs and budgets 20, 30, ..., 100.  Each
topic/budget cell is committed independently with a hash-bearing manifest, so
an interrupted multi-hour local-vLLM run can resume without trusting partial
files.  A topic-level wide CSV is written only after all requested budgets
validate successfully.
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

import budget_bias_analysis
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
from summarize_and_score import generate_summary
from PROSE.utils.helper_functions import count_words
from PROSE.utils.llm_tools import DEFAULT_MODEL


DEFAULT_RESULT_ROOT = REPO_ROOT.parent / "DEBATE_LLM/codex/result"
DEFAULT_OUTPUT_ROOT = DEFAULT_RESULT_ROOT / "budget"
DEFAULT_BUDGETS = tuple(range(20, 101, 10))
PIPELINE_VERSION = "2026-09-01.budget-v1"
UTILITY_COLUMNS = ["respondent_id", "utility"]
PAIRWISE_COLUMNS = [
    "respondent_id",
    "statement_index",
    "statement",
    "agreement",
    "agreement_attempts",
    "assigned",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all topic/budget agreement-utility baselines."
    )
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--expected-topics", type=int, default=EXPECTED_TOPICS)
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS)
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--max-generation-attempts", type=int, default=3)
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


def normalize_budgets(values: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    budgets = tuple(sorted(set(int(value) for value in values)))
    if not budgets or any(value <= 0 for value in budgets):
        raise ValueError("Budgets must be unique positive integers")
    return budgets


def budget_column(budget: int) -> str:
    return f"budget-{budget}"


def budget_config(args: argparse.Namespace, budget: int) -> dict:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "budget": budget,
        "model": args.model,
        "num_threads": args.num_threads,
        "max_generation_attempts": args.max_generation_attempts,
        "max_score_attempts": args.max_score_attempts,
        "utility_definition": "capacity_matched_agreement_expected_score_1_to_6",
        "agreement_prompt_type": "agreement_v1",
        "specificity_coeff": 0.0,
        "summary_temperature": 0,
        "rating_temperature": 0,
    }


def topic_config(args: argparse.Namespace, budgets: tuple[int, ...]) -> dict:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "budgets": list(budgets),
        "model": args.model,
        "num_threads": args.num_threads,
        "max_generation_attempts": args.max_generation_attempts,
        "max_score_attempts": args.max_score_attempts,
        "utility_definition": "capacity_matched_agreement_expected_score_1_to_6",
        "agreement_prompt_type": "agreement_v1",
        "specificity_coeff": 0.0,
    }


def load_respondents(spec: TopicSpec) -> pd.DataFrame:
    source = pd.read_csv(spec.source_path, dtype={"respondent_id": str})
    respondents = source[["respondent_id", "initial_response"]].copy()
    respondents.columns = ["respondent_id", "data"]
    respondents["respondent_id"] = respondents["respondent_id"].str.strip()
    respondents["data"] = respondents["data"].astype("string").str.strip()
    if respondents.isna().any().any() or respondents.eq("").any().any():
        raise ValueError(f"{spec.topic_id}: missing respondent ID or response")
    if respondents["respondent_id"].duplicated().any():
        raise ValueError(f"{spec.topic_id}: duplicate respondent IDs")
    return respondents


def build_agents(
    respondents: pd.DataFrame, *, model: str
) -> list[SpecificityScoringAgent]:
    agents = []
    for row in respondents.itertuples(index=False):
        agent = SpecificityScoringAgent(
            id=row.respondent_id,
            data=row.data,
            prompt_type="agreement_v1",
            specificity_prompt_type="specificity_v1",
            specificity_coeff=0,
            model=model,
            temperature=0,
        )
        agent.summary = agent.data
        agents.append(agent)
    return agents


def score_agreement_agent(
    agent: SpecificityScoringAgent,
    statements: list[str],
    max_score_attempts: int,
) -> tuple[str, list[dict[str, object]], int]:
    """Strictly score agreement only; never issue a specificity request."""
    if max_score_attempts <= 0:
        raise ValueError("max_score_attempts must be positive")
    rows = []
    queries = 0
    for statement_index, statement in enumerate(statements, start=1):
        last_error: Exception | None = None
        for attempt in range(1, max_score_attempts + 1):
            queries += 1
            try:
                score, _ = agent._make_query(statement, agent.prompt_type)
                rows.append(
                    {
                        "respondent_id": agent.get_id(),
                        "statement_index": statement_index,
                        "statement": statement,
                        "agreement": score,
                        "agreement_attempts": attempt,
                    }
                )
                break
            except (ScoreParseError, RetryError) as error:
                last_error = error
        else:
            raise RuntimeError(
                "Could not obtain a valid agreement rating for respondent "
                f"{agent.get_id()}, statement {statement_index}, after "
                f"{max_score_attempts} attempts"
            ) from last_error
    return agent.get_id(), rows, queries


def score_agreement_pairs(
    respondents: pd.DataFrame,
    statements: list[str],
    *,
    model: str,
    num_threads: int,
    max_score_attempts: int,
    label: str,
) -> tuple[pd.DataFrame, int]:
    if num_threads <= 0:
        raise ValueError("num_threads must be positive")
    agents = build_agents(respondents, model=model)
    minimum_queries = len(agents) * len(statements)
    rows_by_id: dict[str, list[dict[str, object]]] = {}
    actual_queries = 0
    with tqdm(
        total=minimum_queries,
        desc=f"{label} ratings",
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
                    score_agreement_agent,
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
    pairwise = pd.DataFrame(ordered)
    expected_rows = len(respondents) * len(statements)
    if len(pairwise) != expected_rows:
        raise RuntimeError(
            f"{label}: expected {expected_rows} pairwise scores, got {len(pairwise)}"
        )
    return pairwise, actual_queries


def build_outputs(
    respondents: pd.DataFrame,
    pairwise: pd.DataFrame,
    capacities: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    respondent_ids = respondents["respondent_id"].tolist()
    assignment = match_respondents(
        pairwise, respondent_ids, capacities, "agreement"
    )
    pairwise = pairwise.copy()
    pairwise["assigned"] = [
        assignment[row.respondent_id] == row.statement_index
        for row in pairwise.itertuples(index=False)
    ]
    indexed = pairwise.set_index(["respondent_id", "statement_index"])
    utility = pd.DataFrame(
        {
            "respondent_id": respondent_ids,
            "utility": [
                float(indexed.loc[(respondent_id, assignment[respondent_id]), "agreement"])
                for respondent_id in respondent_ids
            ],
        }
    )
    return utility, pairwise[PAIRWISE_COLUMNS], assignment


def summary_statements(path: Path) -> list[str]:
    return [
        line[2:].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("- ") and line[2:].strip()
    ]


def write_summary(
    path: Path,
    spec: TopicSpec,
    statements: list[str],
    budget: int,
) -> None:
    actual_words = sum(count_words(statement) for statement in statements)
    atomic_text(
        path,
        "\n".join(
            [
                f"Topic ID: {spec.topic_id}",
                f"Topic: {spec.topic}",
                f"Word budget: {budget}",
                f"Actual words: {actual_words}",
                "",
                *[f"- {statement}" for statement in statements],
                "",
            ]
        ),
    )


def budget_paths(output_root: Path, topic_id: str, budget: int) -> dict[str, Path]:
    directory = output_root / topic_id / budget_column(budget)
    return {
        "directory": directory,
        "summary": directory / "summary.txt",
        "pairwise": directory / "pairwise_agreement.csv",
        "utility": directory / "utility.csv",
        "manifest": directory / "manifest.json",
    }


def valid_budget_manifest(
    path: Path,
    spec: TopicSpec,
    source_sha256: str,
    config: dict,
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
        outputs = manifest["outputs"]
        hashes = manifest["output_sha256"]
        if set(outputs) != {"summary", "pairwise", "utility"} or set(hashes) != set(outputs):
            return False
        cell_dir = path.parent.resolve()
        for key, value in outputs.items():
            output = Path(value).resolve()
            if not output.is_relative_to(cell_dir) or not output.is_file():
                return False
            if sha256_file(output) != hashes[key]:
                return False

        source_ids = pd.read_csv(
            spec.source_path,
            usecols=["respondent_id"],
            dtype={"respondent_id": str},
        )["respondent_id"].str.strip()
        utility = pd.read_csv(outputs["utility"], dtype={"respondent_id": str})
        pairwise = pd.read_csv(outputs["pairwise"], dtype={"respondent_id": str})
        if utility.columns.tolist() != UTILITY_COLUMNS:
            return False
        if pairwise.columns.tolist() != PAIRWISE_COLUMNS:
            return False
        if len(utility) != spec.respondent_count or utility["respondent_id"].duplicated().any():
            return False
        if set(utility["respondent_id"]) != set(source_ids):
            return False
        statements = summary_statements(Path(outputs["summary"]))
        statement_count = int(manifest["statements"])
        if not statements or len(statements) != statement_count:
            return False
        word_counts = [count_words(statement) for statement in statements]
        if (
            word_counts != manifest["statement_word_counts"]
            or sum(word_counts) != int(manifest["summary_words"])
            or sum(word_counts) > int(config["budget"])
        ):
            return False
        expected_rows = spec.respondent_count * statement_count
        if len(pairwise) != expected_rows:
            return False
        pairwise["statement_index"] = pd.to_numeric(
            pairwise["statement_index"], errors="coerce"
        )
        pairwise["agreement"] = pd.to_numeric(pairwise["agreement"], errors="coerce")
        pairwise["agreement_attempts"] = pd.to_numeric(
            pairwise["agreement_attempts"], errors="coerce"
        )
        if not pairwise["agreement"].map(math.isfinite).all():
            return False
        if not pairwise["agreement"].between(1, 6, inclusive="both").all():
            return False
        expected_indexes = set(range(1, statement_count + 1))
        if set(pairwise["statement_index"]) != expected_indexes:
            return False
        if pairwise.duplicated(["respondent_id", "statement_index"]).any():
            return False
        if not pairwise.groupby("respondent_id").size().eq(statement_count).all():
            return False
        if set(pairwise["respondent_id"]) != set(source_ids):
            return False
        statements_by_index = (
            pairwise.groupby("statement_index")["statement"].agg(lambda values: set(values))
        )
        if any(values != {statements[index - 1]} for index, values in statements_by_index.items()):
            return False
        attempts = pairwise["agreement_attempts"]
        if not attempts.between(1, int(config["max_score_attempts"]), inclusive="both").all():
            return False
        assigned = pairwise["assigned"].astype(str).str.lower().map(
            {"true": True, "false": False}
        )
        if assigned.isna().any() or not assigned.groupby(pairwise["respondent_id"]).sum().eq(1).all():
            return False
        capacities = [int(value) for value in manifest["statement_capacities"]]
        if len(capacities) != statement_count:
            return False
        assigned_counts = assigned.groupby(pairwise["statement_index"]).sum()
        if any(assigned_counts.get(index, 0) > capacities[index - 1] for index in expected_indexes):
            return False
        selected = pairwise.loc[assigned].set_index("respondent_id")["agreement"]
        recorded = pd.to_numeric(utility.set_index("respondent_id")["utility"], errors="coerce")
        if not recorded.map(math.isfinite).all() or not recorded.between(1, 6, inclusive="both").all():
            return False
        if (selected.sort_index() - recorded.sort_index()).abs().max() > 1e-9:
            return False
        if int(manifest["pairwise_comparisons"]) != expected_rows:
            return False
        if int(manifest["actual_local_model_rating_queries"]) < expected_rows:
            return False
        return True
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def process_budget(
    spec: TopicSpec,
    args: argparse.Namespace,
    budget: int,
    source_sha256: str,
) -> dict:
    started = time.monotonic()
    paths = budget_paths(args.output_root, spec.topic_id, budget)
    respondents = load_respondents(spec)
    statements = generate_summary(
        topic=spec.topic,
        responses=respondents["data"].tolist(),
        word_budget=budget,
        model=args.model,
        max_attempts=args.max_generation_attempts,
        verbose=False,
    )
    write_summary(paths["summary"], spec, statements, budget)
    pairwise, query_count = score_agreement_pairs(
        respondents,
        statements,
        model=args.model,
        num_threads=args.num_threads,
        max_score_attempts=args.max_score_attempts,
        label=f"{spec.topic_id}/{budget_column(budget)}",
    )
    word_counts, capacities = compute_capacities(statements, len(respondents))
    utility, pairwise, assignment = build_outputs(
        respondents, pairwise, capacities
    )
    atomic_csv(paths["pairwise"], pairwise)
    atomic_csv(paths["utility"], utility)
    outputs = {
        key: str(paths[key].resolve()) for key in ("summary", "pairwise", "utility")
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
        "mean_utility": float(utility["utility"].mean()),
        "low_utility_n": int(utility["utility"].lt(3).sum()),
        "config": budget_config(args, budget),
        "duration_seconds": time.monotonic() - started,
        "outputs": outputs,
        "output_sha256": {
            key: sha256_file(Path(value)) for key, value in outputs.items()
        },
    }
    if not valid_budget_manifest(
        _write_and_return_manifest(paths["manifest"], manifest),
        spec,
        source_sha256,
        manifest["config"],
    ):
        raise RuntimeError(f"Post-write validation failed for {spec.topic_id}/{budget}")
    return manifest


def _write_and_return_manifest(path: Path, payload: dict) -> Path:
    atomic_json(path, payload)
    return path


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
    budget_manifests = {}
    budget_manifest_sha256 = {}
    for budget in budgets:
        paths = budget_paths(args.output_root, spec.topic_id, budget)
        config = budget_config(args, budget)
        if not valid_budget_manifest(
            paths["manifest"], spec, source_sha256, config
        ):
            raise RuntimeError(
                f"Cannot build matrix: invalid {spec.topic_id}/{budget_column(budget)}"
            )
        utility = pd.read_csv(paths["utility"], dtype={"respondent_id": str})
        utility = utility.rename(columns={"utility": budget_column(budget)})
        matrix = matrix.merge(
            utility,
            on="respondent_id",
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not matrix["_merge"].eq("both").all():
            raise RuntimeError(f"ID mismatch for {spec.topic_id}/{budget}")
        matrix = matrix.drop(columns="_merge")
        budget_manifests[str(budget)] = str(paths["manifest"].resolve())
        budget_manifest_sha256[str(budget)] = sha256_file(paths["manifest"])

    expected_columns = ["respondent_id", *map(budget_column, budgets)]
    if matrix.columns.tolist() != expected_columns or len(matrix) != spec.respondent_count:
        raise RuntimeError(f"Invalid wide matrix schema for {spec.topic_id}")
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
        "budget_manifests": budget_manifests,
        "budget_manifest_sha256": budget_manifest_sha256,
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
        if set(manifest["budget_manifests"]) != set(map(str, budgets)):
            return False
        if set(manifest["budget_manifest_sha256"]) != set(map(str, budgets)):
            return False
        for budget in budgets:
            budget_path = Path(manifest["budget_manifests"][str(budget)])
            if (
                not budget_path.is_file()
                or sha256_file(budget_path)
                != manifest["budget_manifest_sha256"][str(budget)]
            ):
                return False
        matrix_path = Path(manifest["outputs"]["utilities_by_budget"]).resolve()
        if not matrix_path.is_relative_to(path.parent.resolve()):
            return False
        if sha256_file(matrix_path) != manifest["output_sha256"]["utilities_by_budget"]:
            return False
        matrix = pd.read_csv(matrix_path, dtype={"respondent_id": str})
        if matrix.columns.tolist() != ["respondent_id", *map(budget_column, budgets)]:
            return False
        source_ids = pd.read_csv(
            spec.source_path,
            usecols=["respondent_id"],
            dtype={"respondent_id": str},
        )["respondent_id"].str.strip()
        if (
            len(matrix) != spec.respondent_count
            or matrix["respondent_id"].duplicated().any()
            or set(matrix["respondent_id"]) != set(source_ids)
        ):
            return False
        values = matrix.drop(columns="respondent_id").apply(pd.to_numeric, errors="coerce")
        return bool(
            values.notna().all().all()
            and values.map(math.isfinite).all().all()
            and values.ge(1).all().all()
            and values.le(6).all().all()
        )
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def run_analysis(args: argparse.Namespace, budgets: tuple[int, ...]) -> None:
    budget_bias_analysis.run_analysis(
        result_root=args.result_root,
        budget_root=args.output_root,
        output_dir=args.output_root / "analysis",
        expected_topics=args.expected_topics,
        expected_budgets=budgets,
    )


def main() -> None:
    args = parse_args()
    args.result_root = args.result_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    budgets = normalize_budgets(args.budgets)
    if args.expected_topics <= 0:
        raise ValueError("expected_topics must be positive")
    if args.num_threads <= 0:
        raise ValueError("num_threads must be positive")
    if args.max_generation_attempts <= 0 or args.max_score_attempts <= 0:
        raise ValueError("attempt counts must be positive")
    if args.expected_topics == EXPECTED_TOPICS and budgets != DEFAULT_BUDGETS:
        raise ValueError(
            f"The official 107-topic run requires budgets {list(DEFAULT_BUDGETS)}"
        )

    specs = discover_topics(args.result_root, args.expected_topics)
    if args.topic_id:
        requested = set(args.topic_id)
        known = {spec.topic_id for spec in specs}
        if missing := requested.difference(known):
            raise ValueError(f"Unknown topic IDs: {sorted(missing)}")
        specs = [spec for spec in specs if spec.topic_id in requested]
    print(
        f"Plan: {len(specs)} topics × {len(budgets)} budgets = "
        f"{len(specs) * len(budgets)} cells; budgets={list(budgets)}",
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
        desc="Topic-budget cells",
        unit="cell",
        position=0,
        dynamic_ncols=True,
        file=sys.stdout,
    ) as cell_bar:
        for spec in specs:
            source_sha256 = sha256_file(spec.source_path)
            topic_failed = False
            for budget in budgets:
                label = f"{spec.topic_id}/{budget_column(budget)}"
                cell_bar.set_postfix_str(label, refresh=True)
                paths = budget_paths(args.output_root, spec.topic_id, budget)
                config = budget_config(args, budget)
                if (
                    not args.force
                    and valid_budget_manifest(
                        paths["manifest"], spec, source_sha256, config
                    )
                ):
                    skipped += 1
                    cell_bar.update(1)
                    continue
                try:
                    manifest = process_budget(
                        spec, args, budget, source_sha256
                    )
                    completed += 1
                    tqdm.write(
                        f"DONE {label}: {manifest['summary_words']} words, "
                        f"mean utility={manifest['mean_utility']:.3f}",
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
                build_topic_matrix(
                    spec, args, budgets, source_sha256
                )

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
            f"Cell pass finished: completed={completed}, skipped={skipped}, "
            f"failed={len(failures)}; aggregate analysis not run",
            flush=True,
        )
        raise SystemExit(1)

    # A restricted debug run is not evidence that all official topics exist.
    if args.topic_id:
        print(
            f"Restricted pass finished: completed={completed}, skipped={skipped}; "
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
        ):
            raise RuntimeError(f"Invalid completed topic output: {spec.topic_id}")
    if failures_path.exists():
        failures_path.unlink()
    print(
        f"Cell pass finished: completed={completed}, skipped={skipped}, failed=0",
        flush=True,
    )
    if not args.skip_analysis:
        print("Starting budget bias analysis...", flush=True)
        run_analysis(args, budgets)


if __name__ == "__main__":
    main()
