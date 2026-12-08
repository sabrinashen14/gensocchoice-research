#!/usr/bin/env python3
"""Score the fixed res5 summary with an explicit specificity penalty.

For every respondent/statement pair, this script asks the local model for both
agreement and specificity. It then computes two capacity-constrained matchings
from the exact same model responses:

    agreement utility = agreement
    adjusted utility  = agreement - coeff * (6 - specificity) / 5

The same-run agreement result is a control that isolates the effect of adding
the specificity penalty from run-to-run model variation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
from pathlib import Path

import pandas as pd
from tenacity import RetryError


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PROSE.generate_scripts.calculate_baselines import compute_agent_id_groups
from PROSE.queries.fast_queries import FastAgent, process_llm_approval_levels
from PROSE.queries.prompts.fast_disc_query_prompts import (
    get_prompt_disc,
    get_system_prompt_disc,
)
from PROSE.utils.helper_functions import count_words
from PROSE.utils.llm_tools import DEFAULT_MODEL
from PROSE.utils.logprobs_tools import get_probabilities_from_completion


DEFAULT_SOURCE = (
    REPO_ROOT.parent / "DEBATE_LLM/codex/result/deep_result/res5.csv"
)
DEFAULT_SUMMARY = REPO_ROOT / "codex/result/res5_summary.txt"
DEFAULT_ADJUSTED_OUTPUT = (
    REPO_ROOT / "codex/result/res5_utility_specificity_coeff1.csv"
)
DEFAULT_AGREEMENT_OUTPUT = (
    REPO_ROOT / "codex/result/res5_utility_agreement_same_run.csv"
)
DEFAULT_PAIRWISE_OUTPUT = (
    REPO_ROOT / "codex/result/res5_specificity_pairwise_scores.csv"
)
DEFAULT_COMPARISON_OUTPUT = (
    REPO_ROOT / "codex/result/res5_specificity_respondent_comparison.csv"
)
DEFAULT_METADATA_OUTPUT = (
    REPO_ROOT / "codex/result/res5_specificity_run.json"
)
DEFAULT_SCORE_ATTEMPTS = 3


class ScoreParseError(RuntimeError):
    """Raised when a discriminative rating cannot be parsed safely."""


class SpecificityScoringAgent(FastAgent):
    """FastAgent with strict in-range parsing and correct rating descriptions.

    Upstream FastAgent._make_query always interpolates ``str_approval_levels``
    into PROMPT_V1. That is correct for agreement, but it also inserts the
    agreement descriptions when ``prompt_type`` is ``specificity_v1``. This
    local subclass selects the correct descriptions for each prompt and rejects
    invalid/out-of-range alternatives instead of silently returning score 0.
    Both project scales currently use the same numeric 1--6 bounds.
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        (
            specificity_max,
            specificity_min,
            _,
            self.str_specificity_levels,
        ) = process_llm_approval_levels(self.llm_specificity_levels)
        if (
            specificity_min != self.min_approval_level
            or specificity_max != self.max_approval_level
        ):
            raise ValueError(
                "Agreement and specificity scales must use the same bounds"
            )

    def _make_query(
        self, statement: str, prompt_type: str, *, max_tokens: int = 1
    ):
        if prompt_type == self.specificity_prompt_type:
            minimum = self.min_specificity_level
            maximum = self.max_specificity_level
            descriptions = self.str_specificity_levels
        elif prompt_type == self.prompt_type:
            minimum = self.min_approval_level
            maximum = self.max_approval_level
            descriptions = self.str_approval_levels
        else:
            raise ValueError(f"Unsupported discriminative prompt: {prompt_type}")

        system_prompt = get_system_prompt_disc(prompt_type).format(
            min_approval_level=minimum,
            max_approval_level=maximum,
        )
        prompt = get_prompt_disc(prompt_type).format(
            data=self.data,
            statement=statement,
            str_approval_levels=descriptions,
            min_approval_level=minimum,
            max_approval_level=maximum,
        )
        response, completion, log = self.llm.call(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
        )
        try:
            visible_rating = int(response.strip())
        except (TypeError, ValueError) as error:
            raise ScoreParseError(
                f"Visible {prompt_type} response is not an integer: {response!r}"
            ) from error
        if not minimum <= visible_rating <= maximum:
            raise ScoreParseError(
                f"Visible {prompt_type} rating {visible_rating} is outside "
                f"[{minimum}, {maximum}]"
            )

        try:
            probabilities = get_probabilities_from_completion(completion, 0)
        except (AssertionError, KeyError, IndexError, TypeError) as error:
            raise ScoreParseError(
                f"Malformed logprobs for {prompt_type}; response={response!r}"
            ) from error
        valid_probabilities: dict[int, float] = {}
        for token, probability in probabilities.items():
            try:
                rating = int(str(token).strip())
            except ValueError:
                continue
            if minimum <= rating <= maximum:
                valid_probabilities[rating] = (
                    valid_probabilities.get(rating, 0.0) + float(probability)
                )
        probability_mass = sum(valid_probabilities.values())
        if probability_mass <= 0:
            raise ScoreParseError(
                f"No in-range numeric logprobs for {prompt_type}; "
                f"response={response!r}"
            )
        score = sum(
            rating * probability
            for rating, probability in valid_probabilities.items()
        ) / probability_mass
        if not math.isfinite(score) or not minimum <= score <= maximum:
            raise ScoreParseError(
                f"Invalid expected {prompt_type} score: {score!r}"
            )
        log["score"] = score
        log["valid_rating_probabilities"] = valid_probabilities
        return score, [log]

    def query_specificity(self, statement: str, *, max_tokens: int = 1):
        return self._make_query(
            statement, self.specificity_prompt_type, max_tokens=max_tokens
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute agreement utilities and specificity-adjusted utilities "
            "from the same local-model scoring run."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--specificity-coeff",
        type=float,
        default=1.0,
        help="Maximum specificity deduction; 1.0 means a 0-to-1 point penalty.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument(
        "--max-score-attempts", type=int, default=DEFAULT_SCORE_ATTEMPTS
    )
    parser.add_argument(
        "--adjusted-output", type=Path, default=DEFAULT_ADJUSTED_OUTPUT
    )
    parser.add_argument(
        "--agreement-output", type=Path, default=DEFAULT_AGREEMENT_OUTPUT
    )
    parser.add_argument(
        "--pairwise-output", type=Path, default=DEFAULT_PAIRWISE_OUTPUT
    )
    parser.add_argument(
        "--comparison-output", type=Path, default=DEFAULT_COMPARISON_OUTPUT
    )
    parser.add_argument(
        "--metadata-output", type=Path, default=DEFAULT_METADATA_OUTPUT
    )
    return parser.parse_args()


def load_respondents(path: Path) -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Source CSV not found: {path}")

    source = pd.read_csv(path, dtype={"respondent_id": str})
    required = {"respondent_id", "initial_response"}
    if missing := required.difference(source.columns):
        raise ValueError(f"Source CSV is missing columns: {sorted(missing)}")

    respondents = source[["respondent_id", "initial_response"]].copy()
    respondents.columns = ["respondent_id", "data"]
    respondents["respondent_id"] = respondents["respondent_id"].str.strip()
    respondents["data"] = respondents["data"].astype("string").str.strip()
    if respondents.isna().any().any() or respondents.eq("").any().any():
        raise ValueError("respondent_id and initial_response must be non-empty")
    if respondents["respondent_id"].duplicated().any():
        raise ValueError("respondent_id values must be unique")
    return respondents


def load_fixed_summary(path: Path) -> list[str]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Summary text not found: {path}")

    statements = [
        line[2:].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("- ") and line[2:].strip()
    ]
    if not statements:
        raise ValueError(f"No '- ' summary statements found in {path}")
    return statements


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


def score_agent(
    agent: SpecificityScoringAgent,
    statements: list[str],
    specificity_coeff: float,
    max_score_attempts: int = DEFAULT_SCORE_ATTEMPTS,
) -> tuple[str, list[dict[str, object]], int]:
    if max_score_attempts <= 0:
        raise ValueError("max_score_attempts must be positive")
    rows = []
    model_queries = 0
    specificity_range = (
        agent.max_specificity_level - agent.min_specificity_level
    )
    if specificity_range <= 0:
        raise ValueError("Specificity rating scale must have a positive range")

    for statement_index, statement in enumerate(statements):
        # This keeps FastAgent's query order and formula, uses the intended
        # specificity rating descriptions, and retains both component scores.
        scores = {}
        attempts_used = {}
        for rating_name, query in (
            ("specificity", agent.query_specificity),
            (
                "agreement",
                lambda candidate: agent._make_query(
                    candidate, agent.prompt_type
                ),
            ),
        ):
            last_error = None
            for attempt in range(1, max_score_attempts + 1):
                model_queries += 1
                try:
                    score, _ = query(statement)
                    scores[rating_name] = score
                    attempts_used[rating_name] = attempt
                    break
                except (ScoreParseError, RetryError) as error:
                    last_error = error
            else:
                raise RuntimeError(
                    f"Could not obtain a valid {rating_name} rating for "
                    f"respondent {agent.get_id()}, statement "
                    f"{statement_index + 1}, after {max_score_attempts} attempts"
                ) from last_error

        specificity = scores["specificity"]
        agreement = scores["agreement"]
        penalty = specificity_coeff * (
            agent.max_specificity_level - specificity
        ) / specificity_range
        adjusted_utility = agreement - penalty

        values = [penalty, adjusted_utility]
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(
                f"Non-finite score for respondent {agent.get_id()} and "
                f"statement {statement_index + 1}"
            )
        rows.append(
            {
                "respondent_id": agent.get_id(),
                "statement_index": statement_index + 1,
                "statement": statement,
                "agreement": agreement,
                "specificity": specificity,
                "specificity_coeff": specificity_coeff,
                "specificity_penalty": penalty,
                "adjusted_utility": adjusted_utility,
                "specificity_attempts": attempts_used["specificity"],
                "agreement_attempts": attempts_used["agreement"],
            }
        )
    return agent.get_id(), rows, model_queries


def score_all_pairs(
    agents: list[SpecificityScoringAgent],
    statements: list[str],
    *,
    specificity_coeff: float,
    num_threads: int,
    max_score_attempts: int = DEFAULT_SCORE_ATTEMPTS,
) -> tuple[pd.DataFrame, int]:
    if num_threads <= 0:
        raise ValueError("--num-threads must be positive")

    rows_by_id: dict[str, list[dict[str, object]]] = {}
    total_model_queries = 0
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=num_threads
    ) as executor:
        future_to_agent = {
            executor.submit(
                score_agent,
                agent,
                statements,
                specificity_coeff,
                max_score_attempts,
            ): agent
            for agent in agents
        }
        completed = 0
        for future in concurrent.futures.as_completed(future_to_agent):
            respondent_id, rows, model_queries = future.result()
            rows_by_id[respondent_id] = rows
            total_model_queries += model_queries
            completed += 1
            print(f"Scored respondents: {completed}/{len(agents)}", flush=True)

    ordered_rows = []
    for agent in agents:
        ordered_rows.extend(rows_by_id[agent.get_id()])
    pairwise = pd.DataFrame(ordered_rows)
    expected_rows = len(agents) * len(statements)
    if len(pairwise) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} pairwise rows, found {len(pairwise)}"
        )
    return pairwise, total_model_queries


def compute_capacities(
    statements: list[str], number_of_respondents: int
) -> tuple[list[int], list[int]]:
    word_counts = [count_words(statement) for statement in statements]
    total_words = sum(word_counts)
    if total_words <= 0:
        raise ValueError("Summary must contain at least one word")
    capacities = [
        math.ceil(word_count / total_words * number_of_respondents)
        for word_count in word_counts
    ]
    return word_counts, capacities


def match_respondents(
    pairwise: pd.DataFrame,
    respondent_ids: list[str],
    capacities: list[int],
    score_column: str,
) -> dict[str, int]:
    score_lists = {}
    for respondent_id in respondent_ids:
        respondent_rows = pairwise[
            pairwise["respondent_id"].eq(respondent_id)
        ].sort_values("statement_index")
        score_lists[respondent_id] = respondent_rows[score_column].tolist()

    groups = compute_agent_id_groups(score_lists, capacities)
    assignment = {
        respondent_id: statement_index
        for statement_index, group in enumerate(groups, start=1)
        for respondent_id in group
    }
    if set(assignment) != set(respondent_ids):
        raise RuntimeError("Matching did not assign every respondent exactly once")
    return assignment


def build_outputs(
    respondents: pd.DataFrame,
    pairwise: pd.DataFrame,
    agreement_assignment: dict[str, int],
    adjusted_assignment: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pairwise = pairwise.copy()
    pairwise["assigned_agreement_control"] = pairwise.apply(
        lambda row: agreement_assignment[row["respondent_id"]]
        == row["statement_index"],
        axis=1,
    )
    pairwise["assigned_specificity_adjusted"] = pairwise.apply(
        lambda row: adjusted_assignment[row["respondent_id"]]
        == row["statement_index"],
        axis=1,
    )

    indexed = pairwise.set_index(["respondent_id", "statement_index"])
    comparison_rows = []
    for respondent_id in respondents["respondent_id"]:
        agreement_statement = agreement_assignment[respondent_id]
        adjusted_statement = adjusted_assignment[respondent_id]
        agreement_row = indexed.loc[(respondent_id, agreement_statement)]
        adjusted_row = indexed.loc[(respondent_id, adjusted_statement)]
        adjusted_at_agreement_assignment = agreement_row["adjusted_utility"]
        final_adjusted_utility = adjusted_row["adjusted_utility"]
        direct_specificity_effect = (
            adjusted_at_agreement_assignment - agreement_row["agreement"]
        )
        rematching_effect = (
            final_adjusted_utility - adjusted_at_agreement_assignment
        )
        total_utility_change = (
            final_adjusted_utility - agreement_row["agreement"]
        )
        comparison_rows.append(
            {
                "respondent_id": respondent_id,
                "agreement_statement_index": agreement_statement,
                "agreement_utility_same_run": agreement_row["agreement"],
                "agreement_assignment_specificity": agreement_row["specificity"],
                "agreement_assignment_specificity_penalty": agreement_row[
                    "specificity_penalty"
                ],
                "adjusted_at_agreement_assignment": (
                    adjusted_at_agreement_assignment
                ),
                "specificity_statement_index": adjusted_statement,
                "specificity_assignment_agreement": adjusted_row["agreement"],
                "specificity": adjusted_row["specificity"],
                "specificity_penalty": adjusted_row["specificity_penalty"],
                "specificity_adjusted_utility": final_adjusted_utility,
                "direct_specificity_effect": direct_specificity_effect,
                "rematching_effect": rematching_effect,
                "total_utility_change": total_utility_change,
                # Backward-compatible alias; new analysis uses the explicit
                # direct/rematching/total columns above.
                "utility_change": total_utility_change,
                "assignment_changed": agreement_statement != adjusted_statement,
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    agreement_output = comparison[
        ["respondent_id", "agreement_utility_same_run"]
    ].rename(columns={"agreement_utility_same_run": "utility"})
    adjusted_output = comparison[
        ["respondent_id", "specificity_adjusted_utility"]
    ].rename(columns={"specificity_adjusted_utility": "utility"})
    return agreement_output, adjusted_output, pairwise, comparison


def write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def main() -> None:
    args = parse_args()
    if args.specificity_coeff < 0:
        raise ValueError("--specificity-coeff must be non-negative")
    if args.max_score_attempts <= 0:
        raise ValueError("--max-score-attempts must be positive")

    respondents = load_respondents(args.source)
    statements = load_fixed_summary(args.summary)
    word_counts, capacities = compute_capacities(statements, len(respondents))
    print(f"Loaded {len(respondents)} respondents")
    print(
        f"Fixed summary: {len(statements)} statements, "
        f"{sum(word_counts)} words"
    )
    print(f"Statement capacities: {capacities}")
    print(f"Specificity coefficient: {args.specificity_coeff:g}")

    agents = build_agents(
        respondents,
        model=args.model,
        specificity_coeff=args.specificity_coeff,
    )
    pairwise, model_queries = score_all_pairs(
        agents,
        statements,
        specificity_coeff=args.specificity_coeff,
        num_threads=args.num_threads,
        max_score_attempts=args.max_score_attempts,
    )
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

    agreement_path = write_csv(agreement, args.agreement_output)
    adjusted_path = write_csv(adjusted, args.adjusted_output)
    pairwise_path = write_csv(pairwise, args.pairwise_output)
    comparison_path = write_csv(comparison, args.comparison_output)

    metadata = {
        "source": str(args.source.expanduser().resolve()),
        "summary": str(args.summary.expanduser().resolve()),
        "model": args.model,
        "specificity_coeff": args.specificity_coeff,
        "max_score_attempts": args.max_score_attempts,
        "specificity_prompt_scale": (
            "LLM_SPECIFICITY_LEVELS_V1 (local correction for upstream "
            "FastAgent scale interpolation)"
        ),
        "formula": (
            "adjusted_utility = agreement - specificity_coeff * "
            "(6 - specificity) / 5"
        ),
        "respondents": len(respondents),
        "statements": statements,
        "statement_word_counts": word_counts,
        "statement_capacities": capacities,
        "pairwise_comparisons": len(pairwise),
        "minimum_local_model_queries": len(pairwise) * 2,
        "actual_local_model_queries": model_queries,
        "assignment_changes": int(comparison["assignment_changed"].sum()),
        "mean_agreement_utility_same_run": float(agreement["utility"].mean()),
        "mean_specificity_adjusted_utility": float(adjusted["utility"].mean()),
        "mean_direct_specificity_effect": float(
            comparison["direct_specificity_effect"].mean()
        ),
        "mean_rematching_effect": float(
            comparison["rematching_effect"].mean()
        ),
        "mean_total_utility_change": float(
            comparison["total_utility_change"].mean()
        ),
    }
    metadata_path = args.metadata_output.expanduser().resolve()
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Agreement control: {agreement_path}")
    print(f"Specificity-adjusted utility: {adjusted_path}")
    print(f"Pairwise audit: {pairwise_path}")
    print(f"Respondent comparison: {comparison_path}")
    print(f"Run metadata: {metadata_path}")


if __name__ == "__main__":
    main()
