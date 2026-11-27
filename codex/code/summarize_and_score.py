#!/usr/bin/env python3
"""Generate a proportional 60-word summary and respondent utilities.

This script uses this repository's zero-shot proportional slate prompt,
FastAgent agreement query, and capacity-constrained matching implementation.
All model requests go through PROSE.utils.llm_tools, which only permits a
loopback OpenAI-compatible endpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PROSE.generate_scripts import calculate_baselines
from PROSE.queries.fast_queries import FastAgent
from PROSE.utils.helper_functions import count_words
from PROSE.utils.llm_tools import DEFAULT_MODEL, GPT


DEFAULT_INPUT = (
    REPO_ROOT.parent / "DEBATE_LLM/codex/result/deep_result/res5.csv"
)
DEFAULT_OUTPUT = REPO_ROOT / "codex/result/res5_utility.csv"
DEFAULT_SUMMARY_OUTPUT = REPO_ROOT / "codex/result/res5_summary.txt"


class AgreementOnlyAgent(FastAgent):
    """FastAgent utility without the unused specificity request.

    With specificity_coeff=0, FastAgent's returned utility is exactly its
    agreement score. Skipping specificity therefore preserves the utility
    definition while halving local model requests.
    """

    def get_approval(self, statement: str):
        return self._make_query(statement, self.prompt_type)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a proportional opinion summary and one utility per respondent."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT
    )
    parser.add_argument("--id-column", default="respondent_id")
    parser.add_argument("--text-column", default="initial_response")
    parser.add_argument("--topic-column", default="topic")
    parser.add_argument(
        "--topic",
        default=None,
        help="Explicit topic; required only when the CSV has multiple topics.",
    )
    parser.add_argument("--word-budget", type=int, default=60)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--max-generation-attempts", type=int, default=3)
    return parser.parse_args()


def load_respondents(args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path, dtype=str)
    required_columns = {args.id_column, args.text_column}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Input CSV is missing required columns: {sorted(missing_columns)}"
        )

    selected = df[[args.id_column, args.text_column]].copy()
    selected.columns = ["respondent_id", "data"]
    selected["respondent_id"] = selected["respondent_id"].str.strip()
    selected["data"] = selected["data"].str.strip()

    if selected.isna().any().any() or selected.eq("").any().any():
        raise ValueError("respondent_id and response text must be non-empty")
    if selected["respondent_id"].duplicated().any():
        duplicate_ids = selected.loc[
            selected["respondent_id"].duplicated(), "respondent_id"
        ].tolist()
        raise ValueError(f"respondent_id values must be unique: {duplicate_ids}")

    if args.topic:
        topic = args.topic.strip()
    else:
        if args.topic_column not in df.columns:
            raise ValueError(
                f"Topic column {args.topic_column!r} is missing; pass --topic"
            )
        topics = df[args.topic_column].dropna().str.strip()
        topics = [topic for topic in topics.unique().tolist() if topic]
        if len(topics) != 1:
            raise ValueError(
                f"Expected exactly one topic, found {len(topics)}; pass --topic"
            )
        topic = topics[0]

    if not topic:
        raise ValueError("Topic must be non-empty")

    return selected, topic


def generate_summary(
    *,
    topic: str,
    responses: list[str],
    word_budget: int,
    model: str,
    max_attempts: int,
    verbose: bool = True,
) -> list[str]:
    if word_budget <= 0:
        raise ValueError("word budget must be positive")
    if max_attempts <= 0:
        raise ValueError("max generation attempts must be positive")

    # calculate_baselines.get_zero_shot_baseline uses this module-level client.
    # Replace it explicitly so the CLI's --model and deterministic temperature
    # are honored.
    calculate_baselines.llm = GPT(model=model, temperature=0)

    statements, initial_logs = calculate_baselines.get_zero_shot_baseline(
        topic=topic,
        word_budget=word_budget,
        user_opinions=responses,
    )
    statements = [statement.strip() for statement in statements if statement.strip()]
    if not statements:
        raise RuntimeError("Local model returned an empty summary")

    raw_response = ""
    if initial_logs and isinstance(initial_logs[0], dict):
        raw_response = str(initial_logs[0].get("response", "")).strip()
    raw_lines = [line for line in raw_response.splitlines() if line.strip()]
    valid_bullet_structure = bool(raw_lines) and all(
        line.startswith("- ") and line[2:].strip() for line in raw_lines
    )

    last_word_count = sum(count_words(statement) for statement in statements)
    if verbose:
        print(
            f"Summary attempt 1: {len(statements)} statements, "
            f"{last_word_count}/{word_budget} words"
        )
    if last_word_count <= word_budget and valid_bullet_structure:
        return statements

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "ProportionalSummary",
            "schema": {
                "type": "object",
                "properties": {
                    "statements": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    }
                },
                "required": ["statements"],
                "additionalProperties": False,
            },
        },
    }
    compression_llm = GPT(model=model, temperature=0)
    target_minimum = max(1, math.floor(word_budget * 0.8))
    target_maximum = word_budget

    last_format_error = "initial response was not a strict bullet list"
    for attempt in range(2, max_attempts + 1):
        draft = "\n".join(f"- {statement}" for statement in statements)
        response, _, _ = compression_llm.call(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite a proportional opinion slate under a strict total "
                        "English word budget. Preserve the major distinct viewpoints "
                        "and make statement lengths roughly reflect their prevalence. "
                        "Each statement must express one clear stance. Return JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Topic: {topic}\n"
                        f"The draft below has {last_word_count} words. Rewrite it so "
                        f"all strings combined contain at most {word_budget} whitespace-"
                        "separated English words. Aim for "
                        f"{target_minimum}-{target_maximum} words.\n\nDraft:\n{draft}"
                    ),
                },
            ],
            response_format=response_format,
            max_tokens=1024,
        )
        try:
            response_json = json.loads(response)
            raw_statements = response_json["statements"]
            if not isinstance(raw_statements, list) or not all(
                isinstance(statement, str) for statement in raw_statements
            ):
                raise TypeError("statements must be an array of strings")
            candidate_statements = [
                statement.strip().removeprefix("- ").strip()
                for statement in raw_statements
                if statement.strip()
            ]
            if not candidate_statements:
                raise ValueError("compressed summary is empty")
            if any(
                "\n" in statement or "\r" in statement
                for statement in candidate_statements
            ):
                raise ValueError("compressed summary contains a multi-line item")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            last_format_error = str(error)
            if verbose:
                print(f"Summary attempt {attempt}: invalid structure ({error})")
            continue

        statements = candidate_statements

        last_word_count = sum(count_words(statement) for statement in statements)
        if verbose:
            print(
                f"Summary attempt {attempt}: {len(statements)} statements, "
                f"{last_word_count}/{word_budget} words"
            )
        if last_word_count <= word_budget:
            return statements
        last_format_error = (
            f"summary contained {last_word_count}/{word_budget} words"
        )

    raise RuntimeError(
        "Local model did not satisfy the summary format and word-budget "
        f"contract after {max_attempts} attempts (last count: "
        f"{last_word_count}/{word_budget}; last issue: {last_format_error})"
    )


def build_agents(
    respondents: pd.DataFrame,
    *,
    model: str,
) -> list[AgreementOnlyAgent]:
    agents = []
    for row in respondents.itertuples(index=False):
        agent = AgreementOnlyAgent(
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


def save_outputs(
    *,
    respondents: pd.DataFrame,
    utilities: dict[str, float],
    statements: list[str],
    topic: str,
    word_budget: int,
    output_path: Path,
    summary_output_path: Path,
) -> None:
    missing_ids = set(respondents["respondent_id"]).difference(utilities)
    if missing_ids:
        raise RuntimeError(f"Missing utilities for respondents: {sorted(missing_ids)}")

    result_df = pd.DataFrame(
        {
            "respondent_id": respondents["respondent_id"],
            "utility": respondents["respondent_id"].map(utilities),
        }
    )
    if result_df["utility"].isna().any():
        raise RuntimeError("Utility output contains missing values")
    if not result_df["utility"].map(math.isfinite).all():
        raise RuntimeError("Utility output contains non-finite values")

    output_path = output_path.expanduser().resolve()
    summary_output_path = summary_output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)

    # The requested result CSV deliberately contains exactly these two columns.
    result_df.to_csv(output_path, index=False)

    actual_words = sum(count_words(statement) for statement in statements)
    summary_lines = [
        f"Topic: {topic}",
        f"Word budget: {word_budget}",
        f"Actual words: {actual_words}",
        "",
        *[f"- {statement}" for statement in statements],
        "",
    ]
    summary_output_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"Utility CSV: {output_path}")
    print(f"Summary text: {summary_output_path}")


def main() -> None:
    args = parse_args()
    respondents, topic = load_respondents(args)
    print(f"Loaded {len(respondents)} respondents")
    print(f"Topic: {topic}")

    statements = generate_summary(
        topic=topic,
        responses=respondents["data"].tolist(),
        word_budget=args.word_budget,
        model=args.model,
        max_attempts=args.max_generation_attempts,
    )

    print("Generated proportional summary:")
    for statement in statements:
        print(f"- {statement}")

    agents = build_agents(respondents, model=args.model)
    utilities, _ = calculate_baselines.compute_matching_and_approval(
        slate=statements,
        agents=agents,
        num_threads=args.num_threads,
    )

    save_outputs(
        respondents=respondents,
        utilities=utilities,
        statements=statements,
        topic=topic,
        word_budget=args.word_budget,
        output_path=args.output,
        summary_output_path=args.summary_output,
    )


if __name__ == "__main__":
    main()
