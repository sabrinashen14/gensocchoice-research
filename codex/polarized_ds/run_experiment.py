#!/usr/bin/env python3
"""Run word-budget PROSE experiments on all three Polarized Issues dialogues.

All new outputs, checkpoints, and local model request caches stay beside this
script. The PROSE loop uses the project's prompts and proportional support
rule, with arbitrary positive budgets, a bounded heuristic generative oracle,
and explicit final maximum-utility capacity matching.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import DEMOGRAPHIC_FIELDS, digest, file_hash, load_dataset
from PROSE.generate_scripts.calculate_baselines import (
    ADDITIONAL_DATA_PROMPT_TEMPLATE,
    CONTEXTLESS_ZERO_SHOT_BASELINE_PROMPT_TEMPLATE,
)
from PROSE.queries.prompts.fast_disc_query_prompts import (
    get_llm_approval_levels, get_prompt_disc, get_system_prompt_disc,
)
from PROSE.queries.prompts.fast_gen_query_prompts import get_system_prompt_fast_generator
from PROSE.utils.llm_tools import GPT
from PROSE.utils.logprobs_tools import get_visible_content_logprobs


VERSION = "polarized-prose-v1"
DEFAULT_DATA = REPO_ROOT / "polarized_issue_ds/polarized-issues-data"
DEFAULT_BUDGETS = [50, 100, 150, 200, 300]
LOG = logging.getLogger("polarized")


def atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def parse_rating(response: str, completion: dict) -> dict:
    """Expected 1--6 rating from the final-channel numeric token's logprobs."""
    try:
        visible = int(response.strip())
    except (ValueError, TypeError) as error:
        raise ValueError(f"Non-numeric rating: {response!r}") from error
    if visible not in range(1, 7):
        raise ValueError(f"Rating out of range: {visible}")
    entries = get_visible_content_logprobs(completion)
    numeric_entry = next(
        (entry for entry in entries if entry["token"].strip() == str(visible)), None
    )
    if numeric_entry is None:
        raise ValueError("No final-channel rating token with logprobs")
    probabilities = {}
    for item in numeric_entry["top_logprobs"]:
        token = item["token"].strip()
        if token in {"1", "2", "3", "4", "5", "6"}:
            probabilities[token] = probabilities.get(token, 0.0) + math.exp(item["logprob"])
    mass = sum(probabilities.values())
    if mass <= 0 or not math.isfinite(mass):
        raise ValueError("Missing finite in-range rating probability mass")
    score = sum(int(k) * p for k, p in probabilities.items()) / mass
    if not math.isfinite(score) or not 1 - 1e-10 <= score <= 6 + 1e-10:
        raise ValueError(f"Invalid expected rating: {score}")
    score = min(6., max(1., score))
    return {
        "score": score, "visible_rating": visible,
        "rating_probabilities": probabilities, "valid_probability_mass": mass,
    }


class LocalModel:
    """Thread-safe, durable request caching; failures are never valid scores."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.local = threading.local()
        self.path = args.output_root / "model_cache.sqlite3"
        self.config = {
            "version": VERSION, "model": args.model, "base_url": args.base_url,
            "reasoning_effort": "low", "temperature": 0, "seed": 0,
        }
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.close()
        self.llm = GPT(model=args.model, temperature=0)

    def connection(self):
        if not hasattr(self.local, "connection"):
            self.local.connection = sqlite3.connect(self.path, timeout=120)
        return self.local.connection

    def cached(self, key):
        row = self.connection().execute("SELECT value FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, key, value):
        connection = self.connection()
        with connection:
            connection.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False, allow_nan=False)),
            )

    def generate(self, messages: list[dict], *, max_tokens=4096) -> dict:
        key = digest([self.config, "generation", messages, max_tokens])
        if (saved := self.cached(key)) is not None:
            return saved
        last = None
        for seed, allowance in [(0, max_tokens), (1, max_tokens), (0, max_tokens * 2)]:
            try:
                text, completion, _ = self.llm.call(
                    messages=messages, max_tokens=allowance, openai_seed=seed,
                )
                if completion["choices"][0]["finish_reason"] != "stop":
                    raise ValueError("Truncated generation")
                result = {
                    "response": text, "messages": messages,
                    "usage": completion.get("usage"), "seed": seed,
                    "max_tokens": allowance, "request_key": key,
                }
                self.save(key, result)
                return result
            except Exception as error:
                last = error
                LOG.warning("Generation retry: %s", error)
        raise RuntimeError("Could not obtain a complete local generation") from last

    def rate(self, profile: str, statement: str, kind: str = "agreement_v1") -> dict:
        messages = [
            {"role": "system", "content": get_system_prompt_disc(kind).format(
                min_approval_level=1, max_approval_level=6,
            )},
            {"role": "user", "content": get_prompt_disc(kind).format(
                data=profile, statement=statement,
                str_approval_levels=str(get_llm_approval_levels(kind)),
                min_approval_level=1, max_approval_level=6,
            )},
        ]
        key = digest([self.config, "expected_rating_top20", messages])
        if (saved := self.cached(key)) is not None:
            return saved
        last = None
        attempts = [(0, 256), (1, 256), (2, 256), (0, 512), (0, 1024)]
        for attempt, (seed, allowance) in enumerate(attempts, 1):
            try:
                text, completion, _ = self.llm.call(
                    messages=messages, logprobs=True, top_logprobs=20,
                    max_tokens=allowance, openai_seed=seed,
                )
                result = parse_rating(text, completion)
                result.update(
                    seed=seed, attempts=attempt, max_tokens=allowance,
                    usage=completion.get("usage"), request_key=key,
                )
                self.save(key, result)
                return result
            except Exception as error:
                last = error
                LOG.warning("Rating retry %s/%s (%s): %s", attempt, len(attempts), kind, error)
        raise RuntimeError("No valid model rating after all retries") from last


def parse_slate(text: str, budget: int) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or not all(line.startswith("- ") for line in lines):
        raise ValueError("Expected a strict '- ' bullet list")
    statements = [line[2:].strip() for line in lines]
    if any(not s for s in statements) or len(set(statements)) != len(statements):
        raise ValueError("Empty or duplicate summary statements")
    words = sum(len(statement.split()) for statement in statements)
    if not 1 <= words <= budget:
        raise ValueError(f"Summary has {words} words, budget is {budget}")
    return statements


def generate_seed(model: LocalModel, profiles: pd.DataFrame, info: dict, budget: int) -> dict:
    opinions = "\n".join(f"- {s}" for s in profiles.compact_opinion)
    questions = json.dumps(info["questions"], ensure_ascii=False)
    messages = [
        {"role": "system", "content": CONTEXTLESS_ZERO_SHOT_BASELINE_PROMPT_TEMPLATE.format(
            topic=info["label"], word_budget=budget,
        )},
        {"role": "user", "content": (
            "Question key for the anonymized responses below:\n" + questions + "\n\n" +
            ADDITIONAL_DATA_PROMPT_TEMPLATE.format(user_opinions_list_str=opinions)
        )},
    ]
    logs = []
    for attempt in range(3):
        result = model.generate(messages)
        logs.append(result)
        try:
            statements = parse_slate(result["response"], budget)
            return {"statements": statements, "generations": logs}
        except ValueError as error:
            messages = messages + [
                {"role": "assistant", "content": result["response"]},
                {"role": "user", "content": (
                    f"Format/length check: {error}. Rewrite the slate as '- ' bullets only. "
                    f"All statements together must have at most {budget} whitespace-separated "
                    f"words. Aim for {max(1, int(budget * .9))}-{budget} words. "
                    "Preserve the distinct stances and proportional lengths."
                )},
            ]
    raise RuntimeError(f"Cannot generate a valid {budget}-word seed slate")


def score_statements(model, profiles, statements, coeff, workers) -> tuple[np.ndarray, pd.DataFrame]:
    """Score all pairs, with already validated requests reused across budgets."""
    kinds = ["agreement_v1"] + (["specificity_v1"] if coeff else [])
    matrix = np.zeros((len(profiles), len(statements)))
    rows = {}
    tasks = []
    for i, profile in enumerate(profiles.itertuples(index=False)):
        for j, statement in enumerate(statements):
            for kind in kinds:
                tasks.append((i, j, kind, profile.opinion_data, statement))
    finished = 0
    started = time.monotonic()
    next_update = started + 30
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(model.rate, text, statement, kind): (i, j, kind)
            for i, j, kind, text, statement in tasks
        }
        for future in as_completed(futures):
            i, j, kind = futures[future]
            result = future.result()
            row = rows.setdefault((i, j), {
                "personal_id": profiles.iloc[i].personal_id,
                "statement_index": j + 1, "statement": statements[j],
            })
            name = kind.removesuffix("_v1")
            row[name] = result["score"]
            row[f"{name}_visible_rating"] = result["visible_rating"]
            row[f"{name}_attempts"] = result["attempts"]
            row[f"{name}_request_key"] = result["request_key"]
            finished += 1
            if time.monotonic() >= next_update or finished == len(tasks):
                LOG.info("Ratings %d/%d (%.1fs)", finished, len(tasks), time.monotonic() - started)
                next_update = time.monotonic() + 30
    ordered = []
    for i in range(len(profiles)):
        for j in range(len(statements)):
            row = rows[i, j]
            row["pair_utility"] = row["agreement"] - coeff * (6 - row.get("specificity", 6)) / 5
            matrix[i, j] = row["pair_utility"]
            ordered.append(row)
    return matrix, pd.DataFrame(ordered)


def choose_candidate(statements, scores, uncovered, selected, budget, used_words, threshold):
    """PROSE support rule: ceil(cost * original_population / total_budget)."""
    valid = []
    for j, statement in enumerate(statements):
        cost = len(statement.split())
        if j in selected or used_words + cost > budget:
            continue
        supporters = [i for i in uncovered if scores[i, j] >= threshold]
        required = math.ceil(cost * scores.shape[0] / budget)
        if len(supporters) >= required:
            valid.append((j, supporters, required))
    if not valid:
        return None
    return max(valid, key=lambda item: (
        len(item[1]), sum(scores[i, item[0]] for i in item[1]), -item[0]
    ))


def generate_targeted(model, profiles, info, indices, target_words):
    messages = [
        {"role": "system", "content": get_system_prompt_fast_generator("v3_very_high_detail").format(
            target_budget=target_words,
        )},
        {"role": "user", "content": (
            f"Topic: {info['label']}\nQuestion key: " + json.dumps(info["questions"]) +
            "\nUser information:\n" + "\n".join(
                f"User {n + 1}: {profiles.iloc[i].compact_opinion}" for n, i in enumerate(indices)
            ) + "\nNow write the opinion."
        )},
    ]
    for _ in range(3):
        result = model.generate(messages, max_tokens=2048)
        response = result["response"]
        if "<opinion>" in response and "</opinion>" in response:
            statement = response.split("<opinion>", 1)[1].split("</opinion>", 1)[0].strip()
            if 1 <= len(statement.split()) <= target_words:
                return statement, result
        messages += [
            {"role": "assistant", "content": response},
            {"role": "user", "content": f"Rewrite as <opinion>one stance</opinion>, using at most {target_words} words."},
        ]
    raise RuntimeError(f"Targeted generator exceeded {target_words} words or returned invalid XML")


def generate_prose(model, profiles, info, budget, seed, args):
    """Iterative threshold/support selection with a bounded local query oracle.

    TF-IDF neighborhoods replace the original dataset-specific LLM tags. The
    oracle reuses seed candidates and cached targeted generations. Finite oracle
    search means this run does not certify the paper's ideal-query guarantees.
    """
    statements = list(seed["statements"])
    scores, _ = score_statements(model, profiles, statements, args.specificity_coeff, args.workers)
    similarities = (
        TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=8000)
        .fit_transform(profiles.opinion_data).toarray()
    )
    similarities = similarities @ similarities.T
    uncovered = list(range(len(profiles)))
    selected, trace, generations, attempted = [], [], [], set()
    used_words = 0
    schedule = sorted({max(4, budget // n) for n in [2, 4, 8]}, reverse=True)
    for threshold in [5.5, 5, 4.5, 4, 3.5, 3, 2, 1, 0]:
        while uncovered and used_words < budget:
            chosen = choose_candidate(statements, scores, uncovered, selected, budget, used_words, threshold)
            if chosen is not None:
                j, supporters, required = chosen
                covered = sorted(supporters, key=lambda i: (-scores[i, j], i))[:required]
                used_words += len(statements[j].split())
                selected.append(j)
                uncovered = [i for i in uncovered if i not in set(covered)]
                trace.append({
                    "statement": statements[j], "threshold": threshold,
                    "word_count": len(statements[j].split()),
                    "required_support": required, "available_support": len(supporters),
                    "covered_personal_ids": profiles.iloc[covered].personal_id.tolist(),
                    "remaining_people": len(uncovered), "words_used": used_words,
                })
                LOG.info("PROSE accepted %d words at %.1f; %d/%d words, %d uncovered",
                         len(statements[j].split()), threshold, used_words, budget, len(uncovered))
                continue
            # An oracle call does not depend on threshold: each neighborhood /
            # target-length combination is tried once, then reused at lower levels.
            if len(generations) >= args.max_oracle_calls:
                break
            eligible = [s for s in schedule if s <= budget - used_words
                        and math.ceil(s * len(profiles) / budget) <= len(uncovered)
                        and (tuple(uncovered), s) not in attempted]
            if not eligible:
                break
            target = eligible[0]
            attempted.add((tuple(uncovered), target))
            group_size = min(len(uncovered), max(2, math.ceil(target * len(profiles) / budget)))
            # Most cohesive neighborhood of the proportional target size.
            center = max(uncovered, key=lambda i: np.sort(similarities[i, uncovered])[-group_size:].sum())
            neighbors = sorted(uncovered, key=lambda i: (-similarities[center, i], i))[:group_size]
            statement, generation = generate_targeted(model, profiles, info, neighbors, target)
            generations.append({
                "target_words": target, "statement": statement,
                "personal_ids": profiles.iloc[neighbors].personal_id.tolist(),
                "generation": generation,
            })
            if statement not in statements:
                extra, _ = score_statements(model, profiles, [statement], args.specificity_coeff, args.workers)
                statements.append(statement)
                scores = np.column_stack([scores, extra[:, 0]])
    if not selected:
        raise RuntimeError("PROSE found no statement meeting proportional support")
    return [statements[j] for j in selected], {
        "selection_trace": trace, "targeted_generations": generations,
        "candidate_statements": statements, "uncovered_after_selection": len(uncovered),
        "oracle_call_limit": args.max_oracle_calls,
        "oracle_limit_reached": len(generations) >= args.max_oracle_calls,
    }


def match_utilities(profiles, statements, scores, pairwise):
    counts = [len(s.split()) for s in statements]
    capacities = [math.ceil(c / sum(counts) * len(profiles)) for c in counts]
    slots = np.repeat(np.arange(len(statements)), capacities)
    rows, columns = linear_sum_assignment(scores[:, slots], maximize=True)
    assignment = dict(zip(rows.tolist(), slots[columns].tolist()))
    if set(assignment) != set(range(len(profiles))):
        raise RuntimeError("Capacity matching did not assign each person exactly once")
    pairwise = pairwise.copy()
    pairwise["assigned"] = [
        assignment[i] == j for i in range(len(profiles)) for j in range(len(statements))
    ]
    matched = pairwise.loc[pairwise.assigned].copy()
    matched = matched.rename(columns={"pair_utility": "utility"})
    matched["statement_word_count"] = matched.statement_index.map(dict(enumerate(counts, 1)))
    matched["statement_capacity"] = matched.statement_index.map(dict(enumerate(capacities, 1)))
    if len(matched) != len(profiles) or matched.personal_id.duplicated().any():
        raise RuntimeError("Invalid respondent matching")
    return matched, pairwise, capacities


def validate_cell(cell, config, ids):
    try:
        manifest = json.loads((cell / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest["config"] != config:
            return False
        for name, checksum in manifest["output_sha256"].items():
            if file_hash(cell / name) != checksum:
                return False
        statements = parse_slate((cell / "summary.txt").read_text(), config["budget"])
        utility = pd.read_csv(cell / "utilities.csv")
        pairwise = pd.read_csv(cell / "pairwise_scores.csv")
        if set(utility.personal_id) != set(ids) or len(utility) != len(ids):
            return False
        if len(pairwise) != len(ids) * len(statements):
            return False
        if pairwise.duplicated(["personal_id", "statement_index"]).any():
            return False
        if not utility.utility.between(1 - config["specificity_coeff"], 6).all():
            return False
        if not pairwise.agreement.between(1, 6).all():
            return False
        return True
    except (OSError, ValueError, KeyError, AttributeError):
        return False


def run_cell(model, profiles, info, budget, args):
    cell = args.output_root / info["issue"] / f"budget_{budget}"
    config = {
        "version": VERSION, "budget": budget, "model": args.model,
        "base_url": args.base_url, "method": args.method,
        "specificity_coeff": args.specificity_coeff,
        "max_oracle_calls": args.max_oracle_calls,
        "profile_hash": digest(profiles[["personal_id", "opinion_data", "compact_opinion"]].to_dict("records")),
        "source_files": info["source_files"], "reasoning_effort": "low",
        "temperature": 0, "top_logprobs": 20,
        "implementation_sha256": {p.name: file_hash(p) for p in [Path(__file__), HERE / "data.py"]},
    }
    ids = profiles.personal_id.tolist()
    if validate_cell(cell, config, ids):
        LOG.info("Validated completed cell: %s / %s", info["issue"], budget)
        return cell
    started = time.monotonic()
    atomic_json(cell / "manifest.json", {"status": "running", "config": config})
    LOG.info("Starting %s / budget %d (%d participants)", info["issue"], budget, len(profiles))
    seed = generate_seed(model, profiles, info, budget)
    atomic_json(cell / "seed_generation.json", seed)
    if args.method == "prose":
        statements, generation = generate_prose(model, profiles, info, budget, seed, args)
    else:
        statements, generation = seed["statements"], {"method": "zero_shot_proportional_baseline"}
    atomic_text(cell / "summary.txt", "\n".join(f"- {s}" for s in statements) + "\n")
    atomic_json(cell / "generation.json", generation)
    scores, pairs = score_statements(model, profiles, statements, args.specificity_coeff, args.workers)
    matched, pairs, capacities = match_utilities(profiles, statements, scores, pairs)
    matched.insert(1, "issue", info["issue"])
    matched.insert(2, "budget", budget)
    atomic_csv(cell / "utilities.csv", matched)
    atomic_csv(cell / "pairwise_scores.csv", pairs)
    names = ["summary.txt", "generation.json", "seed_generation.json", "utilities.csv", "pairwise_scores.csv"]
    manifest = {
        "status": "complete", "config": config,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "people": len(profiles), "statements": len(statements),
        "word_count": sum(len(s.split()) for s in statements),
        "statement_capacities": capacities,
        "mean_utility": float(matched.utility.mean()),
        "output_sha256": {name: file_hash(cell / name) for name in names},
    }
    atomic_json(cell / "manifest.json", manifest)
    if not validate_cell(cell, config, ids):
        raise RuntimeError(f"Cell failed final validation: {cell}")
    LOG.info("Completed %s / %d: %d words, mean utility %.4f (%.1fs)",
             info["issue"], budget, manifest["word_count"], manifest["mean_utility"], manifest["elapsed_seconds"])
    return cell


def assemble_results(participants, cells, args):
    wide = participants.copy()
    wide = wide.drop(columns=["compact_opinion"])
    for budget in args.budgets:
        wide[f"utility_budget_{budget}"] = np.nan
        wide[f"assigned_statement_budget_{budget}"] = pd.Series(index=wide.index, dtype="object")
    long_frames, overview = [], []
    for cell in cells:
        manifest = json.loads((cell / "manifest.json").read_text())
        budget = manifest["config"]["budget"]
        utility = pd.read_csv(cell / "utilities.csv")
        keys = pd.MultiIndex.from_frame(wide[["personal_id", "issue"]])
        by_person = utility.set_index(["personal_id", "issue"])
        values = pd.Series(keys.map(by_person.utility), index=wide.index)
        assigned = pd.Series(keys.map(by_person.statement), index=wide.index)
        wide[f"utility_budget_{budget}"] = wide[f"utility_budget_{budget}"].fillna(values)
        wide[f"assigned_statement_budget_{budget}"] = wide[f"assigned_statement_budget_{budget}"].fillna(assigned)
        demographics = participants.drop(columns=["compact_opinion"])
        merged = utility.merge(demographics, on=["personal_id", "issue"], how="left", validate="one_to_one")
        long_frames.append(merged)
        overview.append({
            "issue": utility.issue.iloc[0], "budget": budget,
            "method": args.method, "specificity_coeff": args.specificity_coeff,
            "modeled_people": len(utility), "word_count": manifest["word_count"],
            "statements": manifest["statements"], "mean_utility": float(utility.utility.mean()),
            "median_utility": float(utility.utility.median()),
            "min_utility": float(utility.utility.min()), "max_utility": float(utility.utility.max()),
            "elapsed_seconds": manifest["elapsed_seconds"],
        })
    first = ["personal_id", "issue"] + [f"utility_budget_{b}" for b in args.budgets]
    wide = wide[first + [c for c in wide if c not in first]]
    atomic_csv(args.output_root / "final_results.csv", wide)
    atomic_csv(args.output_root / "final_results_long.csv", pd.concat(long_frames, ignore_index=True))
    atomic_csv(args.output_root / "issue_budget_summary.csv", pd.DataFrame(overview))
    return wide


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    parser.add_argument("--budgets", nargs="+", type=int, default=DEFAULT_BUDGETS)
    parser.add_argument("--method", choices=["prose", "baseline"], default="prose")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--specificity-coeff", type=float, default=0)
    parser.add_argument("--max-oracle-calls", type=int, default=6)
    parser.add_argument("--issue", choices=list(FIRST_ISSUES), action="append")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--wait-for-model", type=int, default=300,
                        help="Seconds to allow the local model server to start.")
    args = parser.parse_args(argv)
    args.budgets = sorted(set(args.budgets))
    if not args.budgets or min(args.budgets) <= 0 or args.workers <= 0 or args.max_oracle_calls < 0:
        parser.error("Budgets and workers must be positive; oracle calls must be nonnegative")
    if not math.isfinite(args.specificity_coeff) or not 0 <= args.specificity_coeff <= 1:
        parser.error("Specificity coefficient must be between zero and one")
    args.output_root = args.output_root.resolve()
    if not args.output_root.is_relative_to(HERE):
        parser.error("All experiment outputs must be under codex/polarized_ds")
    if urlparse(args.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Only a local model endpoint is supported")
    return args


FIRST_ISSUES = ("campus_protests", "foreign_intervention", "right_to_assemble")


def main(argv=None):
    args = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock = (args.output_root / "experiment.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"Another experiment is using {args.output_root}") from error
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(args.output_root / "run.log"),
    ])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.environ["GSS_LLM_BASE_URL"] = args.base_url
    os.environ["GSS_LLM_MODEL"] = args.model
    os.environ["GSS_REASONING_EFFORT"] = "low"
    participants, metadata = load_dataset(args.data_root)
    if args.issue:
        participants = participants.loc[participants.issue.isin(args.issue)].copy().reset_index(drop=True)
        metadata = {k: v for k, v in metadata.items() if k in args.issue}
    atomic_csv(args.output_root / "participants_prepared.csv", participants)
    atomic_json(args.output_root / "dataset_manifest.json", metadata)
    atomic_json(args.output_root / "column_dictionary.json", {
        "personal_id": "Original Remesh Participant Id; join using (personal_id, issue).",
        "utility_budget_N": "Expected 1--6 agreement rating at the capacity-matched summary statement. With specificity_coeff>0: agreement - coeff * (6-specificity)/5.",
        "missing_utility": "No open-ended response; these participants remain in the wide export with an exclusion reason.",
        "demographics": DEMOGRAPHIC_FIELDS,
        "demographic_missingness": "Blank means unavailable in that issue or missing in the export; no demographic attributes are inferred.",
        "raw_columns": "raw:: columns preserve every original participant-export field, including repeated fields with __N suffixes.",
        "age_range": "Original categories retained; bins differ across issues.",
        "political_viewpoint": "Ideology from Right to assemble; distinct from party affiliation.",
        "religion_and_ethnicity": "Pipe-separated multi-select values and separate 0/1 indicators; blank indicators mean the question was not asked in that issue.",
        "unit": "Each person contributes one opinion profile, irrespective of number of responses.",
        "method": "Iterative PROSE proportional-support selection, a zero-shot seed pool, TF-IDF neighborhood targeted generation, a bounded oracle, then maximum-utility matching with ceil(word_share * N) capacities. No ideal-oracle representation guarantee is claimed.",
    })
    LOG.info("Prepared %d person/issue rows; %d with opinion text", len(participants), participants.has_opinion.sum())
    for info in metadata.values():
        LOG.info("%s: %d participants; %d modeled", info["label"], info["participant_count"], info["modeled_count"])
    if args.prepare_only:
        return 0
    model = LocalModel(args)
    deadline = time.monotonic() + args.wait_for_model
    while True:
        try:
            listed = model.llm.client.with_options(timeout=5, max_retries=0).models.list()
            break
        except Exception:
            if time.monotonic() >= deadline:
                raise
            LOG.info("Waiting for the local vLLM server to finish loading")
            time.sleep(10)
    if args.model not in {m.id for m in listed.data}:
        raise RuntimeError(f"Requested model not served: {args.model}")
    cells = []
    for issue, info in metadata.items():
        profiles = participants.loc[participants.issue.eq(issue) & participants.has_opinion].reset_index(drop=True)
        for budget in args.budgets:
            cells.append(run_cell(model, profiles, info, budget, args))
            atomic_json(args.output_root / "progress.json", {
                "completed_cells": len(cells), "total_cells": len(metadata) * len(args.budgets),
                "latest_cell": str(cells[-1]), "updated_at": datetime.now(timezone.utc).isoformat(),
            })
    wide = assemble_results(participants, cells, args)
    expected = participants.has_opinion.sum() * len(args.budgets)
    actual = wide[[f"utility_budget_{b}" for b in args.budgets]].notna().sum().sum()
    if actual != expected:
        raise RuntimeError(f"Final completeness check failed: {actual} != {expected}")
    atomic_json(args.output_root / "experiment_manifest.json", {
        "status": "complete", "version": VERSION, "method": args.method,
        "model": args.model, "budgets": args.budgets,
        "specificity_coeff": args.specificity_coeff,
        "participant_issue_rows": len(wide), "modeled_rows": int(participants.has_opinion.sum()),
        "completed_cells": len(cells), "completed_at": datetime.now(timezone.utc).isoformat(),
        "outputs": {name: file_hash(args.output_root / name) for name in [
            "final_results.csv", "final_results_long.csv", "issue_budget_summary.csv",
        ]},
    })
    LOG.info("All %d cells complete. Final results: %s", len(cells), args.output_root / "final_results.csv")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        LOG.exception("Experiment stopped; validated request cache and completed cells can be resumed")
        raise
