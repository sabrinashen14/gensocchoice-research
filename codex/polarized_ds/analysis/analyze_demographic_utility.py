#!/usr/bin/env python3
"""Summarize matched participant utilities by demographic group and word budget.

Uses only the Python standard library. Run from any directory; defaults read
../results and write <issue>/budget_<N>.json next to this script.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
import tempfile


HERE = Path(__file__).resolve().parent
MISSING_VALUES = {"", "--"}
MISSING_GROUP = "(missing)"
MULTISELECT_ATTRIBUTES = {"religion", "ethnicity"}
NONRESPONSE_GROUPS = {MISSING_GROUP, "Prefer not to respond"}


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not required.issubset(header):
            raise ValueError(f"{path}: duplicate columns or missing {sorted(required - set(header))}")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed row width")
            rows.append(row)
    return rows


def file_info(path: Path) -> dict:
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def percentile(ordered: list[float], fraction: float) -> float | None:
    """Linear sample quantile, with position (n - 1) * fraction (type 7)."""
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(ids: list[str], scores: dict[str, float]) -> dict:
    ordered = sorted(scores[person] for person in ids if person in scores)
    return {
        "n_participants": len(ids),
        "n_scored": len(ordered),
        "n_excluded": len(ids) - len(ordered),
        "mean_utility": fmean(ordered) if ordered else None,
        "utility_p25": percentile(ordered, 0.25),
        "median_utility": percentile(ordered, 0.5),
        "utility_p75": percentile(ordered, 0.75),
        "min_utility": ordered[0] if ordered else None,
        "max_utility": ordered[-1] if ordered else None,
    }


def group_memberships(value: str, attribute: str) -> list[str]:
    value = value.strip()
    if value in MISSING_VALUES:
        return [MISSING_GROUP]
    if attribute in MULTISELECT_ATTRIBUTES:
        # A person selecting two religions contributes once to each religion.
        return sorted({part.strip() for part in value.split("|")
                       if part.strip() not in MISSING_VALUES}) or [MISSING_GROUP]
    return [value]


def compare_groups(groups: dict[str, dict], min_group_size: int) -> dict:
    eligible = {
        name: group["mean_utility"] for name, group in groups.items()
        if group["n_scored"] >= min_group_size and name not in NONRESPONSE_GROUPS
    }
    comparison = {
        "eligible_groups": sorted(eligible),
        "lowest_mean_group": None,
        "highest_mean_group": None,
        "mean_utility_gap": None,
    }
    if len(eligible) >= 2:
        low = min(eligible, key=lambda name: (eligible[name], name))
        high = max(eligible, key=lambda name: (eligible[name], name))
        comparison.update(
            lowest_mean_group=low, highest_mean_group=high,
            mean_utility_gap=eligible[high] - eligible[low],
        )
    return comparison


def load_participants(path: Path, issue: str, attributes: list[str]) -> dict[str, dict]:
    rows = read_csv(path, {
        "personal_id", "issue", "issue_label", "has_opinion", "exclusion_reason",
        *attributes,
    })
    participants = {}
    for row in rows:
        # Filter before indexing: identities are scoped to an issue.
        if row["issue"] != issue:
            continue
        person = row["personal_id"]
        if not person or person in participants:
            raise ValueError(f"{path}: missing or duplicate participant ID for {issue}")
        if row["has_opinion"].lower() not in {"true", "false"}:
            raise ValueError(f"{path}: invalid has_opinion value for {issue}")
        participants[person] = row
    if not participants:
        raise ValueError(f"{path}: no participants for {issue}")
    return participants


def load_utilities(cell: Path, issue: str, budget: int,
                   participants: dict[str, dict]) -> tuple[dict, dict[str, float]]:
    manifest_path, utilities_path = cell / "manifest.json", cell / "utilities.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["config"]
    if manifest["status"] != "complete" or config["budget"] != budget:
        raise ValueError(f"{cell}: expected a complete run for budget {budget}")
    if file_info(utilities_path)["sha256"] != manifest["output_sha256"]["utilities.csv"]:
        raise ValueError(f"{utilities_path}: checksum differs from the completed manifest")
    coefficient = float(config["specificity_coeff"])
    if not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
        raise ValueError(f"{cell}: specificity coefficient must be between zero and one")
    if not 0 < manifest["word_count"] <= budget:
        raise ValueError(f"{cell}: actual word count must be positive and within budget")
    rows = read_csv(utilities_path, {"personal_id", "issue", "budget", "utility", "assigned"})
    scores = {}
    for row in rows:
        if row["issue"] != issue or int(row["budget"]) != budget:
            raise ValueError(f"{utilities_path}: issue or budget does not match its directory")
        person = row["personal_id"]
        if person not in participants or person in scores:
            raise ValueError(f"{utilities_path}: unknown or duplicate participant ID")
        if row["assigned"].lower() != "true":
            raise ValueError(f"{utilities_path}: expected only final matched assignments")
        value = float(row["utility"])
        if not math.isfinite(value) or not 1 - coefficient <= value <= 6:
            raise ValueError(f"{utilities_path}: nonfinite or out-of-range utility")
        scores[person] = value
    expected = {person for person, row in participants.items()
                if row["has_opinion"].lower() == "true"}
    if set(scores) != expected or len(scores) != manifest["people"] or not scores:
        raise ValueError(f"{cell}: scored population must match all participants with opinions")
    return manifest, scores


def build_report(issue: str, budget: int, participants: dict[str, dict],
                 attributes: list[str], manifest: dict, scores: dict[str, float],
                 min_group_size: int) -> dict:
    overall = summarize(list(participants), scores)
    overall["exclusion_reasons"] = dict(sorted(Counter(
        row["exclusion_reason"] or "not_scored"
        for person, row in participants.items() if person not in scores
    ).items()))
    grouped, metadata = {}, {}
    for attribute in attributes:
        members = defaultdict(list)
        for person, row in participants.items():
            for group in group_memberships(row[attribute], attribute):
                members[group].append(person)
        missing = members.get(MISSING_GROUP, [])
        available = len(missing) < len(participants)
        groups = {}
        if available:
            for name, ids in sorted(members.items()):
                group = summarize(ids, scores)
                group["mean_difference_from_overall"] = (
                    group["mean_utility"] - overall["mean_utility"]
                    if group["mean_utility"] is not None else None
                )
                group["small_group"] = group["n_scored"] < min_group_size
                groups[name] = group
        grouped[attribute] = groups
        metadata[attribute] = {
            "status": "available" if available else "unavailable_in_prepared_data",
            "grouping": "multi_select_membership" if attribute in MULTISELECT_ATTRIBUTES
                        else "single_response_category",
            "n_missing_demographic": len(missing),
            "n_scored_missing_demographic": sum(person in scores for person in missing),
            "comparison": compare_groups(groups, min_group_size),
        }
    config = manifest["config"]
    return {
        "schema_version": 1,
        "issue_name": issue,
        "issue_label": next(iter(participants.values()))["issue_label"],
        "word_budget": budget,
        "actual_word_count": manifest["word_count"],
        "method": config["method"],
        "model": config["model"],
        "specificity_coeff": config["specificity_coeff"],
        "utility_definition": "Model-estimated 1–6 agreement at the final capacity-matched "
                              "statement, minus specificity_coeff * (6 - specificity) / 5 "
                              "when specificity_coeff > 0; higher utility is better.",
        "analysis_settings": {
            "unit": "One participant within this issue and word budget",
            "quantile_method": "Linear interpolation at (n - 1) * p (type 7)",
            "min_group_size_for_comparison": min_group_size,
            "small_group_definition": "n_scored < min_group_size_for_comparison",
            "missing_demographic_label": MISSING_GROUP,
            "excluded_comparison_labels": sorted(NONRESPONSE_GROUPS),
            "multi_select_attributes": sorted(MULTISELECT_ATTRIBUTES.intersection(attributes)),
            "interpretation": "Descriptive differences for one model run. Group means are "
                              "unadjusted for other attributes. Quartiles describe utility "
                              "distributions, not confidence intervals. Differences alone "
                              "do not establish demographic bias or statistical significance.",
        },
        "overall": overall,
        "attributes": grouped,
        "attribute_metadata": metadata,
    }


def analyze(results_root: Path, output_root: Path, issue: str = "campus_protests",
            budgets: list[int] | None = None, min_group_size: int = 10) -> list[Path]:
    if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", issue):
        raise ValueError("Issue must be a lowercase name such as campus_protests")
    if min_group_size < 1:
        raise ValueError("Minimum group size must be positive")
    dictionary_path = results_root / "column_dictionary.json"
    dictionary = json.loads(dictionary_path.read_text(encoding="utf-8"))
    attributes = dictionary["demographics"]
    if (not isinstance(attributes, list) or not attributes
            or not all(isinstance(name, str) and name for name in attributes)
            or len(set(attributes)) != len(attributes)):
        raise ValueError(f"{dictionary_path}: demographics must be a list of unique field names")
    participant_path = results_root / "participants_prepared.csv"
    participants = load_participants(participant_path, issue, attributes)
    if budgets is None:
        budgets = [int(path.name.removeprefix("budget_"))
                   for path in (results_root / issue).glob("budget_*")
                   if path.is_dir() and re.fullmatch(r"budget_[1-9][0-9]*", path.name)]
    if not budgets or min(budgets) < 1:
        raise ValueError(f"No positive word budgets found for {issue}")
    provenance = {
        "participants": file_info(participant_path),
        "column_dictionary": file_info(dictionary_path),
        "analysis_script": file_info(Path(__file__)),
    }
    # Validate every requested budget before writing any reports.
    reports = []
    for budget in sorted(set(budgets)):
        cell = results_root / issue / f"budget_{budget}"
        manifest, scores = load_utilities(cell, issue, budget, participants)
        report = build_report(issue, budget, participants, attributes, manifest,
                              scores, min_group_size)
        report["source_files"] = {
            **provenance,
            "utilities": file_info(cell / "utilities.csv"),
            "manifest": file_info(cell / "manifest.json"),
        }
        reports.append(report)
    output_dir = output_root / issue
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for report in reports:
        target = output_dir / f"budget_{report['word_budget']}.json"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir,
                                             suffix=".tmp", delete=False) as destination:
                temporary = Path(destination.name)
                json.dump(report, destination, indent=2, ensure_ascii=False, allow_nan=False)
                destination.write("\n")
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        paths.append(target)
    return paths


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", default="campus_protests")
    parser.add_argument("--results-root", type=Path, default=HERE.parent / "results")
    parser.add_argument("--output-root", type=Path, default=HERE)
    parser.add_argument("--budgets", type=int, nargs="+", help="Default: all issue budget directories")
    parser.add_argument("--min-group-size", type=int, default=10,
                        help="Minimum scored group size for mean-gap comparisons (default: 10)")
    args = parser.parse_args(argv)
    try:
        paths = analyze(args.results_root, args.output_root, args.issue,
                        args.budgets, args.min_group_size)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
