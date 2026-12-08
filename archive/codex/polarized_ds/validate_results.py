#!/usr/bin/env python3
"""Independently verify the final exports and every completed budget cell."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DEMOGRAPHIC_FIELDS, file_hash, load_dataset
from run_experiment import DEFAULT_DATA, HERE, atomic_json, parse_slate


def resolve_source(recorded: str, data_root: Path) -> Path:
    """Relocate archived input paths without changing their recorded hashes."""
    original = Path(recorded)
    if original.is_file():
        return original
    parts = original.parts
    marker = "polarized-issues-data"
    if parts.count(marker) != 1:
        raise ValueError(f"Cannot relocate source path: {recorded}")
    suffix = parts[parts.index(marker) + 1:]
    root = data_root.resolve()
    candidate = root.joinpath(*suffix).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise FileNotFoundError(f"Archived source is unavailable: {recorded}")
    return candidate


def verify(root: Path, data_root: Path = DEFAULT_DATA) -> dict:
    manifest = json.loads((root / "experiment_manifest.json").read_text())
    assert manifest["status"] == "complete", "Experiment is incomplete"
    for name, expected in manifest["outputs"].items():
        assert file_hash(root / name) == expected, f"Final hash mismatch: {name}"
    source, _ = load_dataset(data_root)
    wide = pd.read_csv(root / "final_results.csv", keep_default_na=False)
    long = pd.read_csv(root / "final_results_long.csv", keep_default_na=False)
    overview = pd.read_csv(root / "issue_budget_summary.csv")
    keys = ["personal_id", "issue"]
    assert not wide.duplicated(keys).any()
    assert not long.duplicated(keys + ["budget"]).any()
    issues = set(wide.issue)
    source = source.loc[source.issue.isin(issues)]
    assert set(map(tuple, wide[keys].values)) == set(map(tuple, source[keys].values))
    original = source.set_index(keys)
    observed = wide.set_index(keys)
    for field in DEMOGRAPHIC_FIELDS:
        for key, value in original[field].items():
            assert observed.loc[key, field] == ("" if pd.isna(value) else value), f"Demographic mismatch: {field} {key}"
    assert len(long) == int(source.has_opinion.sum()) * len(manifest["budgets"])
    cells = []
    for issue in sorted(issues):
        ids = set(source.loc[source.issue.eq(issue) & source.has_opinion, "personal_id"])
        for budget in manifest["budgets"]:
            cell = root / issue / f"budget_{budget}"
            meta = json.loads((cell / "manifest.json").read_text())
            assert meta["status"] == "complete"
            for path, checksum in meta["config"]["source_files"].items():
                assert file_hash(resolve_source(path, data_root)) == checksum, f"Input has changed: {path}"
            for name, checksum in meta["output_sha256"].items():
                assert file_hash(cell / name) == checksum, f"Cell hash mismatch: {cell / name}"
            statements = parse_slate((cell / "summary.txt").read_text(), budget)
            pairs = pd.read_csv(cell / "pairwise_scores.csv")
            utility = pd.read_csv(cell / "utilities.csv")
            assert len(utility) == len(ids) and set(utility.personal_id) == ids
            assert len(pairs) == len(ids) * len(statements)
            assert not pairs.duplicated(["personal_id", "statement_index"]).any()
            assert set(pairs.personal_id) == ids
            assert set(pairs.statement_index) == set(range(1, len(statements) + 1))
            assert np.isfinite(pairs.agreement).all() and pairs.agreement.between(1, 6).all()
            coefficient = meta["config"]["specificity_coeff"]
            expected = pairs.agreement.copy()
            if coefficient:
                assert pairs.specificity.between(1, 6).all()
                expected -= coefficient * (6 - pairs.specificity) / 5
            assert np.allclose(expected, pairs.pair_utility, atol=1e-10)
            assigned = pairs.loc[pairs.assigned].set_index("personal_id")
            assert len(assigned) == len(ids) and not assigned.index.duplicated().any()
            for row in utility.itertuples(index=False):
                assert row.statement == statements[row.statement_index - 1]
                assert row.statement_index == assigned.loc[row.personal_id, "statement_index"]
                assert np.isclose(row.utility, assigned.loc[row.personal_id, "pair_utility"])
                assert np.isclose(row.utility, float(observed.loc[(row.personal_id, issue), f"utility_budget_{budget}"]))
            capacities = meta["statement_capacities"]
            lengths = [len(s.split()) for s in statements]
            assert capacities == [math.ceil(c / sum(lengths) * len(ids)) for c in lengths]
            for statement_index, count in Counter(utility.statement_index).items():
                assert count <= capacities[statement_index - 1], "Statement capacity exceeded"
            matrix = pairs.pivot(index="personal_id", columns="statement_index", values="pair_utility").to_numpy()
            slots = np.repeat(np.arange(len(statements)), capacities)
            optimal_rows, optimal_columns = linear_sum_assignment(matrix[:, slots], maximize=True)
            optimal_total = matrix[optimal_rows, slots[optimal_columns]].sum()
            assert np.isclose(utility.utility.sum(), optimal_total), "Matching is not utility-maximizing"
            generation = json.loads((cell / "generation.json").read_text())
            cumulative = 0
            for event in generation.get("selection_trace", []):
                cumulative += event["word_count"]
                assert cumulative == event["words_used"] and cumulative <= budget
                assert event["available_support"] >= event["required_support"]
                assert len(event["covered_personal_ids"]) == event["required_support"]
            cells.append({
                "issue": issue, "budget": budget, "people": len(ids),
                "word_count": sum(len(s.split()) for s in statements),
                "statements": len(statements), "pairwise_rows": len(pairs),
            })
    assert len(overview) == len(cells)
    for row in source.itertuples(index=False):
        for budget in manifest["budgets"]:
            value = observed.loc[(row.personal_id, row.issue), f"utility_budget_{budget}"]
            assert (value != "") == bool(row.has_opinion), "Unexpected missing utility"
    for row in long.itertuples(index=False):
        assert np.isclose(float(row.utility), float(observed.loc[(row.personal_id, row.issue), f"utility_budget_{row.budget}"]))
    return {
        "status": "passed", "cells": len(cells), "person_issue_rows": len(wide),
        "scored_person_issue_rows": int(source.has_opinion.sum()),
        "long_rows": len(long), "missing_opinion_rows": int((~source.has_opinion).sum()),
        "verified_demographic_fields": DEMOGRAPHIC_FIELDS, "cell_details": cells,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--report", type=Path,
                        help="Write verification separately from archived results")
    args = parser.parse_args()
    report = verify(args.output_root, args.data_root)
    atomic_json(args.report or args.output_root / "validation_report.json", report)
    print(json.dumps(report, indent=2))
