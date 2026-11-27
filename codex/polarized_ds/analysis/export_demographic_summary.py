#!/usr/bin/env python3
"""Combine issue/budget demographic reports into one CSV with pairwise gaps.

Each row compares two groups within one issue, word budget, and attribute.
Signed gaps are group A minus group B. Missing statistics remain blank.
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
GROUP_FIELDS = (
    "n_participants", "n_scored", "n_excluded", "utility_p25", "mean_utility",
    "median_utility", "utility_p75", "small_group",
)
GAP_FIELDS = ("utility_p25", "mean_utility", "median_utility", "utility_p75")
FIELDS = (
    ["issue", "word_budget", "attribute", "group_a", "group_b"]
    + [f"group_{side}_{field}" for side in ("a", "b") for field in GROUP_FIELDS]
    + [f"{field}_gap_a_minus_b" for field in GAP_FIELDS]
    + ["absolute_mean_utility_gap", "comparison_eligible",
       "min_group_size_for_comparison", "attribute_max_mean_utility_gap",
       "attribute_lowest_mean_group", "attribute_highest_mean_group",
       "overall_utility_p25", "overall_mean_utility", "overall_utility_p75",
       "attribute_status", "attribute_grouping", "n_missing_demographic"]
)


def summary_rows(report: dict):
    for attribute, groups in report["attributes"].items():
        metadata = report["attribute_metadata"][attribute]
        comparison = metadata["comparison"]
        eligible = set(comparison["eligible_groups"])
        base = {
            "issue": report["issue_name"],
            "word_budget": report["word_budget"],
            "attribute": attribute,
            "min_group_size_for_comparison": report["analysis_settings"]["min_group_size_for_comparison"],
            "attribute_max_mean_utility_gap": comparison["mean_utility_gap"],
            "attribute_lowest_mean_group": comparison["lowest_mean_group"],
            "attribute_highest_mean_group": comparison["highest_mean_group"],
            "overall_utility_p25": report["overall"]["utility_p25"],
            "overall_mean_utility": report["overall"]["mean_utility"],
            "overall_utility_p75": report["overall"]["utility_p75"],
            "attribute_status": metadata["status"],
            "attribute_grouping": metadata["grouping"],
            "n_missing_demographic": metadata["n_missing_demographic"],
        }
        names = sorted(groups)
        # Retain an explicit row for unavailable or single-group attributes.
        pairs = combinations(names, 2) if len(names) >= 2 else [(names[0] if names else None, None)]
        for a, b in pairs:
            row = {**base, "group_a": a, "group_b": b,
                   "comparison_eligible": a in eligible and b in eligible}
            for side, name in (("a", a), ("b", b)):
                group = groups.get(name, {})
                row.update({f"group_{side}_{field}": group.get(field) for field in GROUP_FIELDS})
            for field in GAP_FIELDS:
                left, right = row[f"group_a_{field}"], row[f"group_b_{field}"]
                row[f"{field}_gap_a_minus_b"] = (
                    left - right if left is not None and right is not None else None
                )
            mean_gap = row["mean_utility_gap_a_minus_b"]
            row["absolute_mean_utility_gap"] = abs(mean_gap) if mean_gap is not None else None
            yield row


def export_summary(analysis_root: Path, output: Path) -> tuple[int, int]:
    reports = []
    seen = set()
    for path in analysis_root.glob("*/budget_*.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        key = (report["issue_name"], report["word_budget"])
        if key in seen:
            raise ValueError(f"Duplicate report for {key}")
        if path.parent.name != key[0] or path.stem != f"budget_{key[1]}":
            raise ValueError(f"{path}: issue or budget does not match the report path")
        seen.add(key)
        reports.append(report)
    if not reports:
        raise ValueError(f"No issue/budget JSON reports found in {analysis_root}")
    # Materialize before opening the output so invalid reports cannot replace it.
    rows = [row for report in sorted(reports, key=lambda r: (r["issue_name"], r["word_budget"]))
            for row in summary_rows(report)]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=output.parent, suffix=".tmp", delete=False) as destination:
            temporary = Path(destination.name)
            writer = csv.DictWriter(destination, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(reports), len(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path,
                        help="Default: <analysis-root>/demographic_utility_summary.csv")
    args = parser.parse_args(argv)
    output = args.output or args.analysis_root / "demographic_utility_summary.csv"
    try:
        reports, rows = export_summary(args.analysis_root, output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Export failed: {error}\n")
    print(f"Wrote {rows} rows from {reports} reports to {output}")


if __name__ == "__main__":
    main()
