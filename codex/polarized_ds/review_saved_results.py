#!/usr/bin/env python3
"""Describe archived matched utilities; makes no model calls or fairness claims."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def review(results_root):
    rows = []
    manifest = json.loads((results_root / "experiment_manifest.json").read_text())
    for issue in sorted(pd.read_csv(results_root / "issue_budget_summary.csv").issue.unique()):
        for budget in manifest["budgets"]:
            cell = results_root / issue / f"budget_{budget}"
            utilities = pd.read_csv(cell / "utilities.csv")
            values = utilities.utility
            if not np.isfinite(values).all() or not values.between(1, 6).all():
                raise ValueError(f"Expected agreement-only utilities in {cell}")
            generation = json.loads((cell / "generation.json").read_text())
            meta = json.loads((cell / "manifest.json").read_text())
            pairs = pd.read_csv(cell / "pairwise_scores.csv")
            best = pairs.groupby("personal_id").pair_utility.max()
            assigned = utilities.set_index("personal_id").utility
            rows.append({
                "issue": issue, "budget": budget, "n": len(values),
                "actual_words": meta["word_count"], "statements": meta["statements"],
                "budget_used_pct": 100 * meta["word_count"] / budget,
                "mean": values.mean(), "p25": values.quantile(.25),
                "median": values.median(), "minimum": values.min(),
                "n_below_3": int((values < 3).sum()),
                "pct_at_least_5_99": 100 * (values >= 5.99).mean(),
                "mean_gap_to_best_statement": (best - assigned).mean(),
                "uncovered_at_selection": generation["uncovered_after_selection"],
                "oracle_limit_reached": generation["oracle_limit_reached"],
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=here / "results")
    parser.add_argument("--output", type=Path, default=here.parent.parent / "review_outputs" / "diagnostics.csv")
    args = parser.parse_args()
    frame = review(args.results_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
