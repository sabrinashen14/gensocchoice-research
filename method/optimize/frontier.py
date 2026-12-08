"""Exact tradeoffs between social welfare and voter coverage."""
from __future__ import annotations

import math

import numpy as np

from method.core import Committee, Instance, as_fraction, canonical
from .brute import (_DEFAULT_LIMIT, _Scorer, _checks, _committee_at, _constraints,
                    _enumeration_count, _holds, _score_table)


def _frontier(instance, constraints, limit):
    count = _enumeration_count(instance, limit)
    checks = _checks(_constraints(constraints))
    welfare, coverage = _score_table(instance, count, _Scorer(instance, "sw"), _Scorer(instance, "cov"))
    # The stable sort retains increasing committee rank within each score pair.
    order = np.lexsort((-coverage, -welfare))
    frontier = []
    best_coverage = -1
    for rank in order:
        if coverage[rank] <= best_coverage:
            continue
        committee = _committee_at(instance, rank)
        if _holds(checks, instance, committee):
            best_coverage = int(coverage[rank])
            frontier.append((int(welfare[rank]), best_coverage, committee))
    return frontier, (int(welfare.max()), int(coverage.max()))


def pareto_frontier(instance: Instance, constraints=(), *,
                    limit=_DEFAULT_LIMIT) -> list[tuple[int, int, Committee]]:
    """Return the first feasible committee for each nondominated (sw, cov) pair."""
    frontier, _ = _frontier(instance, constraints, limit)
    return frontier


def tradeoff_curve(instance: Instance, constraints=(), *, alphas, maximize="sw",
                   limit=_DEFAULT_LIMIT) -> list[tuple[float, float]]:
    """Maximize one normalized objective above each floor for the other objective."""
    name = canonical(maximize)
    if name not in ("sw", "cov"):
        raise ValueError("maximize must be 'sw' or 'cov'")
    frontier, optima = _frontier(instance, constraints, limit)
    target = 0 if name == "sw" else 1
    other = 1 - target
    points = []
    for alpha in alphas:
        alpha = as_fraction(alpha)
        floor = alpha * optima[other]
        value = max((point[target] for point in frontier if point[other] >= floor), default=None)
        if value is None:
            ratio = math.nan
        else:
            ratio = value / optima[target] if optima[target] else 1.0
        points.append((float(alpha), ratio))
    return points
