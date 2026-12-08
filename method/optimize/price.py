"""Prices of constraints and objective ratios for individual committees."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from method.core import Instance, as_fraction
from .brute import _Scorer, _constraints, best_committee


def _ratio(optimum, attained):
    if attained is None:
        return math.inf
    if attained == 0:
        return 1.0 if optimum == 0 else math.inf
    return as_fraction(optimum) / as_fraction(attained)


def price_exact(instance: Instance, objective, constraints, *, method="auto") -> Fraction | float:
    """Unconstrained optimum divided by the optimum subject to the constraints."""
    specs = _constraints(constraints)
    optimum = best_committee(instance, objective, method=method, lexicographic=False).value
    if not specs:
        return _ratio(optimum, optimum)
    constrained = best_committee(instance, objective, specs, method=method, lexicographic=False)
    return _ratio(optimum, constrained.value)


def price(instance: Instance, objective, constraints, *, method="auto") -> float:
    """Floating-point price of the constraints."""
    return float(price_exact(instance, objective, constraints, method=method))


def rule_ratio(instance: Instance, committee, objective, *, method="auto") -> float:
    """Unconstrained optimum divided by the score of a possibly partial committee."""
    members = instance.committee(committee)
    scorer = _Scorer(instance, objective)
    score = scorer.scores(np.asarray([members], dtype=np.intp))[0]
    optimum = best_committee(instance, objective, method=method, lexicographic=False).value
    return float(_ratio(optimum, scorer.value(score)))
