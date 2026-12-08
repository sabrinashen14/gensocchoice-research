"""Explain the objective loss and membership changes caused by constraints."""
from __future__ import annotations

from itertools import combinations

from method.core import Constraint, Instance, canonical
from .brute import (_DEFAULT_LIMIT, _Scorer, _approval_scores, _checks, _committee_at,
                    _constraints, _enumeration_count, _holds, _score_table, best_committee,
                    committee_count)
from .price import _ratio


def _enumerated_optima(instance, objective, specs):
    count = _enumeration_count(instance, _DEFAULT_LIMIT)
    scorer = _Scorer(instance, objective)
    scores, = _score_table(instance, count, scorer)
    rank = int(scores.argmax())
    original = _committee_at(instance, rank)
    optimum = scorer.value(scores[rank])
    candidates = set(range(instance.m))
    if not specs:
        forced = sorted(candidates) if instance.k == instance.m else []
        return original, optimum, original, optimum, forced, []

    checks = _checks(specs)
    original_set = set(original)
    forced = candidates.copy()
    possible = set()
    winner = best_score = None
    best_overlap = -1
    for members, score in zip(combinations(range(instance.m), instance.k), scores):
        if not _holds(checks, instance, members):
            continue
        forced.intersection_update(members)
        possible.update(members)
        if winner is None or score >= best_score:
            overlap = len(original_set.intersection(members))
            if winner is None or score > best_score or overlap > best_overlap:
                winner, best_score, best_overlap = members, score, overlap
    value = None if winner is None else scorer.value(best_score)
    return original, optimum, winner, value, sorted(forced), sorted(candidates - possible)


def _violations(instance, original, specs):
    diagnostics = {}
    counts = {}
    for spec in specs:
        if isinstance(spec, Constraint):
            name = canonical(spec.name)
            counts[name] = counts.get(name, 0) + 1
            label = name if counts[name] == 1 else f"{name}[{counts[name]}]"
            result = spec.check(instance, original)
            diagnostics[label] = {"satisfied": result.satisfied, "degree": result.degree,
                                  "witness": result.witness}
    return diagnostics


def explain_loss(instance: Instance, objective, constraints, *, method="auto") -> dict:
    """Compare optima and identify candidates common to, or absent from, all feasible committees.

    Enumeration breaks optimal-score ties by overlap with the original optimum,
    then by committee order. With no feasible committee, both universal membership
    statements are vacuous and the two candidate lists contain the entire pool.
    """
    specs = _constraints(constraints)
    enumerated = method == "enumeration" or (
        method == "auto" and committee_count(instance.m, instance.k) <= _DEFAULT_LIMIT
    )
    if enumerated:
        original, optimum, winner, value, forced, excluded = _enumerated_optima(instance, objective, specs)
    else:
        baseline = best_committee(instance, objective, method=method)
        constrained = best_committee(instance, objective, specs, method=method) if specs else baseline
        original, optimum = baseline.committee, baseline.value
        winner, value = constrained.committee, constrained.value
        forced = excluded = None

    approvals = _approval_scores(instance)

    def details(candidates):
        return [{"candidate": c, "approval_score": approvals[c]} for c in sorted(candidates)]

    feasible = winner is not None
    removed = details(set(original) - set(winner)) if feasible else []
    added = details(set(winner) - set(original)) if feasible else []
    return {
        "unconstrained": {"committee": original, "value": optimum},
        "constrained": {"committee": winner, "value": value},
        "feasible": feasible,
        "price": float(_ratio(optimum, value)),
        "loss": optimum - value if feasible else None,
        "removed": removed,
        "added": added,
        "seats_changed": len(removed) if feasible else None,
        "closest": enumerated and feasible,
        "violations": _violations(instance, original, specs),
        "forced": forced,
        "excluded": excluded,
    }
