"""Select a committee by exact optimization or by a rule with registered guarantees."""
from __future__ import annotations

from method.core import (CheckResult, Committee, Constraint, InfeasibleError, Instance,
                         as_fraction, canonical, get_rule, load_all, rule_info)
from method.optimize.brute import _constraints, best_committee


def _unsupported(reason):
    return NotImplementedError(f'{reason}. Use mode="exact" for this request.')


def _quotas(specs):
    """Intersect repeated bounds when several DIV constraints apply to the same class."""
    quotas = {}
    for spec in specs:
        for attribute, bounds in spec.params["quotas"].items():
            classes = quotas.setdefault(attribute, {})
            for value, (lower, upper) in bounds.items():
                old_lower, old_upper = classes.get(value, (lower, upper))
                classes[value] = (max(old_lower, lower), min(old_upper, upper))
    return quotas


def _by_rule(instance, specs, maximize, completion, params):
    load_all()
    from method.rules.completion import complete

    if any(not isinstance(spec, Constraint) for spec in specs):
        raise _unsupported("Rule selection requires named axioms")
    names = {canonical(spec.name) for spec in specs}
    strengths = {as_fraction(spec.params.get("strength", 1)) for spec in specs}
    if len(strengths) > 1:
        raise _unsupported("The requested strengths differ")
    strength = next(iter(strengths), 1)
    if names.intersection(("exo", "div")) and (len(names) > 1 or strength != 1):
        raise _unsupported("No registered first stage has these combined guarantees and strength")

    goal = canonical(maximize) if isinstance(maximize, str) else None
    if names == {"div"}:
        if goal not in ("sw", "cov"):
            raise _unsupported("Diversity rules support sw and cov")
        rule = get_rule("div_av" if goal == "sw" else "div_seq_cc")
        try:
            return rule(instance, quotas=_quotas(specs), **params)
        except NotImplementedError as exc:
            raise _unsupported(str(exc)) from exc

    if completion is None:
        if goal == "cov":
            completion = "seq_cc"
        elif goal == "sw" or (goal is None and not callable(maximize)):
            completion = "av"
        else:
            raise _unsupported("This objective has no default completion")

    if not names:
        return complete(instance, (), method=completion, **params)
    completion_params = {key: params.pop(key) for key in ("seed", "limit") if key in params}
    if names == {"exo"}:
        attributes = set()
        for spec in specs:
            selected = spec.params.get("attributes")
            if selected is None:
                selected = instance.voter_attributes
            attributes.update((selected,) if isinstance(selected, str) else selected)
        if len(attributes) != 1:
            raise _unsupported("The exogenous first stage needs exactly one voter attribute")
        partial = get_rule("exo_first_stage")(instance, attribute=attributes.pop(), **params)
    else:
        base = next((name for name in ("greedy_cc", "gjcr", "mes", "gcr")
                     if names.issubset(rule_info(name).guarantees)), None)
        if base is None:
            raise _unsupported(f"No registered first stage guarantees {sorted(names)}")
        if strength != 1:
            if base not in ("greedy_cc", "gjcr"):
                raise _unsupported(f"{base} does not accept a strength parameter")
            params["strength"] = strength
        partial = get_rule(base)(instance, **params)
    return complete(instance, partial, method=completion, **completion_params)


def solve(instance: Instance, *, satisfy=(), maximize="sw", mode="rule", completion=None,
          verify=True, **params) -> Committee:
    """Return a full committee. A failed verification carries the checker's diagnostic."""
    specs = _constraints(satisfy)
    if mode == "exact":
        result = best_committee(instance, maximize, specs, **params)
        if not result.feasible:
            raise InfeasibleError("No size-k committee satisfies all requested constraints")
        committee = result.committee
    elif mode == "rule":
        committee = _by_rule(instance, specs, maximize, completion, params)
    else:
        raise ValueError(f"Unknown solve mode {mode!r}")

    if verify:
        for spec in specs:
            if isinstance(spec, Constraint):
                result = spec.check(instance, committee)
            else:
                result = CheckResult(getattr(spec, "__name__", "predicate"), bool(spec(instance, committee)))
            if result.satisfied is not None and not result.satisfied:
                raise RuntimeError(result)
    return committee
