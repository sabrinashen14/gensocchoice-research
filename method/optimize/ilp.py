"""Exact committee optimization with binary SciPy/HiGHS models."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from itertools import accumulate, chain
from math import ceil, inf, isclose, isfinite, lcm, ulp
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from method.core import Constraint, Instance, TooLargeError, UndecidedError, as_fraction, canonical
from method.core.thresholds import min_group_size, proportional_seats
from method.objectives.basic import cov, sw
from method.objectives.metrics import _ballot_group_counts
from method.objectives.thiele import thiele_score

if TYPE_CHECKING:
    from .brute import OptResult


_PARAMETERS = {"jr": ("strength",), "ejr+": ("strength",), "exo": ("attributes", "strength"),
               "div": ("quotas",), "ejr": ("strength",)}
SUPPORTED_CONSTRAINTS: tuple[str, ...] = tuple(_PARAMETERS)
_EXACT_LIMIT = 2**50


def _objective(objective) -> str | tuple[Fraction, ...]:
    if not callable(objective) and isinstance(objective, str) and canonical(objective) in ("sw", "cov"):
        return canonical(objective)
    if (not callable(objective) and isinstance(objective, (Sequence, np.ndarray))
            and not isinstance(objective, (str, bytes, bytearray))):
        try:
            return tuple(as_fraction(w.item() if isinstance(w, np.generic) else w) for w in objective)
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
            raise NotImplementedError("Expected rational Thiele weights") from error
    raise NotImplementedError("Supported objectives are sw, cov and sequences of Thiele weights")


def _constraints(constraints, instance=None):
    if isinstance(constraints, (str, Constraint)) or callable(constraints):
        constraints = (constraints,)
    try:
        items = iter(constraints)
    except TypeError as error:
        raise NotImplementedError("Expected registered constraints") from error
    for item in items:
        if callable(item):
            raise NotImplementedError("A predicate has no MILP formulation")
        if isinstance(item, str):
            item = Constraint(item)
        if not isinstance(item, Constraint):
            raise NotImplementedError("Expected a registered constraint")
        name = canonical(item.name)
        if name not in SUPPORTED_CONSTRAINTS:
            raise NotImplementedError(f"No MILP formulation for {item.name!r}")
        params = {p: item.params[p] for p in _PARAMETERS[name] if p in item.params}
        if name == "exo" and instance is not None:
            attributes = params.get("attributes")
            if attributes is None:
                attributes = instance.voter_attributes
            elif isinstance(attributes, str):
                attributes = (attributes,)
            # The model and the checker must see the same attributes, even for an iterator.
            params["attributes"] = tuple(dict.fromkeys(attributes))
        yield Constraint(name, params)


def supports(objective, constraints) -> bool:
    """Whether the objective and all constraint names have MILP formulations."""
    try:
        _objective(objective)
        tuple(_constraints(constraints))
    except NotImplementedError:
        return False
    return True


class _Rows:
    """Accumulate sparse rows, converting to SciPy's format only for solving."""

    def __init__(self):
        self.columns = []
        self.values = []
        self.offsets = [0]
        self.lower = []
        self.upper = []

    def add(self, entries, lower=-inf, upper=inf):
        for column, value in entries:
            if value:
                self.columns.append(column)
                self.values.append(value)
        self.offsets.append(len(self.values))
        self.lower.append(lower)
        self.upper.append(upper)

    def constraint(self, width):
        matrix = csr_matrix((self.values, self.columns, self.offsets),
                            shape=(len(self.lower), width), dtype=float)
        return LinearConstraint(matrix.tocsc(), self.lower, self.upper)


def _exo_rows(rows, instance, attributes, strength):
    strength = as_fraction(strength)
    if strength < 0:
        raise ValueError("strength must be non-negative")
    for attribute in attributes:
        sizes = Counter(instance.voter_attributes[attribute])
        seats = {d: proportional_seats(size, instance.n, instance.k)
                 for d, size in sizes.items() if d is not None}
        counts = {d: [0] * instance.m for d, q in seats.items() if q}
        if not counts or not strength:
            continue
        for ballot, groups in _ballot_group_counts(instance, attribute):
            for value, count in groups.items():
                scores = counts.get(value)
                if scores is not None:
                    for c in ballot:
                        scores[c] += count
        for value, scores in counts.items():
            ranked = sorted(scores, reverse=True)
            tau = sum(ranked[:seats[value]])
            # The left side is integral. Ceiling clears even very large denominators.
            required = ceil(strength * tau)
            if required > sum(ranked[:instance.k]):
                rows.add((), lower=1)
            elif required:
                rows.add(enumerate(scores), lower=required)


def _div_rows(rows, instance, quotas):
    for attribute, classes in quotas.items():
        groups = instance.candidate_groups(attribute)
        for value, (lower, upper) in classes.items():
            group = groups.get(value, ())
            lower, upper = max(0, lower), min(instance.k, len(group), upper)
            if lower > upper:
                rows.add((), lower=1)
            else:
                rows.add(((c, 1) for c in group), lower, upper)


def _model(instance, objective, constraints):
    m, k = instance.m, instance.k
    types = instance.ballot_types
    scores = [0] * m
    supporters = [[] for _ in range(m)]
    for t, (ballot, count) in enumerate(types):
        for c in ballot:
            scores[c] += count
            supporters[c].append(t)

    rows = _Rows()
    rows.add(((c, 1) for c in range(m)), k, k)
    representation = []
    levels = [0] * m
    for spec in constraints:
        params = spec.params
        if spec.name == "div":
            _div_rows(rows, instance, params["quotas"])
        elif spec.name == "exo":
            _exo_rows(rows, instance, params["attributes"], params.get("strength", 1))
        else:
            for ell in range(1, (1 if spec.name == "jr" else k) + 1):
                threshold = min_group_size(ell, instance.n, k, params.get("strength", 1))
                if threshold is None or threshold > max(scores):
                    break
                for c, score in enumerate(scores):
                    if score >= threshold:
                        levels[c] = max(levels[c], ell)
                        # EJR needs the indicators, but its common-set cuts are generated on demand.
                        if spec.name != "ejr":
                            representation.append((c, ell, score - threshold + 1, spec.name == "ejr+"))

    thiele = isinstance(objective, tuple)
    scale = 1
    if thiele:
        if len(objective) != k:
            raise ValueError(f"Expected {k} Thiele weights, got {len(objective)}")
        scale = lcm(*(w.denominator for w in objective))
        weights = [w.numerator * (scale // w.denominator) for w in objective]
        if max(map(abs, weights)) > _EXACT_LIMIT:
            raise TooLargeError("A scaled Thiele coefficient exceeds 2^50")
        # Only prefixes of the weights are attainable, including for signed marginals.
        prefix_bounds = tuple(accumulate(map(abs, accumulate(weights, initial=0)), max))
    coefficients = scores.copy() if objective == "sw" else [0] * m
    bound = sum(sorted(coefficients, reverse=True)[:k])
    indicators = []
    for ballot, count in types:
        depth = max((levels[c] for c in ballot), default=0)
        if thiele:
            depth = k
        elif objective == "cov":
            depth = max(1, depth)
        depth = min(depth, len(ballot))
        start = len(coefficients)
        z = range(start, start + depth)
        indicators.append(z)
        if not depth:
            continue
        if thiele:
            terms = [count * w for w in weights[:depth]]
            if max(map(abs, terms)) > _EXACT_LIMIT:
                raise TooLargeError("A ballot type's scaled coefficient exceeds 2^50")
            bound += count * prefix_bounds[depth]
        else:
            terms = [count if objective == "cov" else 0] + [0] * (depth - 1)
            bound += terms[0]
        coefficients.extend(terms)
        for j in range(1, depth):
            rows.add(((z[j], 1), (z[j - 1], -1)), upper=0)
        # Equality gives the true utility for every Thiele weight, including negative ones.
        entries = chain(((i, 1) for i in z), ((c, -1) for c in ballot))
        rows.add(entries, lower=0 if thiele else -inf, upper=0)
    if bound > _EXACT_LIMIT:
        raise TooLargeError("The scaled objective bound exceeds 2^50")

    for c, ell, required, exempt_winners in representation:
        covered = ((indicators[t][ell - 1], types[t][1]) for t in supporters[c]
                   if len(indicators[t]) >= ell)
        exemption = ((c, scores[c]),) if exempt_winners else ()
        rows.add(chain(covered, exemption), lower=required)
    return rows, coefficients, scale, indicators


def _verify_constraints(instance, committee, specs, rows, indicators, cuts):
    """Return False only after adding a valid cut for the current EJR violation."""
    for spec in specs:
        try:
            if spec.holds(instance, committee):
                continue
        except UndecidedError as error:
            raise TooLargeError(f"Verification budget exhausted for {spec.name}") from error
        if spec.name != "ejr":
            raise RuntimeError(f"HiGHS committee {committee} violates {spec.name}")

        witness = spec.check(instance, committee).witness
        ell = witness["ell"]
        common = frozenset(witness["candidates"])
        threshold = min_group_size(ell, instance.n, instance.k, spec.params.get("strength", 1))
        key = (common, ell, threshold)
        if key in cuts:
            raise RuntimeError("HiGHS returned a committee violating an existing EJR cut")
        # The inequality must cover all common supporters, including those whose
        # utility meets ell in this committee but could fall below ell in the next.
        types = instance.ballot_types
        shared = [t for t, (ballot, _) in enumerate(types) if common <= ballot]
        deficient = sum(types[t][1] for t in shared if len(types[t][0].intersection(committee)) < ell)
        if len(common) != ell or threshold is None or deficient < threshold:
            raise RuntimeError("EJR checker returned an invalid common-set witness")
        required = sum(types[t][1] for t in shared) - threshold + 1
        rows.add(((indicators[t][ell - 1], types[t][1]) for t in shared), lower=required)
        cuts.add(key)
        return False
    return True


def _objective_floor(rows, coefficients, target):
    """Encode score >= target with small matrix entries and exact integer carries."""
    # A single ill-conditioned row can lose a one-unit difference during HiGHS
    # presolve, even when every input is exactly representable as a double.
    radix = 1024
    terms = [(i, a) for i, a in enumerate(coefficients) if a]
    carry_in = ()
    carries = 0
    while any(abs(a) >= radix for _, a in terms):
        carry = len(coefficients) + carries
        digits = ((i, a % radix) for i, a in terms)
        rows.add(chain(digits, carry_in, ((carry, -radix),)), lower=target % radix)
        terms = [(i, a // radix) for i, a in terms if a // radix]
        target //= radix
        carry_in = ((carry, 1),)
        carries += 1
    # Multiplying successive rows by powers of the radix cancels the carries.
    # Conversely, floor division of each digit surplus supplies a feasible carry.
    rows.add(chain(terms, carry_in), lower=target)
    return carries


def _solve_once(cost, integrality, lower, upper, linear, deadline):
    options = {"mip_rel_gap": 0.0}
    if deadline is not None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TooLargeError("MILP time limit reached")
        options["time_limit"] = remaining
    result = milp(cost, integrality=integrality, bounds=Bounds(lower, upper),
                  constraints=linear, options=options)
    if result.status == 1:
        raise TooLargeError(result.message)
    # SciPy also maps HiGHS model errors to status 2. Only a proof of
    # infeasibility can discard a candidate during lexicographic fixing.
    if result.status == 2 and "infeasible" in result.message.lower():
        return None
    if result.status != 0:
        raise RuntimeError(f"HiGHS failed: {result.message}")
    return result


def best_committee_ilp(instance: Instance, objective, constraints, *, time_limit=None,
                       lexicographic=True) -> OptResult:
    """Maximize welfare, coverage or rational Thiele scores with registered constraints.

    The time limit is shared by all solves. The result counts HiGHS calls,
    including EJR cut generation and lexicographic feasibility checks.
    """
    from .brute import OptResult

    objective = _objective(objective)
    specs = tuple(_constraints(constraints, instance))

    deadline = None
    if time_limit is not None:
        if not isfinite(time_limit) or time_limit < 0:
            raise ValueError("time_limit must be finite and non-negative")
        deadline = monotonic() + float(time_limit)
    rows, coefficients, scale, indicators = _model(instance, objective, specs)
    width = len(coefficients)
    lower = np.zeros(width)
    upper = np.ones(width)
    known_feasible = False
    if objective == "sw":
        scores = coefficients[:instance.m]
        ranked = sorted(range(instance.m), key=scores.__getitem__, reverse=True)
        top = tuple(sorted(ranked[:instance.k]))
        try:
            known_feasible = all(spec.holds(instance, top) for spec in specs)
        except UndecidedError:
            pass  # An undecided checker cannot justify the optional variable fixing.
        if known_feasible:
            # Reaching the unrestricted upper bound forces every score strictly
            # above the last seat in and every score strictly below it out.
            cutoff = scores[ranked[instance.k - 1]]
            lower[:instance.m] = [score > cutoff for score in scores]
            upper[:instance.m] = [score >= cutoff for score in scores]
    integrality = np.ones(width, dtype=np.uint8)
    linear = rows.constraint(width)
    evaluated = 0
    cuts = set()
    # At large magnitudes, a binary solution can produce roundoff in HiGHS's
    # floating dot product. One ulp of the bound is at most a quarter of a score unit.
    tolerance = max(1e-6, ulp(min(_EXACT_LIMIT, sum(map(abs, coefficients)))))

    def solve(cost, optimum=None):
        nonlocal evaluated, linear
        while True:
            result = _solve_once(cost, integrality, lower, upper, linear, deadline)
            evaluated += 1
            if result is None:
                return None
            raw = result.x[:instance.m]
            x = np.rint(raw)
            committee = tuple(map(int, np.flatnonzero(x)))
            if (len(committee) != instance.k or not np.allclose(raw, x, rtol=0, atol=1e-6)
                    or np.any(x < lower[:instance.m])
                    or np.any(x > upper[:instance.m])):
                raise RuntimeError("HiGHS returned invalid committee membership")
            if isinstance(objective, tuple):
                value = thiele_score(instance, committee, objective)
            else:
                value = (sw if objective == "sw" else cov)(instance, committee)
            if optimum is None:
                target = int(value * scale)
                if not isclose(-result.fun, target, rel_tol=0, abs_tol=tolerance):
                    raise RuntimeError(f"HiGHS objective {-result.fun} differs from exact scaled score {target}")
            if _verify_constraints(instance, committee, specs, rows, indicators, cuts):
                if optimum is not None and value != optimum:
                    raise RuntimeError(f"HiGHS tie-break score {value} differs from optimum {optimum}")
                return committee, value
            linear = rows.constraint(width)

    result = solve(-np.asarray(coefficients, dtype=float))
    if result is None:
        if known_feasible:
            raise RuntimeError("HiGHS rejected a model with a verified feasible committee")
        return OptResult(None, None, False, "ilp", evaluated)
    committee, optimum = result

    if lexicographic and committee != tuple(range(instance.k)):
        carries = _objective_floor(rows, coefficients, int(optimum * scale))
        if carries:
            # A digit lies in [0, radix-1], so its surplus carries at least -1
            # and at most one per original binary variable.
            lower = np.concatenate((lower, np.full(carries, -1)))
            upper = np.concatenate((upper, np.full(carries, width)))
            width += carries
            integrality = np.ones(width, dtype=np.uint8)
        linear = rows.constraint(width)
        zero_cost = np.zeros(width)
        fixed = 0
        for c in range(instance.m):
            if upper[c] == 0:
                continue
            lower[c] = 1
            if c not in committee:
                trial = solve(zero_cost, optimum)
                if trial is None:
                    lower[c] = upper[c] = 0
                    continue
                committee, _ = trial
            # The current optimal committee already witnesses feasibility for this prefix.
            fixed += 1
            if fixed == instance.k:
                break
    return OptResult(committee, optimum, True, "ilp", evaluated)
