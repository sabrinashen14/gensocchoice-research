"""Candidate diversity quotas and feasibility of full committees."""
from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from math import ceil, floor

from method.core import CheckResult, Instance, Quotas, as_fraction, register_axiom


@register_axiom("div", goal="diversity-candidates", verification="polynomial")
def check_div(instance: Instance, committee: Iterable[int], *, quotas: Quotas) -> CheckResult:
    """Sum the missed seats and record each violated class in witness["violations"]."""
    members = instance.committee(committee)
    degree = 0
    violations = []
    for attribute, classes in quotas.items():
        values = instance.candidate_attributes[attribute]
        counts = Counter(values[c] for c in members if values[c] is not None)
        for value, (lower, upper) in classes.items():
            count = counts[value]
            missed = max(0, lower - count) + max(0, count - upper)
            if missed:
                degree += missed
                violations.append({
                    "attribute": attribute, "value": value, "count": count,
                    "lower": lower, "upper": upper,
                })
    return CheckResult("div", not violations, {"violations": violations} if violations else None, degree)


def div_feasible(instance: Instance, quotas: Quotas, *, budget: int = 2_000_000) -> bool | None:
    """Decide full-committee feasibility, budgeting one step per visited search node."""
    profiles = [[] for _ in range(instance.m)]
    bounds = []
    for attribute, classes in quotas.items():
        groups = instance.candidate_groups(attribute)
        minimum, capacity = 0, instance.m
        for value, (lower, upper) in classes.items():
            candidates = groups.get(value, ())
            size = len(candidates)
            lower, upper = max(0, lower), min(upper, size)
            if lower > upper:
                return False
            minimum += lower
            capacity -= size - upper
            if lower or upper < min(size, instance.k):
                group = len(bounds)
                bounds.append((lower, upper, size))
                for candidate in candidates:
                    profiles[candidate].append(group)
        if not minimum <= instance.k <= capacity:
            return False

    if len(quotas) <= 1 or not bounds:
        return True

    multiplicities = Counter(map(tuple, profiles))
    # For each class present in a profile, record the minimum count we must
    # have selected after this profile, given the candidates still available.
    remaining = [size for _, _, size in bounds]
    candidates_after = instance.m
    blocks = []
    for profile, size in multiplicities.items():
        candidates_after -= size
        limits = []
        for group in profile:
            lower, upper, _ = bounds[group]
            remaining[group] -= size
            limits.append((group, lower - remaining[group], upper))
        blocks.append((size, candidates_after, limits))

    stack = [(0, instance.k, [0] * len(bounds))]
    while stack:
        if budget <= 0:
            return None
        budget -= 1
        position, seats, counts = stack.pop()
        if position == len(blocks):
            return True  # The last block for each class enforced its final bounds.
        size, candidates_after, limits = blocks[position]
        least, most = max(0, seats - candidates_after), min(size, seats)
        for group, required, upper in limits:
            least = max(least, required - counts[group])
            most = min(most, upper - counts[group])
        for take in range(most, least - 1, -1):
            next_counts = counts.copy()
            for group, _, _ in limits:
                next_counts[group] += take
            stack.append((position + 1, seats - take, next_counts))
    return False


def proportional_quotas(instance: Instance, attributes, *, tightness=1.0, basis="pool") -> Quotas:
    """Interpolate quota bounds between unrestricted and proportional class sizes.

    Shares use the full pool, all approvals cast, or the full electorate. If
    no approvals were cast or the matching voter attribute is absent, the
    corresponding basis uses pool shares.
    """
    tightness = as_fraction(tightness)
    if not 0 <= tightness <= 1:
        raise ValueError("tightness must lie between zero and one")
    if basis not in ("pool", "approvals", "voters"):
        raise ValueError("basis must be 'pool', 'approvals', or 'voters'")
    if isinstance(attributes, str):
        attributes = (attributes,)

    scores = [0] * instance.m
    if basis == "approvals":
        for ballot, count in instance.ballot_types:
            for candidate in ballot:
                scores[candidate] += count
    total_approvals = sum(scores)

    quotas = {}
    for attribute in dict.fromkeys(attributes):
        voter_counts = None
        if basis == "voters" and attribute in instance.voter_attributes:
            voter_counts = Counter(instance.voter_attributes[attribute])
        classes = {}
        for value, candidates in instance.candidate_groups(attribute).items():
            size = len(candidates)
            if total_approvals:
                mass, denominator = sum(scores[c] for c in candidates), total_approvals
            elif voter_counts is not None:
                mass, denominator = voter_counts[value], instance.n
            else:
                mass, denominator = size, instance.m
            target = Fraction(instance.k * mass, denominator)
            lower = floor(tightness * target)
            upper = ceil(target + (1 - tightness) * (instance.k - target))
            classes[value] = (lower, min(size, upper))
        quotas[attribute] = classes
    return quotas
