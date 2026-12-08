"""Proportional representation of groups defined by voter attributes."""
from collections import Counter
from collections.abc import Hashable, Iterable
from fractions import Fraction
from typing import NamedTuple
from weakref import WeakKeyDictionary

from method.core import CheckResult, Instance, as_fraction, proportional_seats, register_axiom
from method.objectives.metrics import _ballot_group_counts


def _entitlements(instance: Instance, attribute: str):
    sizes = Counter(instance.voter_attributes[attribute])
    sizes.pop(None, None)
    for value, size in sizes.items():
        yield value, size, proportional_seats(size, instance.n, instance.k)


def exo_seats(instance: Instance, attribute: str) -> dict[Hashable, int]:
    """Proportional seat entitlements of all groups of one voter attribute."""
    return {value: seats for value, _, seats in _entitlements(instance, attribute)}


class _Group(NamedTuple):
    size: int
    seats: int
    threshold: int
    scores: tuple[int, ...]


# Committee enumeration reuses group thresholds and scores across many checks.
_groups_by_instance = WeakKeyDictionary()


def _group_data(instance: Instance, attribute: str) -> dict[Hashable, _Group]:
    by_attribute = _groups_by_instance.setdefault(instance, {})
    if attribute in by_attribute:
        return by_attribute[attribute]

    entitlements = list(_entitlements(instance, attribute))
    # At most k groups per attribute have a positive seat entitlement.
    scores = {value: [0] * instance.m for value, _, seats in entitlements if seats}
    if scores:
        for ballot, counts in _ballot_group_counts(instance, attribute):
            for value, count in counts.items():
                row = scores.get(value)
                if row is not None:
                    for candidate in ballot:
                        row[candidate] += count

    groups = {}
    for value, size, seats in entitlements:
        row = tuple(scores.get(value, ()))
        threshold = sum(sorted(row, reverse=True)[:seats])
        groups[value] = _Group(size, seats, threshold, row)
    by_attribute[attribute] = groups
    return groups


def exo_thresholds(instance: Instance, attribute: str) -> dict[Hashable, int]:
    """Maximum in-group welfare attainable with each group's seat entitlement."""
    return {value: group.threshold for value, group in _group_data(instance, attribute).items()}


@register_axiom("exo", goal="proportionality-exogenous", verification="polynomial")
def check_exo(instance: Instance, committee: Iterable[int], *, attributes=None, strength=1) -> CheckResult:
    """Check every listed group and record failures in witness["violations"].

    A zero threshold always satisfies the utility bound and contributes a
    ratio of one to the degree. The empty family of groups also has degree one.
    """
    members = instance.committee(committee)
    strength = as_fraction(strength)
    if strength < 0:
        raise ValueError("strength must be non-negative")
    if attributes is None:
        attributes = instance.voter_attributes
    elif isinstance(attributes, str):
        attributes = (attributes,)

    minimum = None
    violations = []
    for attribute in dict.fromkeys(attributes):
        for value, group in _group_data(instance, attribute).items():
            if group.threshold:
                utility = sum(group.scores[c] for c in members)
                ratio = Fraction(utility, group.threshold)
                if ratio < strength:
                    violations.append({
                        "attribute": attribute, "value": value, "size": group.size,
                        "seats": group.seats, "threshold": group.threshold, "utility": utility,
                    })
            else:
                ratio = Fraction(1)
            if minimum is None or ratio < minimum:
                minimum = ratio

    witness = {"violations": violations} if violations else None
    return CheckResult("exo", not violations, witness, float(minimum) if minimum is not None else 1.0)
