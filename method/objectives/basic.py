"""Social welfare and voter coverage for approval committees."""
from collections.abc import Iterable

from method.core import Instance, register_objective


def _utility_counts(instance: Instance, committee: Iterable[int]) -> list[int]:
    """Number of voters at each utility from zero through the committee size."""
    members = frozenset(instance.committee(committee))
    counts = [0] * (len(members) + 1)
    for ballot, multiplicity in instance.ballot_types:
        counts[len(ballot & members)] += multiplicity
    return counts


@register_objective("sw", goal="excellence")
def sw(instance: Instance, committee: Iterable[int]) -> int:
    """Total number of approvals received by the committee."""
    return sum(u * count for u, count in enumerate(_utility_counts(instance, committee)))


@register_objective("cov", goal="diversity-voters")
def cov(instance: Instance, committee: Iterable[int]) -> int:
    """Number of voters who approve at least one committee member."""
    members = frozenset(instance.committee(committee))
    return sum(count for ballot, count in instance.ballot_types if not ballot.isdisjoint(members))
