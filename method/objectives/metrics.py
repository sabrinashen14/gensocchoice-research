"""Distribution of individual utilities and welfare by voter attribute."""
from collections import Counter
from collections.abc import Hashable, Iterable

from method.core import Instance, min_group_size
from .basic import _utility_counts


def utility_profile(instance: Instance, committee: Iterable[int]) -> dict:
    """Summarize utilities, including the lowest decile and the Gini coefficient."""
    counts = _utility_counts(instance, committee)
    bottom_size = min_group_size(1, instance.n, 10)
    seen = total = bottom_total = pairwise_gap = 0
    for utility, count in enumerate(counts):
        if seen < bottom_size:
            bottom_total += utility * min(count, bottom_size - seen)
        # Each voter here contributes this gap to all voters at lower utilities.
        pairwise_gap += count * (utility * seen - total)
        seen += count
        total += utility * count
    return {
        "min": next(u for u, count in enumerate(counts) if count),
        "mean": total / instance.n,
        "bottom10_mean": bottom_total / bottom_size,
        "zero_share": counts[0] / instance.n,
        "gini": pairwise_gap / (instance.n * total) if total else 0.0,
    }


def _ballot_group_counts(instance: Instance, attribute: str):
    """Split each ballot type's multiplicity by observed voter attribute value."""
    values = instance.voter_attributes[attribute]
    for (ballot, _), voters in zip(instance.ballot_types, instance.ballot_type_voters):
        counts = Counter(values[v] for v in voters)
        counts.pop(None, None)
        yield ballot, counts


def group_utilities(instance: Instance, committee: Iterable[int], attribute: str) -> dict[Hashable, dict]:
    """Size, total utility and mean utility of each group of a voter attribute."""
    members = frozenset(instance.committee(committee))
    sizes, totals = Counter(), Counter()
    for ballot, counts in _ballot_group_counts(instance, attribute):
        utility = len(ballot & members)
        for value, count in counts.items():
            sizes[value] += count
            totals[value] += utility * count
    return {value: {"size": size, "total": totals[value], "mean": totals[value] / size}
            for value, size in sizes.items()}
