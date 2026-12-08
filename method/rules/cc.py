"""Exact and sequential approval-based Chamberlin-Courant rules."""

from itertools import combinations
from math import comb

from method.core import Committee, Instance, TooLargeError, register_rule


def _support_blocks(instance):
    """Pack each candidate's supporting ballot types into bits, grouped by multiplicity."""
    by_copies = {}
    for ballot, copies in instance.ballot_types:
        by_copies.setdefault(copies, []).append(ballot)

    for copies, ballots in by_copies.items():
        width = (len(ballots) + 7) // 8
        columns = [bytearray(width) for _ in range(instance.m)]
        for index, ballot in enumerate(ballots):
            byte, bit = divmod(index, 8)
            flag = 1 << bit
            for candidate in ballot:
                columns[candidate][byte] |= flag
        supports = [int.from_bytes(column, "little") for column in columns]
        yield copies, supports, (1 << len(ballots)) - 1


def _union(supports, committee):
    covered = 0
    for c in committee:
        covered |= supports[c]
    return covered


def _coverage_data(instance, partial):
    """Retain approvals for welfare ties and only uncovered types for coverage gains."""
    blocks = []
    scores = [0] * instance.m
    for copies, supports, _ in _support_blocks(instance):
        uncovered = ~_union(supports, partial)
        for c, supporters in enumerate(supports):
            scores[c] += copies * supporters.bit_count()
            supports[c] &= uncovered
        blocks.append((copies, supports))
    return blocks, scores


def _seq_cc(instance, partial, *, approval_ties):
    blocks, scores = _coverage_data(instance, partial)
    chosen = set(partial)
    remaining = [c for c in range(instance.m) if c not in chosen]

    def priority(c):
        gain = sum(copies * supports[c].bit_count() for copies, supports in blocks)
        return gain, scores[c] if approval_ties else 0

    while len(chosen) < instance.k:
        winner = max(remaining, key=priority)
        chosen.add(winner)
        remaining.remove(winner)
        for _, supports in blocks:
            uncovered = ~supports[winner]
            for c in remaining:
                supports[c] &= uncovered
    return tuple(sorted(chosen))


def _best_coverage(instance, partial, *, welfare_ties):
    blocks, scores = _coverage_data(instance, partial)
    chosen = set(partial)
    remaining = (c for c in range(instance.m) if c not in chosen)

    def score(fill):
        gain = sum(copies * _union(supports, fill).bit_count() for copies, supports in blocks)
        return gain, sum(scores[c] for c in fill) if welfare_ties else 0

    # Adding the same fixed members preserves the lexicographic order of the fillings.
    fillings = combinations(remaining, instance.k - len(partial))
    best = max(fillings, key=score)
    return tuple(sorted(partial + best))


def _ilp_committee(instance, objective, limit):
    """Use the optional optimizer only after enumeration exceeds the limit."""
    try:
        from method.optimize.ilp import best_committee_ilp

        result = best_committee_ilp(instance, objective, ())
    except (ImportError, NotImplementedError) as exc:
        raise TooLargeError(
            f"{comb(instance.m, instance.k)} committees exceed limit {limit} "
            "and the ILP backend is unavailable for this objective"
        ) from exc
    if not result.feasible or result.committee is None:
        raise TooLargeError("The ILP backend did not return an optimal committee")
    return instance.committee(result.committee, size=instance.k)


@register_rule("cc", goal="diversity-voters", guarantees=("jr",), complexity="NP-hard",
               reference="Chamberlin and Courant (1983)", partial=False)
def cc(instance: Instance, *, limit=2_000_000) -> Committee:
    """Maximize coverage and return the lexicographically first optimum."""
    if comb(instance.m, instance.k) > limit:
        return _ilp_committee(instance, "cov", limit)
    return _best_coverage(instance, (), welfare_ties=False)


@register_rule("seq_cc", goal="diversity-voters", guarantees=("jr",), complexity="polynomial",
               reference="Greedy maximum coverage, Nemhauser, Wolsey and Fisher (1978)", partial=False)
def seq_cc(instance: Instance) -> Committee:
    """Greedily cover new voters, breaking ties by candidate index."""
    return _seq_cc(instance, (), approval_ties=False)
