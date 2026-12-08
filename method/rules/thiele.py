"""Exact and sequential Thiele rules with rational marginal weights."""

from fractions import Fraction
from itertools import accumulate, combinations
from math import comb, lcm
from numbers import Rational, Real

from method.core import Committee, Instance, as_fraction, register_rule


def _scaled_weights(weights, k):
    """Use a common denominator so sums over ballot types need only integer arithmetic."""
    values = []
    for weight in weights:
        # Decimal text also preserves the displayed precision of floating-point array scalars.
        if isinstance(weight, Real) and not isinstance(weight, Rational):
            weight = str(weight)
        values.append(as_fraction(weight))
    if len(values) != k:
        raise ValueError(f"expected {k} Thiele weights, got {len(values)}")
    denominator = lcm(*(w.denominator for w in values))
    units = tuple(int(w.numerator) * (denominator // int(w.denominator)) for w in values)
    if any(left < right for left, right in zip(units, units[1:])):
        raise ValueError("Thiele weights must be non-increasing")
    return units, denominator


def _pav_weights(k):
    return tuple(Fraction(1, j) for j in range(1, k + 1))


@register_rule("thiele", goal="tradeoff", guarantees=(), complexity="NP-hard",
               reference="Thiele (1895)", partial=False)
def thiele(instance: Instance, *, weights, limit=2_000_000) -> Committee:
    """Return the lexicographically first committee maximizing the weighted Thiele score."""
    units, denominator = _scaled_weights(weights, instance.k)
    if comb(instance.m, instance.k) > limit:
        from .cc import _ilp_committee

        if units[0] > 0 and units[-1] == units[0]:
            objective = "sw"
        elif units[0] > 0 and not any(units[1:]):
            objective = "cov"
        else:
            objective = tuple(Fraction(w, denominator) for w in units)
        return _ilp_committee(instance, objective, limit)

    cumulative = tuple(accumulate(units, initial=0))
    ballots = [(sum(1 << c for c in ballot), copies) for ballot, copies in instance.ballot_types]

    def score(committee):
        chosen = sum(1 << c for c in committee)
        total = sum(copies * cumulative[(ballot & chosen).bit_count()] for ballot, copies in ballots)
        return Fraction(total, denominator)

    return max(combinations(range(instance.m), instance.k), key=score)


def _seq_thiele(instance, partial, weights):
    from .cc import _support_blocks

    units, denominator = _scaled_weights(weights, instance.k)
    # levels[j] contains exactly the ballot types approving j current members.
    blocks = [(copies, supports, [all_types]) for copies, supports, all_types in _support_blocks(instance)]

    def add_member(candidate):
        for _, supports, levels in blocks:
            levels.append(0)
            for j in range(len(levels) - 2, -1, -1):
                moved = supports[candidate] & levels[j]
                levels[j] ^= moved
                levels[j + 1] |= moved

    def gain(candidate):
        total = 0
        for copies, supports, levels in blocks:
            supporters = supports[candidate]
            total += copies * sum(weight * (supporters & group).bit_count()
                                  for weight, group in zip(units, levels) if weight and group)
        return Fraction(total, denominator)

    chosen = set(partial)
    remaining = [c for c in range(instance.m) if c not in chosen]
    for candidate in partial:
        add_member(candidate)
    while len(chosen) < instance.k:
        winner = max(remaining, key=gain)
        remaining.remove(winner)
        chosen.add(winner)
        add_member(winner)
    return tuple(sorted(chosen))


@register_rule("seq_thiele", goal="tradeoff", guarantees=(), complexity="polynomial",
               reference="Sequential Thiele method, Thiele (1895)", partial=False)
def seq_thiele(instance: Instance, *, weights) -> Committee:
    """Add candidates in order of marginal Thiele gain, breaking ties by index."""
    return _seq_thiele(instance, (), weights)


@register_rule("pav", goal="proportionality-endogenous",
               guarantees=("ejr+", "ejr", "pjr+", "pjr", "jr"), complexity="NP-hard",
               reference="Thiele (1895), Brill and Peters (2023)", partial=False)
def pav(instance: Instance, *, limit=2_000_000) -> Committee:
    """Maximize the harmonic Thiele score."""
    return thiele(instance, weights=_pav_weights(instance.k), limit=limit)


@register_rule("seq_pav", goal="proportionality-endogenous", guarantees=(), complexity="polynomial",
               reference="Sequential Thiele method, Thiele (1895)", partial=False)
def seq_pav(instance: Instance) -> Committee:
    """Greedily maximize the marginal harmonic Thiele score."""
    return seq_thiele(instance, weights=_pav_weights(instance.k))
