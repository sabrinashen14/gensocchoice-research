"""Exact marginal weights and scores for approval-based Thiele objectives."""
from collections.abc import Iterable
from fractions import Fraction
from itertools import accumulate, islice
from operator import index

from method.core import Instance, as_fraction
from .basic import _utility_counts


def _ranks(k: int) -> range:
    k = index(k)
    if k < 0:
        raise ValueError("the number of weights must be non-negative")
    return range(1, k + 1)


def av_weights(k: int) -> tuple[Fraction, ...]:
    """Unit marginal weight for every approved member."""
    return (Fraction(1),) * len(_ranks(k))


def cc_weights(k: int) -> tuple[Fraction, ...]:
    """Unit weight for the first approved member and zero thereafter."""
    return tuple(Fraction(j == 1) for j in _ranks(k))


def pav_weights(k: int) -> tuple[Fraction, ...]:
    """Harmonic marginal weights."""
    return tuple(Fraction(1, j) for j in _ranks(k))


def power_weights(alpha, k: int) -> tuple[Fraction, ...]:
    """Return j**(-alpha), approximating nonintegral powers to denominator 10**9."""
    exponent = as_fraction(alpha)
    ranks = _ranks(k)
    if exponent.denominator == 1:
        return tuple(Fraction(j) ** -exponent.numerator for j in ranks)
    return tuple(Fraction(j ** -float(exponent)).limit_denominator(10**9) for j in ranks)


def geometric_weights(p, k: int) -> tuple[Fraction, ...]:
    """Geometric marginal weights with common ratio 1/p."""
    base = as_fraction(p)
    return tuple(base ** (1 - j) for j in _ranks(k))


def thiele_score(instance: Instance, committee: Iterable[int], weights: Iterable) -> Fraction:
    """Sum the marginal weights up to each voter's attained utility."""
    counts = _utility_counts(instance, committee)
    marginals = map(as_fraction, islice(weights, len(counts) - 1))
    cumulative = tuple(accumulate(marginals, initial=Fraction(0)))
    if any(counts[len(cumulative):]):
        raise ValueError("missing a Thiele weight for an attained utility")
    return sum((score * count for score, count in zip(cumulative, counts)), Fraction(0))
