"""Exact size thresholds shared by every axiom, rule and optimizer.

All comparisons of the form ``|S| >= ell * n / k`` must go through this
module so that every component agrees on boundary cases.  Nothing here uses
floating-point arithmetic.

``strength`` relaxes an axiom continuously.  A group of size ``|S|`` is
entitled to ``ell`` seats iff ``|S| >= ell * n / (k * strength)``:

* ``strength = 1`` is the textbook condition;
* ``0 < strength < 1`` asks for larger groups, i.e. a weaker axiom;
* ``strength = 0`` entitles no group, i.e. the axiom is vacuous.
"""
from __future__ import annotations

from fractions import Fraction


def as_fraction(value) -> Fraction:
    """Exact rational for ints, Fractions, decimal strings and decimal floats.

    Floats are read through ``repr`` so that ``0.1`` means one tenth and not
    its binary expansion.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("booleans are not valid numeric parameters")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        return Fraction(repr(float(value)))
    return Fraction(value)


def _strength(strength) -> Fraction:
    value = as_fraction(strength)
    if value < 0:
        raise ValueError("strength must be non-negative")
    return value


def meets_quota(size: int, ell: int, n: int, k: int, strength=1) -> bool:
    """True iff a group of ``size`` voters is entitled to ``ell`` seats."""
    if ell < 1:
        raise ValueError("ell must be a positive integer")
    s = _strength(strength)
    return s > 0 and size * k * s >= ell * n


def min_group_size(ell: int, n: int, k: int, strength=1) -> int | None:
    """Smallest group size entitled to ``ell`` seats (``None`` if no size is)."""
    if ell < 1:
        raise ValueError("ell must be a positive integer")
    s = _strength(strength)
    if s == 0:
        return None
    bound = Fraction(ell * n) / (k * s)
    return -(-bound.numerator // bound.denominator)


def max_justified_seats(size: int, n: int, k: int, strength=1) -> int:
    """Largest ``ell >= 0`` such that ``size`` voters are entitled to ``ell`` seats."""
    bound = Fraction(size * k) * _strength(strength) / n
    return bound.numerator // bound.denominator


def proportional_seats(group_size: int, n: int, k: int) -> int:
    """``q_S = floor(k * |S| / n)``: the proportional quota of an exogenous group."""
    return (k * group_size) // n
