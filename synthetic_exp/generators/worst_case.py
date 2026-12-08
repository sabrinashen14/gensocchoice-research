"""Constructions witnessing prices, infeasibility, and separations of axioms."""
from fractions import Fraction
from itertools import chain, repeat
from math import inf

from method.core import Instance, Quotas
from ._sampling import metadata, positive


def _bloc_and_singletons(shared, voters, private):
    """The first voters approve the shared alternatives, then each voter has a private one."""
    return chain(repeat(range(shared), voters), ((c,) for c in range(shared, shared + private)))


def lackner_skowron(s) -> Instance:
    """Welfare price of JR at the square committee size k = s²."""
    s = positive(s, "s")
    k = s * s
    m = 2 * k - s
    meta = metadata("lackner_skowron", k, m, k, s=s, optimal_sw=s * k,
                    optimal_sw_jr=2 * k - s, price_sw_jr=float(Fraction(k, 2 * s - 1)))
    return Instance(_bloc_and_singletons(k, s, k - s), m, k, meta=meta)


def elkind_coverage(k) -> Instance:
    """Coverage price of PJR for an even committee size."""
    k = positive(k, "k")
    if k % 2:
        raise ValueError("elkind_coverage requires even k")
    m = 3 * k // 2
    meta = metadata("elkind_coverage", 2 * k, m, k, optimal_cov=2 * k - 1,
                    optimal_cov_pjr=m, price_cov_pjr=float(Fraction(2 * k - 1, m)))
    return Instance(_bloc_and_singletons(k // 2, k, k), m, k, meta=meta)


def exo_single_attribute(k, r) -> Instance:
    """One attribute partitions the electorate into k groups of r voters."""
    k, r = positive(k, "k"), positive(r, "r")
    n = k * r
    m = k + (k - 1) * r
    groups = {"group": tuple(group for group in range(k) for _ in range(r))}
    meta = metadata("exo_single_attribute", n, m, k, r=r, optimal_sw=n,
                    optimal_sw_exo=r + k - 1, price_sw_exo=float(Fraction(n, r + k - 1)))
    return Instance(_bloc_and_singletons(k, r, n - r), m, k, voter_attributes=groups, meta=meta)


def exo_two_attributes_infeasible() -> Instance:
    """Each voter partition admits a fair committee on its own."""
    groups = {"t": (1, 2, 2, 2, 1, 1), "t2": (1, 1, 2, 2, 1, 2)}
    meta = metadata("exo_two_attributes_infeasible", 6, 3, 2, optimal_sw=4,
                    optimal_sw_exo=None, price_sw_exo=inf)
    return Instance(((0,), (0,), (1,), (1,), (2,), (2,)), 3, 2, voter_attributes=groups, meta=meta)


def fpjr_pav_example() -> Instance:
    """Kalayci, Liu and Kempe, Example 3.4. The PAV committee violates FPJR."""
    ballots = ((0, 1, 2, 3), (0, 1, 2, 4), (0, 1, 2, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14))
    meta = metadata("fpjr_pav_example", 6, 15, 12, committee=(0, 1, 2, *range(6, 15)),
                    optimal_sw=18, optimal_cov=6)
    return Instance(ballots, 15, 12, meta=meta)


def fjr_not_ejr_plus_example() -> Instance:
    """The two private candidates form an FJR committee that violates EJR+."""
    meta = metadata("fjr_not_ejr_plus_example", 2, 3, 2, committee=(1, 2),
                    optimal_sw=3, optimal_cov=2)
    return Instance(((0, 1), (0, 2)), 3, 2, meta=meta)


def div_two_attributes_infeasible() -> tuple[Instance, Quotas]:
    """Individually feasible candidate quotas demand incompatible class counts."""
    attributes = {"t": (1, 1, 2), "t2": (1, 1, 2)}
    quotas = {"t": {1: (1, 1), 2: (1, 1)}, "t2": {1: (2, 2), 2: (0, 0)}}
    meta = metadata("div_two_attributes_infeasible", 3, 3, 2, optimal_sw=2,
                    optimal_sw_div=None, price_sw_div=inf)
    return Instance(((0,), (1,), (2,)), 3, 2, candidate_attributes=attributes, meta=meta), quotas


def div_infinite_price() -> tuple[Instance, Quotas]:
    """Two voters approve both candidates of the class excluded by the lower quotas."""
    attributes = {"t": (1, 1, 2, 2, 3, 3)}
    quotas = {"t": {1: (2, 4), 2: (2, 4), 3: (0, 4)}}
    meta = metadata("div_infinite_price", 2, 6, 4, optimal_sw=4, optimal_sw_div=0,
                    optimal_cov=2, optimal_cov_div=0, price_sw_div=inf, price_cov_div=inf)
    return Instance(((4, 5), (4, 5)), 6, 4, candidate_attributes=attributes, meta=meta), quotas
