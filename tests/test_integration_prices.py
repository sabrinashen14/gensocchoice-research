"""Exact price families and independent coverage and Pareto acceptance tests."""

import math
import random
import unittest
from fractions import Fraction
from itertools import combinations

from method.core import Instance, constraint, get_axiom
from method.core.thresholds import meets_quota


FAMILY = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")


def _ratio(unconstrained, constrained):
    if not constrained.feasible:
        return math.inf
    if constrained.value == 0:
        return math.inf if unconstrained.value else Fraction(1)
    return Fraction(unconstrained.value) / Fraction(constrained.value)


def _scores(instance, committee):
    utilities = [len(ballot.intersection(committee)) for ballot in instance.approvals]
    return sum(utilities), sum(u > 0 for u in utilities)


def _jr(instance, committee):
    uncovered = [a for a in instance.approvals if a.isdisjoint(committee)]
    return not any(meets_quota(sum(c in a for a in uncovered), 1, instance.n, instance.k)
                   for c in range(instance.m))


def _random_profiles():
    rng = random.Random(93001)
    for trial in range(200):
        m = rng.randint(3, 7)
        k = rng.randint(2, min(4, m - 1))
        n = rng.randint(2, 12)
        candidates = list(range(m))
        rng.shuffle(candidates)
        if trial % 3 == 0:
            p = rng.choice((0.15, 0.4, 0.7))
            ballots = [tuple(c for c in candidates if rng.random() < p) for _ in range(n)]
        elif trial % 3 == 1:
            parties = rng.randint(2, min(m, 4))
            lists = [tuple(candidates[i::parties]) for i in range(parties)]
            ballots = [rng.choice(lists) for _ in range(n)]
        else:
            width = rng.randint(2, k)
            bloc = rng.randint((n + 1) // 2, n - 1)
            ballots = [tuple(candidates[:width])] * bloc
            ballots.extend((rng.choice(candidates[width:]),) for _ in range(n - bloc))
        rng.shuffle(ballots)
        yield Instance(ballots, m, k)


class PriceIntegrationTests(unittest.TestCase):
    def assert_price(self, instance, objective, specs, expected):
        from method.optimize.brute import best_committee
        from method.optimize.price import price

        free = best_committee(instance, objective)
        limited = best_committee(instance, objective, specs)
        context = (instance.to_dict(), objective, specs, free, limited)
        self.assertIs(free.feasible, True, context)
        self.assertEqual(_ratio(free, limited), expected, context)
        self.assertEqual(price(instance, objective, specs), float(expected), context)
        return limited

    def test_family_a_welfare_prices(self):
        for s in (2, 3):
            k = s ** 2
            ballots = [tuple(range(k))] * s + [(k + i,) for i in range(k - s)]
            instance = Instance(ballots, 2 * k - s, k)
            # All k-s private candidates must win. The remaining s seats serve the bloc.
            expected = Fraction(s ** 2, 2 * s - 1)
            for axiom in FAMILY if s == 2 else ("jr", "ejr+"):
                with self.subTest(s=s, axiom=axiom):
                    self.assert_price(instance, "sw", [constraint(axiom)], expected)

    def test_family_b_coverage_prices(self):
        for k in (2, 4, 6):
            half = k // 2
            ballots = [tuple(range(half))] * k + [(half + i,) for i in range(k)]
            instance = Instance(ballots, half + k, k)
            # One common winner suffices for JR. PJR requires all half of them.
            for axiom in ("jr", "pjr", "ejr", "ejr+"):
                expected = Fraction(1) if axiom == "jr" else Fraction(2 * k - 1, k + half)
                with self.subTest(k=k, axiom=axiom):
                    self.assert_price(instance, "cov", [constraint(axiom)], expected)

    def test_family_c_attributed_welfare_prices(self):
        for k, r in ((2, 3), (3, 2), (3, 4), (4, 3)):
            private = (k - 1) * r
            ballots = [tuple(range(k))] * r + [(k + i,) for i in range(private)]
            groups = tuple(g for g in range(k) for _ in range(r))
            instance = Instance(ballots, k + private, k, voter_attributes={"group": groups})
            with self.subTest(k=k, r=r):
                self.assert_price(instance, "sw", [constraint("exo", attributes=("group",))],
                                  Fraction(k * r, r + k - 1))

    def test_every_coverage_maximizer_satisfies_jr(self):
        checker = get_axiom("jr")
        for instance in _random_profiles():
            coverage = {w: _scores(instance, w)[1] for w in combinations(range(instance.m), instance.k)}
            largest = max(coverage.values())
            for committee, value in coverage.items():
                if value == largest:
                    context = (instance.to_dict(), committee, value)
                    self.assertTrue(_jr(instance, committee), context)
                    self.assertIs(checker(instance, committee).satisfied, True, context)

    def test_coverage_price_bounds_and_observed_maxima(self):
        from method.optimize.brute import best_committee

        maxima = dict.fromkeys(FAMILY, Fraction(0))
        first_violation = {}
        for trial, instance in enumerate(_random_profiles()):
            free = best_committee(instance, "cov")
            brute_max = max(_scores(instance, w)[1] for w in combinations(range(instance.m), instance.k))
            self.assertIs(free.feasible, True, instance.to_dict())
            self.assertEqual(free.value, brute_max, instance.to_dict())
            for name in FAMILY:
                limited = best_committee(instance, "cov", [constraint(name)])
                if limited.feasible:
                    context = (name, instance.to_dict(), limited)
                    self.assertEqual(_scores(instance, limited.committee)[1], limited.value, context)
                    self.assertIs(get_axiom(name)(instance, limited.committee).satisfied, True, context)
                value = _ratio(free, limited)
                maxima[name] = max(maxima[name], value)
                bound = Fraction(1) if name == "jr" else Fraction(4, 3)
                if not 1 <= value <= bound and name not in first_violation:
                    first_violation[name] = (trial, instance.to_dict(), free, limited, value, bound)
        print("Maximum coverage prices on 200 profiles (seed 93001) were "
              + ", ".join(f"{name}={maxima[name]}" for name in FAMILY), flush=True)
        for name in FAMILY:
            with self.subTest(axiom=name):
                self.assertNotIn(name, first_violation, first_violation.get(name))

    def test_exo_attributes_are_individually_feasible_and_jointly_infeasible(self):
        instance = Instance([(0,), (0,), (1,), (1,), (2,), (2,)], 3, 2,
                            {"t": (1, 2, 2, 2, 1, 1), "t2": (1, 1, 2, 2, 1, 2)})
        for attribute, only_committee in (("t", (1, 2)), ("t2", (0, 1))):
            limited = self.assert_price(instance, "sw", [constraint("exo", attributes=(attribute,))],
                                        Fraction(1))
            self.assertEqual(limited.committee, only_committee)
        for objective in ("sw", "cov"):
            limited = self.assert_price(instance, objective, [constraint("exo", attributes=("t", "t2"))],
                                        math.inf)
            self.assertIs(limited.feasible, False)

    def test_div_attributes_are_individually_feasible_and_jointly_infeasible(self):
        instance = Instance([(0,), (1,), (2,)], 3, 2,
                            candidate_attributes={"t": (1, 1, 2), "t2": (1, 1, 2)})
        quotas = {"t": {1: (1, 1), 2: (1, 1)}, "t2": {1: (2, 2), 2: (0, 0)}}
        for attribute, lex_first in (("t", (0, 2)), ("t2", (0, 1))):
            spec = constraint("div", quotas={attribute: quotas[attribute]})
            self.assertEqual(self.assert_price(instance, "sw", [spec], Fraction(1)).committee, lex_first)
        for objective in ("sw", "cov"):
            self.assertIs(self.assert_price(instance, objective, [constraint("div", quotas=quotas)],
                                            math.inf).feasible, False)

    def test_feasible_zero_optimum_and_zero_over_zero(self):
        instance = Instance([(4,), (5,), (4, 5)], 6, 4, candidate_attributes={"t": (1, 1, 2, 2, 3, 3)})
        spec = constraint("div", quotas={"t": {1: (2, 4), 2: (2, 4), 3: (0, 4)}})
        for objective in ("sw", "cov"):
            limited = self.assert_price(instance, objective, [spec], math.inf)
            self.assertIs(limited.feasible, True)
            self.assertEqual((limited.committee, limited.value), ((0, 1, 2, 3), 0))
            self.assert_price(instance.with_approvals([()] * instance.n), objective, [spec], Fraction(1))


class FrontierIntegrationTests(unittest.TestCase):
    def test_pareto_frontier_is_nondominated_and_complete(self):
        from method.optimize.frontier import pareto_frontier

        for instance in _random_profiles():
            values = {w: _scores(instance, w) for w in combinations(range(instance.m), instance.k)}
            for specs in ([], [constraint("jr")]):
                feasible = {w: v for w, v in values.items() if not specs or _jr(instance, w)}
                points = set(feasible.values())
                expected = {(s, c) for s, c in points if not any(
                    u >= s and v >= c and (u, v) != (s, c) for u, v in points)}
                frontier = pareto_frontier(instance, specs)
                context = (instance.to_dict(), specs, frontier)
                self.assertEqual({(s, c) for s, c, _ in frontier}, expected, context)
                for sw, cov, committee in frontier:
                    self.assertIn(committee, feasible, context)
                    self.assertEqual(feasible[committee], (sw, cov), context)

    def test_tradeoff_curve_is_nonincreasing_in_alpha(self):
        from method.optimize.frontier import tradeoff_curve

        # The nondominated (sw, cov) pairs are (10, 5) and (7, 7).
        instance = Instance([(0, 1)] * 5 + [(2,)] * 2 + [(3,)] * 2, 4, 2)
        alphas = [0, 0.25, 0.5, 0.75, 1]
        for maximize in ("sw", "cov"):
            for specs in ([], [constraint("jr")]):
                curve = tradeoff_curve(instance, specs, alphas=alphas, maximize=maximize)
                self.assertEqual([alpha for alpha, _ in curve], alphas)
                values = [value for _, value in curve]
                self.assertTrue(all(x >= y for x, y in zip(values, values[1:])), curve)
                self.assertGreater(values[0], values[-1], curve)

    def test_feasible_fraction_matches_exhaustive_jr_count(self):
        from method.optimize.brute import feasible_fraction

        for instance in _random_profiles():
            committees = list(combinations(range(instance.m), instance.k))
            expected = Fraction(sum(_jr(instance, w) for w in committees), len(committees))
            actual = feasible_fraction(instance, [constraint("jr")])
            self.assertEqual(actual, float(expected), (instance.to_dict(), expected))
