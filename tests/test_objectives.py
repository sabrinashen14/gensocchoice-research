"""Independent voter-by-voter checks of the objectives and utility statistics."""
import random
import unittest
from fractions import Fraction
from itertools import combinations

from method.core import OBJECTIVES, Instance, get_objective
from method.objectives.basic import cov, sw
from method.objectives.metrics import group_utilities, utility_profile
from method.objectives.thiele import (
    av_weights, cc_weights, geometric_weights, pav_weights, power_weights, thiele_score,
)


def reference_profile(utilities):
    n, total = len(utilities), sum(utilities)
    bottom_size = (n + 9) // 10
    gaps = sum(abs(a - b) for a in utilities for b in utilities)
    return {
        "min": min(utilities),
        "mean": total / n,
        "bottom10_mean": sum(sorted(utilities)[:bottom_size]) / bottom_size,
        "zero_share": utilities.count(0) / n,
        "gini": gaps / (2 * n * total) if total else 0.0,
    }


def reference_groups(utilities, values):
    groups = {}
    for utility, value in zip(utilities, values):
        if value is not None:
            groups.setdefault(value, []).append(utility)
    return {value: {"size": len(group), "total": sum(group), "mean": sum(group) / len(group)}
            for value, group in groups.items()}


class ObjectiveTests(unittest.TestCase):
    def test_registry(self):
        for name, fn, goal in (("sw", sw, "excellence"), ("cov", cov, "diversity-voters")):
            self.assertIs(get_objective(name), fn)
            self.assertEqual(OBJECTIVES[name].goal, goal)

    def test_weight_families(self):
        k = 9
        ranks = range(1, k + 1)
        examples = [
            (av_weights(k), (1,) * k),
            (cc_weights(k), (1,) + (0,) * (k - 1)),
            (pav_weights(k), tuple(Fraction(1, j) for j in ranks)),
            (power_weights(0, k), (1,) * k),
            (power_weights(2.0, k), tuple(Fraction(1, j * j) for j in ranks)),
            (power_weights(12, k), tuple(Fraction(1, j**12) for j in ranks)),
            (power_weights(-3, k), tuple(j**3 for j in ranks)),
            (power_weights(Fraction(1, 2), k),
             tuple(Fraction(j ** -0.5).limit_denominator(10**9) for j in ranks)),
            (geometric_weights(1.5, k), tuple(Fraction(2, 3) ** (j - 1) for j in ranks)),
        ]
        for actual, expected in examples:
            self.assertIsInstance(actual, tuple)
            self.assertEqual(actual, expected)
            self.assertTrue(all(isinstance(w, Fraction) for w in actual))
        for factory in (av_weights, cc_weights, pav_weights):
            self.assertEqual(factory(0), ())
            with self.assertRaises(ValueError):
                factory(-1)

    def test_all_committees_against_individual_voters(self):
        rng = random.Random(4313)
        for trial in range(32):
            m, n = rng.randint(1, 6), rng.randint(1, 23)
            k = rng.randint(1, m)
            types = [frozenset(c for c in range(m) if rng.random() < 0.45) for _ in range(6)]
            ballots = tuple(rng.choice(types) for _ in range(n))
            values = tuple(rng.choice((None, 1, "west")) for _ in range(n))
            instance = Instance(ballots, m, k, voter_attributes={"district": values})
            weights = tuple(Fraction(2, j + 1) for j in range(1, k + 1))
            for size in range(k + 1):
                for committee in combinations(range(m), size):
                    with self.subTest(trial=trial, committee=committee):
                        utilities = [sum(c in ballot for c in committee) for ballot in ballots]
                        self.assertEqual(sw(instance, committee), sum(utilities))
                        self.assertEqual(cov(instance, committee), sum(u > 0 for u in utilities))
                        expected = sum(sum(weights[:u]) for u in utilities)
                        score = thiele_score(instance, committee, weights)
                        self.assertIsInstance(score, Fraction)
                        self.assertEqual(score, expected)
                        self.assertEqual(utility_profile(instance, committee), reference_profile(utilities))
                        self.assertEqual(group_utilities(instance, committee, "district"),
                                         reference_groups(utilities, values))

    def test_bottom_decile_and_zero_utilities(self):
        instance = Instance(((), (0,)) + ((0, 1),) * 9, 2, 2, voter_attributes={"t": (None,) * 11})
        profile = utility_profile(instance, (0, 1))
        self.assertEqual(profile["bottom10_mean"], 0.5)
        self.assertEqual(profile["gini"], 28 / (11 * 19))
        self.assertEqual(utility_profile(instance, ()), reference_profile([0] * 11))
        self.assertEqual(group_utilities(instance, (0, 1), "t"), {})

    def test_thiele_prefixes_for_partial_committees(self):
        instance = Instance(((1, 2), (1, 2), (2,), ()), 4, 3)
        self.assertEqual(thiele_score(instance, (), ()), Fraction(0))
        self.assertEqual(thiele_score(instance, iter((2, 1)), (1, 0.1)), Fraction(16, 5))
        self.assertEqual(thiele_score(instance, (0, 3), ()), Fraction(0))
        with self.assertRaises(ValueError):
            thiele_score(instance, (1, 2), (1,))


if __name__ == "__main__":
    unittest.main()
