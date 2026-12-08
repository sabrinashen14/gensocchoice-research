"""Compare the MILP with exhaustive, voter-level definitions of every modeled axiom."""
import unittest
from fractions import Fraction
from itertools import combinations
from random import Random
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult, milp

from method.core import Instance, TooLargeError, constraint
from method.optimize.brute import best_committee
from method.optimize.ilp import SUPPORTED_CONSTRAINTS, best_committee_ilp, supports


def _holds(instance, committee, utilities, spec):
    n, m, k = instance.n, instance.m, instance.k
    params = spec.params
    strength = params.get("strength", 1)
    if spec.name in ("jr", "ejr+"):
        for c in range(m):
            if spec.name == "ejr+" and c in committee:
                continue
            for ell in range(1, (k if spec.name == "ejr+" else 1) + 1):
                # All deficient supporters form the largest possible violating group.
                size = sum(c in ballot and u < ell for ballot, u in zip(instance.approvals, utilities))
                if size * k * strength >= ell * n:
                    return False
    elif spec.name == "ejr":
        for ell in range(1, k + 1):
            deficient = [b for b, u in zip(instance.approvals, utilities) if u < ell]
            for size in range(1, len(deficient) + 1):
                if size * k * strength >= ell * n:
                    # Every larger violating coalition contains one of this minimum size.
                    if any(len(frozenset.intersection(*group)) >= ell for group in combinations(deficient, size)):
                        return False
                    break
    elif spec.name == "exo":
        attributes = params.get("attributes", instance.voter_attributes)
        if isinstance(attributes, str):
            attributes = (attributes,)
        for attribute in attributes:
            labels = instance.voter_attributes[attribute]
            for group in set(labels) - {None}:
                ballots = [b for b, d in zip(instance.approvals, labels) if d == group]
                seats = k * len(ballots) // n
                scores = [sum(c in b for b in ballots) for c in range(m)]
                threshold = sum(sorted(scores, reverse=True)[:seats])
                if sum(scores[c] for c in committee) < strength * threshold:
                    return False
    elif spec.name == "div":
        for attribute, quotas in params["quotas"].items():
            labels = instance.candidate_attributes[attribute]
            for value, (lower, upper) in quotas.items():
                count = sum(labels[c] == value and labels[c] is not None for c in committee)
                if not lower <= count <= upper:
                    return False
    else:
        raise AssertionError(f"Missing test definition for {spec.name!r}")
    return True


def _exhaustive(instance, objective, specs):
    best_committee = best_value = None
    for committee in combinations(range(instance.m), instance.k):
        utilities = [len(b.intersection(committee)) for b in instance.approvals]
        if not all(_holds(instance, committee, utilities, spec) for spec in specs):
            continue
        if objective == "sw":
            value = sum(utilities)
        elif objective == "cov":
            value = sum(u > 0 for u in utilities)
        else:
            value = sum((sum(objective[:u]) for u in utilities), Fraction(0))
        if best_value is None or value > best_value:
            best_committee, best_value = committee, value
    return best_committee, best_value


def _random_case(rng, repeat, objective_name, names):
    n, m = rng.randint(3, 12), rng.randint(2, 8)
    k = rng.randint(1, min(m, 4))
    pool = []
    for _ in range(rng.randint(1, n - 1)):
        probability = rng.uniform(0.1, 0.9)
        pool.append(frozenset(c for c in range(m) if rng.random() < probability))
    ballots = [pool[0], pool[0]] + rng.choices(pool, k=n - 2)
    rng.shuffle(ballots)
    voters = {name: rng.choices((0, 0, 1, 2, None), k=n) for name in ("district", "age")}
    candidates = {name: rng.choices((0, 1, 2, None), k=m) for name in ("class", "region")}
    instance = Instance(ballots, m, k, voters, candidates)

    objective = objective_name
    if objective_name == "thiele":
        if repeat % 2 == 0:
            objective = tuple(Fraction(1, j) for j in range(1, k + 1))
        else:
            objective = (Fraction(1),) + tuple(Fraction(rng.randint(-2, 3), rng.randint(1, 4))
                                                for _ in range(1, k))
    strengths = (1, Fraction(2, 3), Fraction(1, 2))
    specs = []
    for i, name in enumerate(names):
        strength = strengths[(repeat + i) % len(strengths)]
        if name == "div":
            quotas = {}
            sample = rng.sample(range(m), k)
            for attribute in ("class", "region")[:1 + repeat % 2]:
                quotas[attribute] = {}
                for value in range(3):
                    count = sum(candidates[attribute][c] == value for c in sample)
                    quotas[attribute][value] = (rng.randint(0, count), rng.randint(count, k))
            if repeat % 5 == 0:
                quotas["class"][rng.randrange(3)] = (k, k)
            specs.append(constraint(name, quotas=quotas))
        elif name == "exo" and repeat % 2:
            specs.append(constraint(name, attributes="district", strength=strength))
        else:
            specs.append(constraint(name, strength=strength))
    return instance, objective, specs


class TestOptimizeILP(unittest.TestCase):
    def test_random_against_exhaustive(self):
        names = ("jr", "ejr+", "exo", "div", "ejr")
        choices = [()] + [(name,) for name in names] + list(combinations(names, 2))
        seed = 90100
        for repeat in range(10):
            for objective_name in ("sw", "cov", "thiele"):
                for combination in choices:
                    seed += 1
                    with self.subTest(seed=seed, objective=objective_name, constraints=combination):
                        instance, objective, specs = _random_case(Random(seed), repeat, objective_name, combination)
                        committee, value = _exhaustive(instance, objective, specs)
                        result = best_committee_ilp(instance, objective, specs)
                        self.assertEqual(result.feasible, committee is not None)
                        self.assertEqual((result.committee, result.value), (committee, value))
                        self.assertEqual(result.method, "ilp")
                        self.assertGreaterEqual(result.evaluated, 1)

    def test_infeasible_quotas(self):
        instance = Instance(({0, 1}, {2}, {3}), 4, 2, candidate_attributes={
            "color": ("blue", "blue", "red", None), "kind": (0, 0, 1, 1)})
        for quotas in ({"color": {"missing": (1, 2)}}, {"color": {"blue": (2, 1)}},
                       {"color": {"blue": (2, 2)}, "kind": {1: (1, 2)}}):
            with self.subTest(quotas=quotas):
                result = best_committee_ilp(instance, "sw", [constraint("div", quotas=quotas)])
                self.assertFalse(result.feasible)
                self.assertEqual(result.evaluated, 1)

    def test_welfare_cost_of_jr(self):
        ballots = [range(16)] * 4 + [(c,) for c in range(16, 28)]
        instance = Instance(ballots, 28, 16)
        free = best_committee_ilp(instance, "sw", ())
        fair = best_committee_ilp(instance, "sw", ("jr",))
        self.assertEqual((free.committee, free.value), (tuple(range(16)), 64))
        self.assertEqual((fair.committee, fair.value), (tuple(range(4)) + tuple(range(16, 28)), 28))
        self.assertEqual(best_committee(instance, "sw", ["jr"], method="auto"), fair)
        ejr = best_committee_ilp(instance, "sw", ["ejr"])
        self.assertEqual((ejr.committee, ejr.value), (fair.committee, 28))

    def test_ejr_plus_short_ballots_and_winner_exemption(self):
        instance = Instance(({2}, {2}), 3, 2)
        result = best_committee_ilp(instance, "cov", ["ejr+"])
        self.assertEqual((result.committee, result.value), ((0, 2), 2))
        instance = Instance(({1, 2}, {1, 2}), 3, 2)
        self.assertEqual(best_committee_ilp(instance, "cov", ["jr"]).committee, (0, 1))
        self.assertEqual(best_committee_ilp(instance, "cov", ["ejr+"]).committee, (1, 2))

    def test_ejr_cuts_and_distinction_from_ejr_plus(self):
        # Keeping candidate zero leaves two cohesive voters with utility one.
        instance = Instance(({1, 2}, {1, 2}), 3, 2, candidate_attributes={"keep": (1, 0, 0)})
        force_zero = constraint("div", quotas={"keep": {1: (1, 1)}})
        for objective in ("sw", "cov", (1, Fraction(1, 2))):
            with self.subTest(objective=objective):
                result = best_committee_ilp(instance, objective, ["ejr", force_zero])
                self.assertFalse(result.feasible)
                self.assertGreaterEqual(result.evaluated, 2)
                self.assertEqual(best_committee_ilp(instance, objective, ["ejr"]).committee, (1, 2))

        # All four voters share one unelected candidate, but do not share two.
        split = Instance(({0, 1}, {0, 1}, {0, 2}, {0, 2}), 3, 2, candidate_attributes={"omit": (1, 0, 0)})
        exclude_zero = constraint("div", quotas={"omit": {1: (0, 0)}})
        self.assertEqual(best_committee_ilp(split, "sw", ["ejr", exclude_zero]).committee, (1, 2))
        self.assertFalse(best_committee_ilp(split, "sw", ["ejr+", exclude_zero]).feasible)

    def test_exact_strength_and_ignored_parameters(self):
        instance = Instance(({0, 1}, {1}), 2, 1, {"zone": ("A", "A")}, {"kind": (0, 1)})
        div = constraint("div", quotas={"kind": {0: (1, 1)}}, budget=0)
        for delta, feasible in ((0, True), (Fraction(1, 2**80), False)):
            exo = constraint("exo", attributes=iter(["zone"]), strength=Fraction(1, 2) + delta, budget=0)
            result = best_committee_ilp(instance, "sw", (div, exo, constraint("jr", strength=0, budget=0)))
            self.assertEqual(result.feasible, feasible)
        for name in ("jr", "ejr+"):
            result = best_committee_ilp(instance, "cov", [constraint(name, strength=0, irrelevant=True)])
            self.assertEqual(result.committee, (1,))

    def test_weights_and_exact_range(self):
        instance = Instance(({0, 1}, {0, 2}), 3, 2)
        weights = (1, Fraction(-7, 4))
        self.assertEqual(best_committee_ilp(instance, weights, ()).committee, (1, 2))
        self.assertEqual(best_committee_ilp(instance, (0, 0), ()).committee, (0, 1))
        for denominator in (2**51, 2**49):
            with self.subTest(denominator=denominator), self.assertRaises(TooLargeError):
                best_committee_ilp(instance, (1, Fraction(1, denominator)), ())
        with self.assertRaises(ValueError):
            best_committee_ilp(instance, (1,), ())
        forced = Instance(({0, 1},), 2, 2)
        self.assertEqual(best_committee_ilp(forced, (1, -(2**50)), ()).value, 1 - 2**50)
        # At the exact-range boundary the largest coefficient exceeds HiGHS's
        # default matrix-entry limit. Two committee ties exercise the optimal-value row.
        tied = Instance(({0, 1, 2},), 4, 2)
        weights = (1, Fraction(1, 2**50 - 1))
        result = best_committee_ilp(tied, weights, ())
        self.assertEqual((result.committee, result.value), ((0, 1), sum(weights)))

    def test_large_signed_weights_preserve_exact_ties(self):
        # Several committees tie exactly, while other scores differ in their low digits.
        ballots = [{0, 1, 2, 3, 5, 6}] * 7 + [{0, 3, 4}] * 5
        instance = Instance(ballots, 7, 4)
        unit = Fraction(1, 2**44)
        weights = (1, 1 + 3 * unit, -1 + 2 * unit, 1 - 4 * unit)
        specs = [constraint("ejr+")]
        expected = _exhaustive(instance, weights, specs)
        result = best_committee_ilp(instance, weights, specs)
        self.assertEqual((result.committee, result.value), expected)

    def test_dispatch_and_solve_count(self):
        instance = Instance(({2}, {2}, {3}), 4, 1)
        self.assertTrue({"jr", "ejr+", "exo", "div", "ejr"}.issubset(SUPPORTED_CONSTRAINTS))
        self.assertTrue(supports("Coverage", ("JR", "EJR_plus")))
        self.assertTrue(supports([Fraction(1)], constraint("jr")))
        predicate = lambda instance, committee: True
        for objective, specs in (("other", []), (predicate, []), ("sw", [predicate]),
                                 ("sw", predicate), ("sw", ["unknown"])):
            self.assertFalse(supports(objective, specs))
            with self.assertRaises(NotImplementedError):
                best_committee_ilp(instance, objective, specs)
        for lexicographic in (False, True):
            with patch("method.optimize.ilp.milp", wraps=milp) as solver:
                result = best_committee_ilp(instance, "welfare", (), lexicographic=lexicographic)
                self.assertEqual((result.committee, result.value), ((2,), 2))
                self.assertEqual(result.evaluated, solver.call_count)
                if not lexicographic:
                    self.assertEqual(result.evaluated, 1)
                self.assertTrue(all(call.kwargs["options"]["mip_rel_gap"] == 0 for call in solver.call_args_list))

    def test_solver_guards(self):
        instance = Instance(({1}, {1}), 2, 1)
        with self.assertRaises(TooLargeError):
            best_committee_ilp(instance, "cov", (), time_limit=0)
        stopped = OptimizeResult(status=1, message="Time limit reached", x=np.array([1, 0]), fun=0)
        with patch("method.optimize.ilp.milp", return_value=stopped), self.assertRaises(TooLargeError):
            best_committee_ilp(instance, "sw", ())
        for objective, specs, x, reported, message in (("sw", (), [0, 1], -1, "objective"),
                                                       ("cov", ["jr"], [1, 0, 0], 0, "violates jr")):
            mock = OptimizeResult(status=0, message="Optimal", x=np.array(x), fun=reported)
            with patch("method.optimize.ilp.milp", return_value=mock), self.assertRaisesRegex(RuntimeError, message):
                best_committee_ilp(instance, objective, specs)
        error = OptimizeResult(status=2, message="(HiGHS Status 2: Model error)")
        with patch("method.optimize.ilp.milp", return_value=error), self.assertRaises(RuntimeError):
            best_committee_ilp(instance, "cov", ())

    def test_scale(self):
        rng = Random(2121)
        instance = Instance([frozenset(c for c in range(60) if rng.random() < 0.5)
                             for _ in range(2000)], 60, 10)
        for objective, name in (("cov", "jr"), ("sw", "ejr+")):
            start = perf_counter()
            result = best_committee_ilp(instance, objective, [name], time_limit=59)
            elapsed = perf_counter() - start
            self.assertTrue(result.feasible)
            self.assertEqual(len(result.committee), 10)
            self.assertLess(elapsed, 60)
            print(f"{objective} with {name} took {elapsed:.3f} s ({result.evaluated} MILP solves)", flush=True)


if __name__ == "__main__":
    unittest.main()
