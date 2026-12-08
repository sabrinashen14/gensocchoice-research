"""Independent small-election oracles and integration tests for exact optimization."""
import json
import math
import random
import resource
import subprocess
import sys
import unittest
from fractions import Fraction
from itertools import combinations
from time import perf_counter
from unittest.mock import patch

from method.api import solve
from method.core import (OBJECTIVES, CheckResult, Constraint, InfeasibleError, Instance,
                         TooLargeError, UndecidedError, constraint, get_rule, min_group_size,
                         register_objective)
from method.optimize.brute import (best_committee, candidate_prevalence, committee_count,
                                   feasible_fraction)
from method.optimize.explain import explain_loss
from method.optimize.frontier import pareto_frontier, tradeoff_curve
from method.optimize.price import price, price_exact, rule_ratio


def _sw(instance, members):
    return sum(len(ballot.intersection(members)) for ballot in instance.approvals)


def _cov(instance, members):
    return sum(not ballot.isdisjoint(members) for ballot in instance.approvals)


def _thiele(weights):
    def score(instance, members):
        return sum((sum(weights[:len(ballot.intersection(members))])
                    for ballot in instance.approvals), Fraction(0))
    return score


def _jr(instance, members):
    unrepresented = [ballot for ballot in instance.approvals if ballot.isdisjoint(members)]
    quota = min_group_size(1, instance.n, instance.k)
    return all(sum(c in ballot for ballot in unrepresented) < quota for c in range(instance.m))


def _committees(instance, predicates=()):
    return [w for w in combinations(range(instance.m), instance.k)
            if all(predicate(instance, w) for predicate in predicates)]


def _optimum(instance, score, predicates=()):
    committees = _committees(instance, predicates)
    if not committees:
        return None, None
    winner = max(committees, key=lambda w: score(instance, w))
    return winner, score(instance, winner)


def _frontier(instance, predicates):
    pairs = {}
    for w in _committees(instance, predicates):
        pairs.setdefault((_sw(instance, w), _cov(instance, w)), w)
    return sorted(((s, c, w) for (s, c), w in pairs.items()
                   if not any(x >= s and y >= c and (x, y) != (s, c) for x, y in pairs)),
                  reverse=True)


def _random_instance(rng):
    m = rng.randrange(1, 9)
    ballots = [tuple(c for c in range(m) if rng.random() < 0.4) for _ in range(rng.randrange(1, 12))]
    return Instance(ballots, m, rng.randint(1, m))


def _shares(instance, committees, predicate):
    feasible = [w for w in committees if predicate(instance, w)]
    return (len(feasible) / len(committees),
            tuple(sum(c in w for w in feasible) / len(feasible) for c in range(instance.m)))


def _benchmark():
    # One common candidate covers 220 distinct ballots. Twelve other candidates
    # cover one private voter each. Both optimal committees have closed forms.
    ballots = [(0, *subset) for size in (2, 3) for subset in combinations(range(1, 12), size)]
    instance = Instance(ballots + [(c,) for c in range(12, 24)], 24, 12)
    start = perf_counter()
    results = []
    for objective in ("sw", "cov"):
        result = best_committee(instance, objective, [lambda i, w: True], method="enumeration")
        results.append((result.committee, result.value, result.evaluated))
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return results, elapsed, peak * (1 if sys.platform == "darwin" else 1024)


class ExactOptimizationTests(unittest.TestCase):
    def test_random_optima_and_feasibility(self):
        rng = random.Random(1921)
        for _ in range(32):
            i = _random_instance(rng)
            weights = tuple(Fraction(1, j) for j in range(1, i.k + 1))
            for objective, score in (("sw", _sw), ("cov", _cov), (weights, _thiele(weights))):
                for predicates in ((), (_jr,), (lambda i, w: bool(sum(w) % 2), _jr)):
                    expected = _optimum(i, score, predicates)
                    result = best_committee(i, objective, iter(predicates))
                    self.assertEqual((result.committee, result.value), expected)
                    self.assertEqual(result.feasible, expected[0] is not None)
                    if result.feasible:
                        self.assertIsInstance(result.value, Fraction if objective == weights else int)
                    if not predicates or not result.feasible:
                        self.assertEqual(result.evaluated, math.comb(i.m, i.k))

    def test_constraint_visit_order_and_callbacks(self):
        i = Instance([(0, 2), (0, 2), (4,), (1,)], 5, 2)

        def score(i, w):
            return Fraction(-_sw(i, w), 10**28)

        ordered = sorted(_committees(i), key=lambda w: -score(i, w))
        visited = []

        def accept(i, w):
            visited.append(w)
            return w == ordered[6]

        result = best_committee(i, score, [accept])
        self.assertEqual(visited, ordered[:7])
        self.assertEqual((result.committee, result.value, result.evaluated),
                         (ordered[6], score(i, ordered[6]), 7))

    def test_large_welfare_shortcut(self):
        i = Instance([(148, 149)] * 40000 + [(147, 149)] * 40000 + [(1,)] * 20000, 150, 75)
        result = best_committee(i, "sw", limit=1)
        self.assertEqual((result.committee, result.value), (tuple(range(72)) + (147, 148, 149), 180000))
        self.assertEqual(result.evaluated, math.comb(150, 75))

    def test_packed_words_and_exact_thiele_weights(self):
        i = Instance([(0, 64, 129)] * 3 + [(63, 64), (65, 127), (128,), ()], 130, 2)
        weights = (Fraction(1), Fraction(-3, 7))
        for obj, score in (("cov", _cov), (weights, _thiele(weights))):
            predicates = [lambda i, w: w[1] > 63 and w[0] != 64]
            result = best_committee(i, obj, predicates)
            self.assertEqual((result.committee, result.value), _optimum(i, score, predicates))
        i = Instance([range(260), range(70, 240)], 260, 260)
        result = best_committee(i, [1] * 260)
        self.assertEqual(result.value, Fraction(430))
        self.assertIsInstance(result.value, Fraction)

        i = Instance([(0, 1)] * 2 + [(2,)] * 2, 3, 2)
        weights = (1, 1 - Fraction(1, 10**35))
        result = best_committee(i, weights, (lambda i, w: True,))
        self.assertEqual((result.committee, result.value), ((0, 2), Fraction(4)))
        with self.assertRaises(ValueError):
            best_committee(i, (1,))

    def test_exact_and_sampled_feasibility(self):
        i = Instance([()], 7, 3)

        def predicate(i, w):
            return 0 in w and 5 not in w

        exact, prevalence = _shares(i, _committees(i), predicate)
        self.assertEqual(feasible_fraction(i, [predicate]), exact)
        self.assertEqual(candidate_prevalence(i, [predicate]), prevalence)
        options = dict(samples=12000, seed=272)
        rng = random.Random(options["seed"])
        draws = [tuple(sorted(rng.sample(range(i.m), i.k))) for _ in range(options["samples"])]
        sampled = _shares(i, draws, predicate)
        for _ in range(2):
            self.assertEqual(feasible_fraction(i, [predicate], **options), sampled[0])
            self.assertEqual(candidate_prevalence(i, [predicate], **options), sampled[1])
        self.assertAlmostEqual(sampled[0], exact, delta=0.02)
        for frequency, target in zip(sampled[1], prevalence):
            self.assertAlmostEqual(frequency, target, delta=0.03)
        for samples in (None, 0, 23):
            self.assertTrue(all(math.isnan(p) for p in candidate_prevalence(
                i, [lambda i, w: False], samples=samples)))
        self.assertTrue(math.isnan(feasible_fraction(i, (), samples=0)))

    def test_limits_and_invalid_methods(self):
        i = Instance([(0, 1)], 5, 2)
        self.assertEqual(committee_count(24, 12), 2704156)
        for fn in (feasible_fraction, candidate_prevalence, pareto_frontier):
            with self.assertRaises(TooLargeError):
                fn(i, (), limit=9)
        with self.assertRaises(TooLargeError):
            tradeoff_curve(i, alphas=[0], limit=9)
        for objective in ("sw", "cov"):
            with self.assertRaises(TooLargeError):
                best_committee(i, objective, method="enumeration", limit=9)
        with self.assertRaises(TooLargeError):
            best_committee(i, _sw, method="auto", limit=9)
        with patch("method.optimize.brute.import_module", side_effect=ImportError):
            with self.assertRaises(TooLargeError):
                best_committee(i, "cov", limit=9)
        with self.assertRaises(ValueError):
            best_committee(i, method="unknown")

    def test_prices_and_degenerate_optima(self):
        i = Instance([(0,), (0,), (1,)], 3, 1)

        def require(candidate):
            return [lambda i, w: candidate in w]

        self.assertEqual(price_exact(i, "sw", require(1)), Fraction(2))
        self.assertEqual(price(i, "sw", require(2)), math.inf)
        self.assertEqual(price(i, "cov", [lambda i, w: False]), math.inf)
        self.assertEqual(rule_ratio(i, (1,), "sw"), 2.0)
        self.assertEqual(rule_ratio(i, (), (Fraction(1),)), math.inf)
        empty = Instance([()], 4, 2)
        self.assertEqual(price(empty, "cov", require(2)), 1.0)
        self.assertEqual(price(empty, "cov", [lambda i, w: False]), math.inf)
        self.assertEqual(rule_ratio(empty, (), "cov"), 1.0)

    def test_closed_form_jr_price(self):
        for s in (2, 3):
            k = s * s
            i = Instance([range(k)] * s + [(c,) for c in range(k, 2 * k - s)], 2 * k - s, k)
            ratio = price_exact(i, "sw", [_jr])
            self.assertIsInstance(ratio, Fraction)
            self.assertEqual(ratio, Fraction(s * s, 2 * s - 1))

    def test_frontier_and_tradeoff_against_all_committees(self):
        rng = random.Random(22)
        alphas = [1, 0.1, Fraction(2, 3), Fraction(2, 3) + Fraction(1, 10**40), -1, 2]
        boundary = Instance([(0, 1), (0, 1), (2,), (3,)], 4, 2)
        for i in [boundary, Instance([()], 4, 2)] + [_random_instance(rng) for _ in range(18)]:
            for predicates in ((), (_jr,), (lambda i, w: w[0] == 1,)):
                self.assertEqual(pareto_frontier(i, predicates), _frontier(i, predicates))
                feasible = _committees(i, predicates)
                for goal, first, second in (("sw", _sw, _cov), ("cov", _cov, _sw)):
                    curve = tradeoff_curve(i, iter(predicates), alphas=iter(alphas), maximize=goal)
                    opt1, opt2 = _optimum(i, first)[1], _optimum(i, second)[1]
                    self.assertEqual([a for a, _ in curve], list(map(float, alphas)))
                    for alpha, (_, actual) in zip(alphas, curve):
                        floor = Fraction(str(alpha)) * opt2
                        values = [first(i, w) for w in feasible if second(i, w) >= floor]
                        if values:
                            self.assertEqual(actual, max(values) / opt1 if opt1 else 1.0)
                        else:
                            self.assertTrue(math.isnan(actual))

    def test_frontier_stops_checking_dominated_and_tied_pairs(self):
        i = Instance([(0, 1), (0, 1), (2,), (3,)], 5, 2)
        visits = []

        def predicate(i, w):
            visits.append(w)
            return w != (0, 2)

        self.assertEqual(pareto_frontier(i, [predicate]), [(4, 2, (0, 1)), (3, 3, (0, 3))])
        self.assertEqual(visits, [(0, 1), (0, 2), (0, 3)])

    def test_loss_explanation_and_closest_optimum(self):
        approvals = [5, 3, 3, 1, 1, 1]
        i = Instance([(c,) for c, votes in enumerate(approvals) for _ in range(votes)], 6, 3)
        allowed = {(0, 3, 4), (1, 2, 3), (1, 3, 4)}
        result = explain_loss(i, "sw", [lambda i, w: w in allowed])
        self.assertEqual(result["unconstrained"], {"committee": (0, 1, 2), "value": 11})
        self.assertEqual(result["constrained"], {"committee": (1, 2, 3), "value": 7})
        self.assertTrue(result["closest"] and result["feasible"])
        self.assertEqual(result["removed"], [{"candidate": 0, "approval_score": 5}])
        self.assertEqual(result["added"], [{"candidate": 3, "approval_score": 1}])
        self.assertEqual(result["loss"], sum(x["approval_score"] for x in result["removed"])
                         - sum(x["approval_score"] for x in result["added"]))
        self.assertEqual((result["seats_changed"], result["forced"], result["excluded"]), (1, [3], [5]))
        self.assertEqual(result["price"], 11 / 7)
        result = explain_loss(i, "sw", [lambda i, w: False])
        self.assertFalse(result["feasible"])
        self.assertEqual(result["constrained"], {"committee": None, "value": None})
        self.assertIsNone(result["loss"])
        self.assertEqual(result["price"], math.inf)
        self.assertEqual(result["forced"], list(range(i.m)))
        self.assertEqual(result["excluded"], list(range(i.m)))

    def test_large_enumeration_runtime_and_memory(self):
        invocation = "import json\nfrom tests.test_optimize import _benchmark\nprint(json.dumps(_benchmark()))"
        output = subprocess.check_output([sys.executable, "-c", invocation], text=True)
        results, seconds, peak_bytes = json.loads(output)
        self.assertEqual(results, [[list(range(12)), 825, 1], [[0, *range(12, 23)], 231, 1]])
        self.assertLess(seconds, 8)
        self.assertLess(peak_bytes, 192 * 1024**2)


class RegisteredOptimizationTests(unittest.TestCase):
    def test_exogenous_attribute_iterator_survives_repeated_checks(self):
        i = Instance([range(4)] * 4 + [(4,)] * 2, 5, 3,
                     voter_attributes={"district": ("a",) * 4 + ("b",) * 2})
        spec = constraint("exo", attributes=iter(["district"]))
        result = best_committee(i, "sw", [spec])
        self.assertEqual((result.committee, result.value, result.evaluated), ((0, 1, 4), 10, 5))

    def test_jr_by_name_and_diagnostics(self):
        rng = random.Random(83)
        for _ in range(16):
            i = _random_instance(rng)
            result = best_committee(i, "sw", ["JR"])
            self.assertEqual((result.committee, result.value), _optimum(i, _sw, [_jr]))
        i = Instance([range(4)] * 2 + [(4,), (5,)], 6, 4)
        report = explain_loss(i, "sw", ["jr", constraint("jr", strength=0)])
        diagnostic, relaxed = report["violations"].values()
        self.assertEqual(set(diagnostic), {"satisfied", "degree", "witness"})
        self.assertFalse(diagnostic["satisfied"])
        self.assertTrue(diagnostic["witness"])
        self.assertEqual(diagnostic["degree"], 1.0)
        self.assertTrue(relaxed["satisfied"])
        self.assertEqual(report["forced"], [4, 5])

    def test_registered_custom_objective(self):
        i = Instance([(0, 1), (3,), ()], 5, 2)
        with patch.dict(OBJECTIVES):
            register_objective("test_optimize_score", goal="baseline")(_sw)
            result = best_committee(i, "test_optimize_score", [_jr])
        self.assertEqual((result.committee, result.value), _optimum(i, _sw, [_jr]))

    def test_facade_endogenous_routing_and_verification(self):
        rng = random.Random(444)
        for _ in range(8):
            i = _random_instance(rng)
            for name, base in (("jr", "greedy_cc"), ("ejr+", "gjcr"), ("fpjr", "mes"), ("fjr", "gcr")):
                with patch("method.api.get_rule", wraps=get_rule) as lookup:
                    members = solve(i, satisfy=[name, "jr"])
                lookup.assert_called_once_with(base)
                self.assertEqual(len(members), i.k)
                self.assertTrue(_jr(i, members))
        i = Instance([range(4)] * 2 + [(4,), (5,)], 6, 4)
        relaxed = constraint("jr", strength=0)
        self.assertEqual(solve(i, satisfy=[relaxed]), (0, 1, 2, 3))
        draw = tuple(sorted(random.Random(7).sample(range(i.m), i.k)))
        self.assertEqual(solve(i, satisfy=[relaxed], completion="random", seed=7), draw)
        self.assertEqual(solve(i, maximize=[1] * i.k), (0, 1, 2, 3))
        self.assertEqual(solve(i, maximize="cov"), (0, 1, 4, 5))
        self.assertEqual(solve(i, satisfy=["jr"], mode="exact"), _optimum(i, _sw, [_jr])[0])
        with self.assertRaises(InfeasibleError):
            solve(i, satisfy=[lambda i, w: False], mode="exact")

    def test_facade_attributes_and_unsupported_combinations(self):
        i = Instance([(0, 1)] * 3 + [(2,)], 4, 2,
                     voter_attributes={"district": ("a", "a", "b", "b")},
                     candidate_attributes={"party": ("x", "x", "y", "y")})
        div = constraint("div", quotas={"party": {"y": (1, 1)}})
        exo = constraint("exo", attributes=("district",))
        for goal in ("sw", "cov"):
            self.assertEqual(solve(i, satisfy=[div], maximize=goal), (0, 2))
        self.assertEqual(solve(i, satisfy=["exo"]), (0, 1))
        self.assertEqual(solve(i, satisfy=[exo], maximize="cov"), (0, 2))
        self.assertEqual(solve(i, satisfy=[div, exo, "jr"], mode="exact"), (0, 2))
        another_bound = constraint("div", quotas={"party": {"x": (0, 1)}})
        self.assertEqual(solve(i, satisfy=[div, another_bound]), (0, 2))
        for specs in ((div, "jr"), (exo, div), ("fpjr", "fjr", "ejr+"),
                      ("jr", constraint("ejr", strength=0.5)), (constraint("fpjr", strength=0.5),),
                      (lambda i, w: True,)):
            with self.assertRaisesRegex(NotImplementedError, 'mode="exact"'):
                solve(i, satisfy=specs)

    def test_undecided_and_failed_verification(self):
        i = Instance([(0, 1), (2, 3)], 4, 2)
        undecided = CheckResult("jr", None, method="budget-exceeded")
        violated = CheckResult("jr", False, witness={"voters": [0]})
        for verdict in (undecided, violated):
            with patch.object(Constraint, "check", return_value=verdict):
                if verdict.satisfied is None:
                    with self.assertRaises(UndecidedError):
                        best_committee(i, "sw", ["jr"])
                    self.assertEqual(len(solve(i, satisfy=["jr"])), i.k)
                else:
                    with self.assertRaises(RuntimeError) as error:
                        solve(i, satisfy=["jr"])
                    self.assertIs(error.exception.args[0], violated)
                    self.assertEqual(len(solve(i, satisfy=["jr"], verify=False)), i.k)

    def test_ilp_dispatch_and_non_enumerated_explanation(self):
        i = Instance([range(4)] * 2 + [(4,), (5,)], 6, 4)
        expected = _optimum(i, _sw, [_jr])
        for method in ("auto", "ilp"):
            result = best_committee(i, "sw", ["jr"], method=method, limit=0)
            self.assertEqual((result.committee, result.value), expected)
            self.assertEqual(result.method, "ilp")
        report = explain_loss(i, "sw", ["jr"], method="ilp")
        self.assertFalse(report["closest"])
        self.assertIsNone(report["forced"])
        self.assertIsNone(report["excluded"])
        self.assertEqual(report["constrained"]["value"], expected[1])
        self.assertEqual(price_exact(i, "sw", ["jr"], method="ilp"), Fraction(4, 3))


if __name__ == "__main__":
    unittest.main()
