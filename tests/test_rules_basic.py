"""Independent, voter-level checks of the objective rules and committee completions."""

import sys
import unittest
from fractions import Fraction
from itertools import combinations
from math import comb
from random import Random
from time import perf_counter
from unittest.mock import patch

from method.core import Instance, TooLargeError, get_rule, max_justified_seats, rule_info
from method.rules.av import av
from method.rules.cc import cc, seq_cc
from method.rules.completion import complete, two_stage
from method.rules.random import random_committee
from method.rules.thiele import pav, seq_pav, seq_thiele, thiele


def _require_ilp():
    try:
        import method.optimize.ilp
    except ImportError as exc:
        raise unittest.SkipTest(f"Optional ILP backend unavailable ({exc})") from exc


def _profiles(seed, trials, max_voters=11):
    rng = Random(seed)
    for _ in range(trials):
        m = rng.randint(1, 7)
        k = rng.randint(1, m)
        ballots = []
        for _ in range(rng.randint(1, max_voters)):
            if ballots and rng.randrange(3) == 0:
                ballots.append(rng.choice(ballots))
            else:
                ballots.append(set(rng.sample(range(m), rng.randint(0, m))))
        yield Instance(ballots, m, k)


def _coverage(instance, committee):
    return sum(not ballot.isdisjoint(committee) for ballot in instance.approvals)


def _welfare(instance, committee):
    return sum(len(ballot.intersection(committee)) for ballot in instance.approvals)


def _thiele_score(instance, committee, weights):
    return sum(sum(weights[:len(ballot.intersection(committee))]) for ballot in instance.approvals)


def _best(instance, score, partial=()):
    required = set(partial)
    committees = (w for w in combinations(range(instance.m), instance.k) if required.issubset(w))
    return max(committees, key=score)


def _greedy(instance, score, partial=()):
    chosen = set(partial)
    while len(chosen) < instance.k:
        remaining = (c for c in range(instance.m) if c not in chosen)
        chosen.add(max(remaining, key=lambda c: score(chosen | {c})))
    return tuple(sorted(chosen))


def _violations(instance, committee, *, check_fpjr):
    """Inspect every voter coalition and, for FPJR, every entitled alternative slate."""
    chosen = set(committee)
    violations = set()
    for size in range(1, instance.n + 1):
        seats = max_justified_seats(size, instance.n, instance.k)
        if not seats:
            continue
        for group in combinations(instance.approvals, size):
            common = frozenset.intersection(*group)
            collective = len(chosen & frozenset.union(*group))
            best_utility = max(len(ballot & chosen) for ballot in group)
            cohesive = min(seats, len(common))
            if cohesive and not best_utility:
                violations.add("jr")
            if collective < cohesive:
                violations.add("pjr")
            if best_utility < cohesive:
                violations.add("ejr")
            if common - chosen:
                if collective < seats:
                    violations.add("pjr+")
                if best_utility < seats:
                    violations.add("ejr+")
            if check_fpjr and collective < seats:
                # Any smaller witness slate extends to this size while retaining every approval.
                for slate in combinations(range(instance.m), seats):
                    if all(len(ballot.intersection(slate)) > collective for ballot in group):
                        violations.add("fpjr")
                        break
    return violations


class ObjectiveRuleTests(unittest.TestCase):
    def test_exact_rules_against_enumeration(self):
        rng = Random(7)
        for instance in _profiles(13, 90):
            harmonic = [Fraction(1, j) for j in range(1, instance.k + 1)]
            weights = sorted((Fraction(rng.randint(-2, 5), rng.randint(1, 8))
                              for _ in range(instance.k)), reverse=True)
            with self.subTest(profile=instance.to_dict()):
                self.assertEqual(av(instance), _best(instance, lambda w: _welfare(instance, w)))
                self.assertEqual(cc(instance), _best(instance, lambda w: _coverage(instance, w)))
                for rule, values in ((pav, harmonic), (lambda i: thiele(i, weights=weights), weights)):
                    self.assertEqual(rule(instance), _best(instance, lambda w: _thiele_score(instance, w, values)))
                self.assertEqual(seq_thiele(instance, weights=weights),
                                 _greedy(instance, lambda w: _thiele_score(instance, w, weights)))
                self.assertEqual(seq_cc(instance), _greedy(instance, lambda w: _coverage(instance, w)))

    def test_hand_computed_marginal_gains(self):
        instance = Instance([{0, 1, 2}] * 5 + [{0, 1}] * 3 + [{2}] * 2 + [{3}] * 3, 4, 2)
        # After 0 wins, approval scores are 8, 7, 3 and uncovered counts are 0, 2, 3.
        # The corresponding PAV gains are 4, 9/2, 3.
        self.assertEqual(av(instance), (0, 1))
        self.assertEqual(seq_cc(instance), (0, 3))
        self.assertEqual(seq_pav(instance), (0, 2))
        self.assertEqual(seq_thiele(instance, weights=(1, 0.5)), (0, 2))

    def test_exact_optimum_can_exclude_the_first_greedy_winner(self):
        instance = Instance([{0, 1}] * 3 + [{0, 2}] * 3 + [{1}] * 2 + [{2}] * 2, 3, 2)
        self.assertEqual(seq_cc(instance), (0, 1))
        self.assertEqual(seq_pav(instance), (0, 1))
        self.assertEqual(cc(instance), (1, 2))
        self.assertEqual(pav(instance), (1, 2))

    def test_coverage_ties(self):
        instance = Instance([{0, 2}] * 3 + [{0}] * 2 + [{1}, {2}], 4, 2)
        self.assertEqual(cc(instance), (0, 1))
        self.assertEqual(seq_cc(instance), (0, 1))
        for method in ("cc", "seq_cc"):
            self.assertEqual(complete(instance, (), method=method), (0, 2))
            self.assertEqual(complete(instance, (0,), method=method), (0, 2))

    def test_zero_marginal_gains_fill_all_seats(self):
        for ballots, expected in (([set()], (0, 1, 2, 3)), ([{4}], (0, 1, 2, 4))):
            instance = Instance(ballots, 6, 4)
            for rule in (av, cc, seq_cc, pav, seq_pav):
                self.assertEqual(rule(instance), expected, rule.__name__)
            self.assertEqual(thiele(instance, weights=[0] * 4), (0, 1, 2, 3))
            self.assertEqual(seq_thiele(instance, weights=[0] * 4), (0, 1, 2, 3))

    def test_weights_and_exact_fraction_comparisons(self):
        instance = Instance([{0, 2}] * 2 + [{0}, {1}], 3, 2)
        for rule in (thiele, seq_thiele):
            self.assertEqual(rule(instance, weights=(1, 0.5)), (0, 1))
            epsilon = Fraction(1, 10**50)
            self.assertEqual(rule(instance, weights=(1, Fraction(1, 2) + epsilon)), (0, 2))
            decimal_tie = Instance([{0, 2}] * 3 + [{0}, {1}], 3, 2)
            self.assertEqual(rule(decimal_tie, weights=(0.3, 0.1)), (0, 1))
            for invalid in ((), (1,), (1, 0, 0), (0, 1)):
                with self.assertRaises(ValueError):
                    rule(instance, weights=invalid)

    def test_fixed_width_numeric_weights(self):
        from numpy import float32, int64

        large = Instance([{1}, {1}, {0}], 2, 1)
        decimal_tie = Instance([{0, 2}] * 3 + [{0}, {1}], 3, 2)
        for rule in (thiele, seq_thiele):
            self.assertEqual(rule(large, weights=(int64(2**62),)), (1,))
            self.assertEqual(rule(large, weights=(Fraction(int64(2**62), 5),)), (1,))
            self.assertEqual(rule(decimal_tie, weights=(float32(0.3), float32(0.1))), (0, 1))

    def test_exact_size_limit_without_backend(self):
        instance = Instance([{0, 2}, {0, 3}, {1}, {2}], 4, 2)
        count = comb(instance.m, instance.k)
        harmonic = (Fraction(1), Fraction(1, 2))
        with patch.dict(sys.modules, {"method.optimize.ilp": None}):
            self.assertEqual(cc(instance, limit=count), _best(instance, lambda w: _coverage(instance, w)))
            self.assertEqual(pav(instance, limit=count),
                             _best(instance, lambda w: _thiele_score(instance, w, harmonic)))
            for rule in (cc, pav):
                with self.assertRaises(TooLargeError):
                    rule(instance, limit=count - 1)

    def test_ilp_fallback_against_enumeration(self):
        _require_ilp()
        for instance in _profiles(62, 12):
            self.assertEqual(cc(instance, limit=0), _best(instance, lambda w: _coverage(instance, w)))
            harmonic = [Fraction(1, j) for j in range(1, instance.k + 1)]
            for weights in ([3] * instance.k, [2] + [0] * (instance.k - 1), harmonic,
                            [1 - j for j in range(instance.k)]):
                self.assertEqual(thiele(instance, weights=weights, limit=0),
                                 _best(instance, lambda w: _thiele_score(instance, w, weights)))

    def test_seeded_uniform_sample(self):
        instance = Instance([set()], 8, 4)
        for seed in range(20):
            expected = tuple(sorted(Random(seed).sample(range(8), 4)))
            self.assertEqual(random_committee(instance, seed=seed), expected)
            draw = Random(seed).sample([0, 2, 3, 4, 6, 7], 2)
            self.assertEqual(complete(instance, (5, 1), method="random", seed=seed),
                             tuple(sorted([1, 5, *draw])))

    def test_large_electorate_timing(self):
        rng = Random(29)
        instance = Instance((rng.sample(range(100), 10) for _ in range(50_000)), 100, 20)
        for rule in (av, seq_cc, seq_pav):
            with self.subTest(rule=rule.__name__):
                start = perf_counter()
                committee = rule(instance)
                elapsed = perf_counter() - start
                self.assertEqual(instance.committee(committee, size=20), committee)
                self.assertLess(elapsed, 15, f"{rule.__name__} took {elapsed:.2f} seconds")


class CompletionTests(unittest.TestCase):
    def test_completion_members_and_determinism(self):
        rng = Random(10)
        for instance in _profiles(21, 35):
            partial = rng.sample(range(instance.m), rng.randint(0, instance.k))
            for method in ("av", "cc", "seq_cc", "seq_pav", "seq_phragmen", "random"):
                with self.subTest(profile=instance.to_dict(), partial=partial, method=method):
                    committee = complete(instance, iter(partial), method=method, seed=47)
                    self.assertEqual(instance.committee(committee, size=instance.k), committee)
                    self.assertTrue(set(partial).issubset(committee))
                    self.assertEqual(committee, complete(instance, reversed(partial), method=method, seed=47))

    def test_completion_objectives(self):
        rng = Random(12)
        for instance in _profiles(48, 75):
            partial = rng.sample(range(instance.m), rng.randint(0, instance.k))
            harmonic = [Fraction(1, j) for j in range(1, instance.k + 1)]

            def coverage_then_welfare(w):
                return _coverage(instance, w), _welfare(instance, w)

            with self.subTest(profile=instance.to_dict(), partial=partial):
                self.assertEqual(complete(instance, partial),
                                 _best(instance, lambda w: _welfare(instance, w), partial))
                self.assertEqual(complete(instance, partial, method="cc"),
                                 _best(instance, coverage_then_welfare, partial))
                self.assertEqual(complete(instance, partial, method="seq_cc"),
                                 _greedy(instance, coverage_then_welfare, partial))
                self.assertEqual(complete(instance, partial, method="seq_pav"),
                                 _greedy(instance, lambda w: _thiele_score(instance, w, harmonic), partial))

    def test_completion_limits_and_validation(self):
        instance = Instance([{0, 2}, {0, 4}, {3}, {5, 6}], 7, 4)
        partial = (4, 6)
        with patch.dict(sys.modules, {"method.optimize.ilp": None}):
            self.assertEqual(complete(instance, partial, method="cc", limit=10), (0, 3, 4, 6))
            with self.assertRaises(TooLargeError):
                complete(instance, partial, method="cc", limit=9)
        for invalid in ((2, 2), (-1,), (7,), tuple(range(5))):
            with self.assertRaises(ValueError):
                complete(instance, invalid)
        with self.assertRaises(ValueError):
            complete(instance, range(4), method="unknown")

    def test_cc_completion_ilp_matches_enumeration(self):
        _require_ilp()
        rng = Random(89)
        for instance in _profiles(64, 35):
            sizes = [0, instance.k]
            if instance.k > 1:
                sizes.append(rng.randint(1, instance.k - 1))
            for size in sizes:
                partial = rng.sample(range(instance.m), size)
                with self.subTest(profile=instance.to_dict(), partial=partial):
                    count = comb(instance.m - size, instance.k - size)
                    enumerated = complete(instance, partial, method="cc", limit=count)
                    expected = _best(instance, lambda w: (_coverage(instance, w), _welfare(instance, w)), partial)
                    self.assertEqual(enumerated, expected)
                    self.assertEqual(complete(instance, partial, method="cc", limit=0), enumerated)

    def test_cc_completion_ilp_ties_and_attribute_collision(self):
        _require_ilp()
        from method.optimize.brute import best_committee

        attributes = {"_cc_partial": ("old",) * 5, "_cc_partial_": tuple(range(5))}
        ballots = [{0, 1}] * 9 + [{0, 3, 4}] * 2 + [{2, 3, 4}]
        instance = Instance(ballots, 5, 2, candidate_attributes=attributes)
        # Adding 1 loses coverage, 2 loses welfare, and 4 loses the index tie to 3.
        with patch("method.optimize.brute.best_committee", wraps=best_committee) as solve:
            self.assertEqual(complete(instance, (0,), method="cc", limit=0), (0, 3))
        solve.assert_called_once()
        marked = solve.call_args.args[0].candidate_attributes
        self.assertEqual(instance.candidate_attributes, attributes)
        for name, values in attributes.items():
            self.assertEqual(marked[name], values)
        new_names = marked.keys() - attributes.keys()
        self.assertEqual(len(new_names), 1)
        self.assertEqual(marked[new_names.pop()], (True, False, False, False, False))
        for rule in ("greedy_cc+cc", "gjcr+cc", "mes+cc"):
            self.assertEqual(get_rule(rule)(instance, limit=0), (0, 3), rule)

    def test_large_cc_completion_ilp(self):
        _require_ilp()
        rng = Random(37)
        candidates = range(40)
        partial = rng.sample(candidates, 8)
        instance = Instance((rng.sample(candidates, 6) for _ in range(300)), 40, 20)
        # The welfare-maximizing filling covers everyone here, certifying both objectives.
        remaining = (c for c in candidates if c not in partial)
        ranked = sorted(remaining, key=lambda c: -_welfare(instance, (c,)))
        expected = tuple(sorted(partial + ranked[:instance.k - len(partial)]))
        self.assertEqual(_coverage(instance, expected), instance.n)
        start = perf_counter()
        self.assertEqual(complete(instance, partial, method="cc"), expected)
        self.assertLess(perf_counter() - start, 5.0)

    def test_two_stage_callable_and_bound_parameters(self):
        instance = Instance([{0, 2}, {0}, {1}], 4, 2)

        def base(election, *, candidate):
            self.assertIs(election, instance)
            return (candidate,)

        self.assertEqual(two_stage(base, candidate=3)(instance), (0, 3))
        self.assertEqual(two_stage(base, "cc", candidate=2)(instance), (0, 2))

    def test_registered_combinations_resolve_at_call_time(self):
        instance = Instance([{0, 1}] * 4 + [{2}], 4, 2)
        with patch("method.rules.completion.get_rule", return_value=lambda i: (0,)) as resolve:
            deferred = two_stage("later", "cc")
            resolve.assert_not_called()
            self.assertEqual(deferred(instance), (0, 2))
            resolve.assert_called_once_with("later")
            for base in ("greedy_cc", "gjcr", "mes"):
                for method, expected in (("av", (0, 1)), ("cc", (0, 2))):
                    resolve.reset_mock()
                    self.assertEqual(get_rule(f"{base}+{method}")(instance), expected)
                    resolve.assert_called_once_with(base)

    def test_registry_metadata_and_representation_guarantees(self):
        pav_axioms = ("ejr+", "ejr", "pjr+", "pjr", "jr")
        expected = {"cc": ("jr",), "seq_cc": ("jr",), "pav": pav_axioms}
        for base, guarantees in (("greedy_cc", ("jr",)), ("gjcr", pav_axioms),
                                 ("mes", ("ejr+", "ejr", "fpjr", "pjr+", "pjr", "jr"))):
            for completion in ("av", "cc"):
                expected[f"{base}+{completion}"] = guarantees
        for name in (*expected, "av", "thiele", "seq_thiele", "seq_pav", "random"):
            info = rule_info(name)
            self.assertFalse(info.partial)
            self.assertTrue(info.complexity and info.reference)
            self.assertEqual(info.guarantees, expected.get(name, ()))

        for instance in _profiles(31, 30, max_voters=7):
            for name, guarantees in expected.items():
                with self.subTest(rule=name, profile=instance.to_dict()):
                    committee = get_rule(name)(instance)
                    violations = _violations(instance, committee, check_fpjr="fpjr" in guarantees)
                    self.assertTrue(violations.isdisjoint(guarantees), (committee, violations))


if __name__ == "__main__":
    unittest.main()
