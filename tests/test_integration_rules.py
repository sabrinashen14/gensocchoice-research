"""End-to-end checks of rule guarantees, completions, and constrained solving."""

import random
import unittest
from fractions import Fraction
from itertools import combinations
from numbers import Integral

from method.core import (
    RULES, InfeasibleError, Instance, constraint, get_axiom, get_rule, load_all, rule_info,
)


COMPLETIONS = ("av", "seq_cc", "cc", "seq_pav", "seq_phragmen", "random")


def _profiles():
    rng = random.Random(92001)
    for trial in range(150):
        n, m = rng.randint(2, 12), rng.randint(2, 7)
        k = rng.randint(1, min(m, 4))
        if trial % 2 == 0:
            p = rng.choice((0.2, 0.5, 0.8))
            ballots = [tuple(c for c in range(m) if rng.random() < p) for _ in range(n - 1)]
            ballots.append(rng.choice(ballots))
            rng.shuffle(ballots)
        else:
            candidates = list(range(m))
            rng.shuffle(candidates)
            count = rng.randint(2, min(4, m))
            parties = [tuple(candidates[i::count]) for i in range(count)]
            ballots = [rng.choice(parties) for _ in range(n)]
        voters = {"group": [rng.randrange(3) for _ in range(n)]}
        classes = {"class": [rng.randrange(2) for _ in range(m)]}
        if trial % 3 == 0:
            classes["region"] = [rng.randrange(2) for _ in range(m)]
        anchor = rng.sample(range(m), k)
        quotas = {}
        for name, values in classes.items():
            quotas[name] = {}
            for value in set(values):
                seats = sum(values[c] == value for c in anchor)
                quotas[name][value] = (max(0, seats - rng.randrange(2)),
                                       min(k, seats + rng.randrange(2)))
        yield Instance(ballots, m, k, voters, classes), quotas


def _rule_params(name, instance, quotas):
    if name in ("exo_first_stage", "exo_greedy"):
        return {"attribute": "group"}
    if name in ("div_av", "div_seq_cc"):
        return {"quotas": quotas}
    if name in ("thiele", "seq_thiele"):
        return {"weights": tuple(Fraction(1, j) for j in range(1, instance.k + 1))}
    if name == "random":
        return {"seed": 92002}
    return {}


def _axiom_params(axiom, quotas):
    if axiom == "exo":
        return {"attributes": ("group",)}
    if axiom == "div":
        return {"quotas": quotas}
    return {}


def _scores(instance, committee):
    utilities = [len(a.intersection(committee)) for a in instance.approvals]
    return sum(utilities), sum(u > 0 for u in utilities)


def _within_quotas(instance, committee, quotas):
    for attribute, bounds in quotas.items():
        values = instance.candidate_attributes[attribute]
        for value, (lower, upper) in bounds.items():
            if not lower <= sum(values[c] == value for c in committee) <= upper:
                return False
    return True


class RuleIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_all()
        cls.profiles = list(_profiles())

    def _rule_profiles(self, name):
        if name not in ("div_av", "div_seq_cc"):
            yield from self.profiles
            return
        for instance, quotas in self.profiles:
            yield instance, {"class": quotas["class"]}
        # Candidate 0 is the only possible winner and meets both quotas.
        only = Instance([(0,)], 1, 1, candidate_attributes={"t": (1,), "u": (1,)})
        yield only, {"t": {1: (1, 1)}, "u": {1: (1, 1)}}
        yield from ((i, q) for i, q in self.profiles if len(q) > 1)

    def assert_committee(self, instance, committee, *, partial, context):
        self.assertIsInstance(committee, tuple, context)
        self.assertEqual(committee, tuple(sorted(set(committee))), context)
        self.assertTrue(all(isinstance(c, Integral) and 0 <= c < instance.m for c in committee), context)
        if partial:
            self.assertLessEqual(len(committee), instance.k, context)
        else:
            self.assertEqual(len(committee), instance.k, context)

    def test_all_registered_rules_are_deterministic_and_respect_size(self):
        self.assertTrue(RULES)
        for name in sorted(RULES):
            with self.subTest(rule=name):
                rule = get_rule(name)
                for instance, quotas in self._rule_profiles(name):
                    params = _rule_params(name, instance, quotas)
                    context = (name, instance.to_dict(), params)
                    committee = rule(instance, **params)
                    self.assert_committee(instance, committee, partial=rule_info(name).partial, context=context)
                    self.assertEqual(rule(instance, **params), committee, context)

    def test_every_registered_guarantee(self):
        self.assertTrue(RULES)
        for name in sorted(RULES):
            for axiom in rule_info(name).guarantees:
                with self.subTest(rule=name, guarantee=axiom):
                    checker = get_axiom(axiom)
                    for instance, quotas in self._rule_profiles(name):
                        committee = get_rule(name)(instance, **_rule_params(name, instance, quotas))
                        result = checker(instance, committee, **_axiom_params(axiom, quotas))
                        self.assertIs(result.satisfied, True,
                                      (name, axiom, instance.to_dict(), quotas, committee, result))

    def test_every_two_stage_combination_extends_its_base(self):
        from method.rules.completion import two_stage

        for base in sorted(name for name in RULES if rule_info(name).partial):
            for completion in COMPLETIONS:
                with self.subTest(base=base, completion=completion):
                    for instance, quotas in self.profiles:
                        params = _rule_params(base, instance, quotas)
                        first = get_rule(base)(instance, **params)
                        rule = two_stage(base, completion, **params)
                        committee = rule(instance)
                        context = (base, completion, instance.to_dict(), first, committee)
                        self.assert_committee(instance, committee, partial=False, context=context)
                        self.assertTrue(set(first).issubset(committee), context)
                        self.assertEqual(rule(instance), committee, context)
                        registered = f"{base}+{completion}"
                        if registered in RULES:
                            self.assertEqual(get_rule(registered)(instance, **params), committee, context)
        for instance, _ in self.profiles:
            first = get_rule("mes")(instance)
            committee = get_rule("mes+phragmen")(instance)
            self.assertTrue(set(first).issubset(committee), (instance.to_dict(), first, committee))

    def test_brill_peters_completion_bounds(self):
        from method.optimize.brute import best_committee

        for instance, _ in self.profiles:
            scores = [_scores(instance, w) for w in combinations(range(instance.m), instance.k)]
            sw = best_committee(instance, "sw").value
            cov = best_committee(instance, "cov").value
            self.assertEqual(sw, max(s for s, _ in scores), instance.to_dict())
            self.assertEqual(cov, max(c for _, c in scores), instance.to_dict())
            k = instance.k
            for name, offset in (("gjcr+av", 1), ("mes+av", 2)):
                winners = get_rule(name)(instance)
                achieved = _scores(instance, winners)[0]
                # k * achieved + offset * sw >= 2 * sqrt(k) * sw. Both sides are nonnegative.
                self.assertGreaterEqual((k * achieved + offset * sw) ** 2, 4 * k * sw ** 2,
                                        (name, instance.to_dict(), winners, achieved, sw))
            for name in ("gjcr+cc", "mes+cc"):
                winners = get_rule(name)(instance)
                achieved = _scores(instance, winners)[1]
                self.assertGreaterEqual(4 * achieved, 3 * cov,
                                        (name, instance.to_dict(), winners, achieved, cov))

    def test_exo_greedy_represents_its_attribute_and_matches_top_score(self):
        for instance, _ in self.profiles:
            winners = get_rule("exo_greedy")(instance, attribute="group")
            result = get_axiom("exo")(instance, winners, attributes=("group",))
            top = max(sum(c in a for a in instance.approvals) for c in range(instance.m))
            achieved = _scores(instance, winners)[0]
            self.assertIs(result.satisfied, True, (instance.to_dict(), winners, result))
            self.assertGreaterEqual(achieved, top, (instance.to_dict(), winners, achieved, top))

    def test_div_av_matches_exact_constrained_welfare(self):
        from method.optimize.brute import best_committee

        for instance, quotas in self.profiles:
            expected = max(_scores(instance, w)[0] for w in combinations(range(instance.m), instance.k)
                           if _within_quotas(instance, w, quotas))
            optimum = best_committee(instance, "sw", [constraint("div", quotas=quotas)])
            winners = get_rule("div_av")(instance, quotas=quotas)
            context = (instance.to_dict(), quotas, winners, optimum)
            self.assertIs(optimum.feasible, True, context)
            self.assertEqual(optimum.value, expected, context)
            self.assertTrue(_within_quotas(instance, winners, quotas), context)
            self.assertEqual(_scores(instance, winners)[0], optimum.value, context)

    def test_solve_rule_and_exact_modes(self):
        from method.api import solve

        instance = Instance([(0, 1, 2)] * 6 + [(3,)] * 3, 4, 3,
                            {"group": (0,) * 6 + (1,) * 3}, {"class": (0, 0, 0, 1)})
        quotas = {"class": {0: (2, 2), 1: (1, 1)}}
        requests = (
            [constraint("jr")], [constraint("ejr+")], [constraint("jr"), constraint("ejr")],
            [constraint("exo", attributes=("group",))], [constraint("div", quotas=quotas)],
        )
        # Each request requires candidate 3 here. Any two of 0, 1, 2 fill the other seats.
        for specs in requests:
            for objective, index, expected in (("sw", 0, 15), ("cov", 1, 9)):
                with self.subTest(specs=specs, objective=objective):
                    by_rule = solve(instance, satisfy=specs, maximize=objective, mode="rule")
                    exact = solve(instance, satisfy=specs, maximize=objective, mode="exact")
                    for committee in (by_rule, exact):
                        self.assert_committee(instance, committee, partial=False, context=specs)
                        self.assertIn(3, committee)
                        for spec in specs:
                            self.assertIs(spec.holds(instance, committee), True, (spec, committee))
                    self.assertEqual(_scores(instance, exact)[index], expected)
                    self.assertGreaterEqual(_scores(instance, exact)[index], _scores(instance, by_rule)[index])

    def test_solve_exact_raises_for_infeasible_request(self):
        from method.api import solve

        instance = Instance([(0,), (1,), (2,)], 3, 2,
                            candidate_attributes={"t": (1, 1, 2), "t2": (1, 1, 2)})
        quotas = {"t": {1: (1, 1), 2: (1, 1)}, "t2": {1: (2, 2), 2: (0, 0)}}
        with self.assertRaises(InfeasibleError):
            solve(instance, satisfy=[constraint("div", quotas=quotas)], maximize="sw", mode="exact")
