"""Independent voter-coalition oracle, certificates and scaling checks."""
import math
import random
import unittest
from fractions import Fraction
from itertools import combinations
from time import perf_counter

from method.axioms.endogenous import (
    ALL_AXIOMS, IMPLICATIONS, check_all, check_ejr, check_ejr_plus, check_fjr,
    check_fpjr, check_jr, check_pjr, check_pjr_plus,
)
from method.core import AXIOMS, Instance, get_axiom


CHECKERS = {
    "jr": check_jr, "pjr": check_pjr, "ejr": check_ejr, "pjr+": check_pjr_plus,
    "ejr+": check_ejr_plus, "fpjr": check_fpjr, "fjr": check_fjr,
}
EDGES = (("ejr+", "ejr"), ("ejr", "pjr"), ("pjr", "jr"), ("ejr+", "pjr+"),
         ("pjr+", "pjr"), ("fjr", "ejr"), ("fjr", "fpjr"), ("fpjr", "pjr"))


def coalitions(instance):
    """Precompute common approvals and weak cohesion directly for every voter subset."""
    candidate_sets = [tuple(map(frozenset, combinations(range(instance.m), t)))
                      for t in range(1, instance.k + 1)]
    groups = []
    for size in range(1, instance.n + 1):
        for voters in combinations(range(instance.n), size):
            ballots = [instance.approvals[i] for i in voters]
            # For each size t, maximize the minimum approval of a t-set by a member.
            weak = [max(min(len(ballot & chosen) for ballot in ballots) for chosen in sets)
                    for sets in candidate_sets]
            groups.append((voters, frozenset.intersection(*ballots), frozenset.union(*ballots), weak))
    return groups


def reference(instance, committee, strength, groups):
    winners = frozenset(committee)
    utilities = [len(ballot & winners) for ballot in instance.approvals]
    verdict = dict.fromkeys(CHECKERS, True)
    for voters, common, union, weak in groups:
        individual = max(utilities[i] for i in voters)
        collective = len(union & winners)
        for seats in range(1, instance.k + 1):
            if len(voters) * instance.k * strength.numerator < seats * instance.n * strength.denominator:
                continue
            if len(common) >= seats:
                if individual < seats:
                    verdict["ejr"] = False
                    if seats == 1:
                        verdict["jr"] = False
                if collective < seats:
                    verdict["pjr"] = False
            if common - winners:
                if individual < seats:
                    verdict["ejr+"] = False
                if collective < seats:
                    verdict["pjr+"] = False
            if individual < weak[seats - 1]:
                verdict["fjr"] = False
            if collective < weak[seats - 1]:
                verdict["fpjr"] = False
    return verdict


def degrees(instance, committee):
    winners = frozenset(committee)
    utilities = [len(ballot & winners) for ballot in instance.approvals]

    def ratio(c, ell):
        size = sum(c in ballot and u < ell for ballot, u in zip(instance.approvals, utilities))
        return Fraction(size * instance.k, ell * instance.n)

    jr = max(ratio(c, 1) for c in range(instance.m))
    plus = max((ratio(c, ell) for c in range(instance.m) if c not in winners
                for ell in range(1, instance.k + 1)), default=0)
    return {"jr": float(jr), "ejr+": float(plus)}


class EndogenousTests(unittest.TestCase):
    def audit(self, result, instance, committee, strength):
        if result.satisfied is not False:
            self.assertIsNone(result.witness)
            return
        x = result.witness
        self.assertEqual(set(x), {"ell", "voters", "size", "required_size", "candidates",
                                  "approved_winners", "max_utility"})
        voters, ell, chosen = x["voters"], x["ell"], frozenset(x["candidates"])
        self.assertTrue(voters)
        self.assertTrue(1 <= ell <= instance.k)
        self.assertEqual(voters, sorted(set(voters)))
        self.assertTrue(all(0 <= i < instance.n for i in voters))
        self.assertEqual(x["candidates"], sorted(chosen))
        self.assertTrue(all(0 <= c < instance.m for c in chosen))
        ballots = [instance.approvals[i] for i in voters]
        used_types = set(ballots)
        self.assertEqual(voters, [i for i, ballot in enumerate(instance.approvals) if ballot in used_types])
        winners = frozenset(committee)
        approved = frozenset.union(*ballots) & winners
        maximum = max(len(ballot & winners) for ballot in ballots)
        self.assertEqual(x["approved_winners"], sorted(approved))
        self.assertEqual(x["max_utility"], maximum)
        self.assertEqual(x["size"], len(voters))

        name = result.axiom
        seats = ell
        if name in ("fjr", "fpjr"):
            seats = len(chosen)
            self.assertTrue(ell <= seats <= instance.k)
            self.assertTrue(all(len(ballot & chosen) >= ell for ballot in ballots))
        elif name in ("ejr+", "pjr+"):
            self.assertEqual(len(chosen), 1)
            self.assertFalse(chosen & winners)
            self.assertTrue(all(chosen <= ballot for ballot in ballots))
        else:
            self.assertEqual(len(chosen), ell)
            self.assertTrue(all(chosen <= ballot for ballot in ballots))
        self.assertEqual(x["required_size"], math.ceil(Fraction(seats * instance.n, instance.k) / strength))
        self.assertGreaterEqual(len(voters), x["required_size"])
        if name in ("pjr", "pjr+", "fpjr"):
            self.assertLess(len(approved), ell)
        else:
            self.assertLess(maximum, ell)
        if name == "jr":
            self.assertEqual(ell, 1)

    def test_random_coalition_oracle_witnesses_and_duplication(self):
        rng = random.Random(271828)
        seen = set()
        while len(seen) < 300:
            n, m = rng.randint(1, 6), rng.choice((1, 2, 3, 4, 5, 5))
            k = rng.randint(1, min(m, 3))
            density = rng.choice((0.2, 0.4, 0.5, 0.7, 0.9))
            ballots = tuple(frozenset(c for c in range(m) if rng.random() < density) for _ in range(n))
            if (ballots, m, k) in seen:
                continue
            seen.add((ballots, m, k))
            instance = Instance(ballots, m, k)
            twice = Instance(ballots * 2, m, k)
            groups = coalitions(instance)
            committees = [*combinations(range(m), k), ()]
            if k > 1:
                committees.append(tuple(sorted(rng.sample(range(m), rng.randint(1, k - 1)))))
            for committee in committees:
                measure = degrees(instance, committee)
                for strength in (1, Fraction(2, 3), Fraction(1, 2)):
                    with self.subTest(trial=len(seen), committee=committee, strength=strength):
                        expected = reference(instance, committee, strength, groups)
                        bundled = check_all(instance, committee, strength=strength)
                        for name, checker in CHECKERS.items():
                            direct = checker(instance, committee, strength=strength)
                            doubled = checker(twice, committee, strength=strength)
                            for result, election in ((direct, instance), (bundled[name], instance), (doubled, twice)):
                                self.assertEqual(result.axiom, name)
                                self.assertIs(result.satisfied, expected[name])
                                self.assertEqual(result.degree, measure.get(name))
                                self.audit(result, election, committee, strength)
                        for stronger, weaker in EDGES:
                            self.assertFalse(bundled[stronger].satisfied and not bundled[weaker].satisfied)

    def test_literature_separations(self):
        instance = Instance(({0, 1, 2, 3}, {0, 1, 2, 4}, {0, 1, 2, 5},
                             {6, 7, 8}, {9, 10, 11}, {12, 13, 14}), 15, 12)
        committee = (0, 1, 2, *range(6, 15))
        results = check_all(instance, committee)
        self.assertTrue(results["ejr+"].satisfied)
        for name in ("fpjr", "fjr"):
            self.assertIs(results[name].satisfied, False)
            self.audit(results[name], instance, committee, 1)
            self.assertEqual(results[name].witness["candidates"], list(range(6)))
            self.assertEqual(results[name].witness["ell"], 4)
            self.assertEqual(results[name].witness["required_size"], 3)

        instance = Instance(({0, 1}, {0, 2}), 3, 2)
        results = check_all(instance, (1, 2))
        self.assertTrue(results["fjr"].satisfied)
        self.assertFalse(results["ejr+"].satisfied)
        self.audit(results["ejr+"], instance, (1, 2), 1)
        self.assertEqual(results["fpjr"].method, "implied-by:fjr")

    def test_collective_witness_excludes_some_supporters(self):
        first, second = {0, 1, 2}, {0, 1, 3}
        instance = Instance((first, second, first, second, first, first), 5, 3)
        for checker in (check_pjr, check_pjr_plus, check_fpjr):
            result = checker(instance, (2, 3, 4))
            self.assertIs(result.satisfied, False)
            self.audit(result, instance, (2, 3, 4), 1)
            self.assertEqual(result.witness["voters"], [0, 2, 4, 5])
        results = check_all(instance, (2, 3, 4))
        for weaker, stronger in (("ejr", "fjr"), ("pjr", "fpjr")):
            self.assertEqual(results[stronger].method, f"implied-by-violation:{weaker}")
            self.assertIs(results[weaker].witness, results[stronger].witness)
            self.audit(results[stronger], instance, (2, 3, 4), 1)

    def test_partial_committee_and_exact_strength_boundary(self):
        instance = Instance(({0, 1},) * 3, 3, 3)
        for name in ("pjr", "ejr", "pjr+", "ejr+", "fjr", "fpjr"):
            result = CHECKERS[name](instance, (0,))
            self.assertIs(result.satisfied, False)
            self.assertEqual(result.witness["ell"], 2)
            self.assertEqual(result.witness["required_size"], 2)
            self.audit(result, instance, (0,), 1)
        for checker in CHECKERS.values():
            below = Fraction(10**40 - 1, 3 * 10**40)
            self.assertTrue(checker(instance, (), strength=below).satisfied)
            at = checker(instance, (), strength=Fraction(1, 3))
            self.assertIs(at.satisfied, False)
            self.audit(at, instance, (), Fraction(1, 3))
            self.assertTrue(checker(instance, (), strength=0).satisfied)
            with self.assertRaises(ValueError):
                checker(instance, (), strength=-1)

    def test_budget_and_implications(self):
        instance = Instance(({0, 1, 2}, {0, 1, 3}, {0, 2}, {0, 4}, {1, 3}, {1, 4}), 5, 3)
        committee = (2, 3, 4)
        for name in ("pjr", "ejr", "pjr+", "fjr", "fpjr"):
            result = CHECKERS[name](instance, committee, budget=0)
            self.assertIsNone(result.satisfied)
            self.assertIsNone(result.witness)
            self.assertEqual(result.method, "budget-exceeded")
        self.assertIsNone(check_fjr(instance, committee, budget=1).satisfied)
        budget = max(next(b for b in range(1, 50) if checker(instance, committee, budget=b).satisfied)
                     for checker in (check_pjr_plus, check_ejr))
        bundled = check_all(instance, committee, axioms=("pjr+", "ejr"), budget=budget)
        self.assertTrue(bundled["pjr+"].satisfied)
        self.assertIsNone(bundled["ejr"].satisfied)

        instance = Instance(({0, 1}, {0, 2}), 3, 2)
        results = check_all(instance, (0, 1), budget=0)
        for name in ("pjr", "ejr", "pjr+"):
            self.assertTrue(results[name].satisfied)
            self.assertEqual(results[name].method, "implied-by:ejr+")
        results = check_all(instance, (), budget=0)
        for name in CHECKERS.keys() - {"jr"}:
            self.assertIs(results[name].satisfied, False)
            self.assertEqual(results[name].method, "implied-by-violation:jr")
            self.assertIs(results[name].witness, results["jr"].witness)
            self.audit(results[name], instance, (), 1)

    def test_large_cohesive_witness(self):
        k = 1200
        instance = Instance((range(k + 1),), k + 1, k)
        committee = tuple(range(k - 1))
        result = check_ejr(instance, committee)
        self.assertIs(result.satisfied, False)
        self.assertEqual(result.witness["ell"], k)
        self.audit(result, instance, committee, 1)

    def test_small_budgets_only_return_proved_verdicts(self):
        rng = random.Random(57721)
        outcomes = set()
        for _ in range(40):
            instance = Instance(tuple({c for c in range(6) if rng.randrange(2)} for _ in range(6)), 6, 4)
            committee = tuple(rng.sample(range(6), rng.randint(1, 4)))
            strength, budget = rng.choice((1, Fraction(2, 3))), rng.randint(1, 8)
            expected = reference(instance, committee, strength, coalitions(instance))
            results = list(check_all(instance, committee, strength=strength, budget=budget).values())
            results.extend(checker(instance, committee, strength=strength, budget=budget)
                           for checker in CHECKERS.values())
            for result in results:
                outcomes.add(result.satisfied)
                if result.satisfied is None:
                    self.assertEqual(result.method, "budget-exceeded")
                else:
                    self.assertIs(result.satisfied, expected[result.axiom])
                self.audit(result, instance, committee, strength)
        self.assertEqual(outcomes, {True, False, None})

    def test_registry_subsets_and_validation(self):
        self.assertEqual(set(ALL_AXIOMS), set(CHECKERS))
        for name, checker in CHECKERS.items():
            self.assertIs(get_axiom(name), checker)
            self.assertEqual(AXIOMS[name].goal, "proportionality-endogenous")
            self.assertTrue(AXIOMS[name].verification)
            self.assertTrue(AXIOMS[name].reference)
        for strong, weak in EDGES:
            self.assertIn(weak, IMPLICATIONS[strong])
        instance = Instance(({0, 1}, {1}), 3, 2)
        subset = check_all(instance, iter((0, 1)), axioms=("EJR_plus", "FJR", "ejr+"))
        self.assertEqual(list(subset), ["ejr+", "fjr"])
        self.assertEqual(subset["ejr+"], check_ejr_plus(instance, (0, 1)))
        self.assertEqual(check_all(instance, (), axioms=()), {})
        self.assertEqual(list(check_all(instance, (), axioms="JR")), ["jr"])
        with self.assertRaises(KeyError):
            check_all(instance, (), axioms=("exo",))
        for checker in CHECKERS.values():
            with self.assertRaises(ValueError):
                checker(instance, (0, 0))

    def test_polynomial_timing(self):
        rng = random.Random(314159)
        m, k = 60, 10
        ballots = tuple(rng.sample(range(m), 8) for _ in range(50_000))
        instance = Instance(ballots, m, k)
        for checker in (check_jr, check_ejr_plus):
            start = perf_counter()
            result = checker(instance, range(k))
            elapsed = perf_counter() - start
            self.assertIsNotNone(result.satisfied)
            self.assertLess(elapsed, 1.0, f"{checker.__name__} took {elapsed:.3f} seconds")


if __name__ == "__main__":
    unittest.main()
