"""Registry and axiom acceptance tests against explicit voter coalitions."""

import random
import unittest
from fractions import Fraction
from itertools import combinations

from method.core import (
    AXIOMS, OBJECTIVES, RULES, CheckResult, Constraint, Instance, UndecidedError,
    constraint, get_axiom, get_objective, get_rule, load_all, rule_info, rule_table,
)
from method.core.thresholds import max_justified_seats, proportional_seats


FAMILY = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")
STRENGTHS = (Fraction(1), Fraction(1, 2))
IMPLICATIONS = (
    ("ejr+", "ejr"), ("ejr", "pjr"), ("pjr", "jr"), ("ejr+", "pjr+"),
    ("pjr+", "pjr"), ("fjr", "ejr"), ("fjr", "fpjr"), ("fpjr", "pjr"),
)
PARTIAL = {"greedy_cc", "gjcr", "mes", "gcr", "exo_first_stage"}
FULL = {
    "av", "cc", "seq_cc", "thiele", "seq_thiele", "pav", "seq_pav", "random",
    "greedy_cc+av", "greedy_cc+cc", "gjcr+av", "gjcr+cc", "mes+av", "mes+cc",
    "seq_phragmen", "mes+phragmen", "exo_greedy", "div_av", "div_seq_cc",
}


def _coalitions(instance, strength):
    """Enumerate S and its largest weak cohesion level over every eligible T."""
    slates = [frozenset(t) for size in range(1, instance.k + 1)
              for t in combinations(range(instance.m), size)]
    for size in range(1, instance.n + 1):
        seats = max_justified_seats(size, instance.n, instance.k, strength)
        if seats == 0:
            continue
        for voters in combinations(range(instance.n), size):
            ballots = [instance.approvals[i] for i in voters]
            weak = max(min(len(ballot & t) for ballot in ballots)
                       for t in slates if len(t) <= seats)
            yield (ballots, frozenset.intersection(*ballots),
                   frozenset.union(*ballots), seats, weak)


def _coalition_verdicts(coalitions, committee):
    winners = frozenset(committee)
    holds = dict.fromkeys(FAMILY, True)
    for ballots, common, union, seats, weak in coalitions:
        best_voter = max(len(ballot & winners) for ballot in ballots)
        represented = len(union & winners)
        cohesive = min(seats, len(common))
        holds["jr"] &= not common or best_voter >= 1
        holds["pjr"] &= represented >= cohesive
        holds["ejr"] &= best_voter >= cohesive
        if common - winners:
            holds["pjr+"] &= represented >= seats
            holds["ejr+"] &= best_voter >= seats
        holds["fpjr"] &= represented >= weak
        holds["fjr"] &= best_voter >= weak
    return holds


def _degrees(instance, committee):
    winners = frozenset(committee)
    approvals = instance.approvals
    jr = max(sum(c in a and a.isdisjoint(winners) for a in approvals) for c in range(instance.m))
    plus = max((Fraction(sum(c in a and len(a & winners) < ell for a in approvals), ell)
                for c in range(instance.m) if c not in winners
                for ell in range(1, instance.k + 1)), default=Fraction(0))
    return {"jr": Fraction(jr * instance.k, instance.n), "ejr+": plus * instance.k / instance.n}


def _exo_oracle(instance, committee, attributes):
    """Adding candidates cannot lower utility, so size-q slates suffice."""
    ratios = []
    for attribute in attributes:
        values = instance.voter_attributes[attribute]
        for value in set(values) - {None}:
            ballots = [a for a, d in zip(instance.approvals, values) if d == value]
            seats = proportional_seats(len(ballots), instance.n, instance.k)
            threshold = max(sum(len(a.intersection(t)) for a in ballots)
                            for t in combinations(range(instance.m), seats))
            utility = sum(len(a.intersection(committee)) for a in ballots)
            ratios.append(Fraction(utility, threshold) if threshold else Fraction(1))
    return min(ratios)


def _div_oracle(instance, committee, quotas):
    missed = 0
    for name, bounds in quotas.items():
        classes = instance.candidate_attributes[name]
        for value, (lower, upper) in bounds.items():
            seats = sum(classes[c] == value for c in committee)
            missed += max(0, lower - seats, seats - upper)
    return missed


def _tiny_profiles():
    rng = random.Random(91001)
    for _ in range(200):
        n, m = rng.randint(1, 6), rng.randint(1, 5)
        k = rng.randint(1, min(m, 3))
        p = rng.choice((0.2, 0.5, 0.8))
        ballots = []
        for _ in range(n):
            if ballots and rng.randrange(4) == 0:
                ballots.append(rng.choice(ballots))
            else:
                ballots.append(tuple(c for c in range(m) if rng.random() < p))
        voter = {a: [0] + [rng.choice((0, 1, None)) for _ in range(n - 1)]
                 for a in ("group", "district")}
        candidate = {a: [rng.randrange(2) for _ in range(m)] for a in ("class", "region")}
        quotas = {a: {d: tuple(sorted((rng.randint(0, k), rng.randint(0, k))))
                      for d in set(values)} for a, values in candidate.items()}
        yield Instance(ballots, m, k, voter, candidate), quotas


class RegistryIntegrationTests(unittest.TestCase):
    def test_registered_objectives_match_voter_utilities(self):
        sw, cov = get_objective("sw"), get_objective("cov")
        for instance, _ in _tiny_profiles():
            for committee in combinations(range(instance.m), instance.k):
                utilities = [len(ballot.intersection(committee)) for ballot in instance.approvals]
                expected = sum(utilities), sum(u > 0 for u in utilities)
                self.assertEqual((sw(instance, committee), cov(instance, committee)), expected,
                                 (instance.to_dict(), committee))

    def test_registration_and_rule_table(self):
        load_all()
        self.assertTrue({"sw", "cov"} <= OBJECTIVES.keys(), set(OBJECTIVES))
        self.assertTrue(set(FAMILY) | {"exo", "div"} <= AXIOMS.keys(), set(AXIOMS))
        self.assertTrue(FULL | PARTIAL <= RULES.keys(), (FULL | PARTIAL) - RULES.keys())
        for name in ("sw", "cov"):
            self.assertIs(get_objective(name), OBJECTIVES[name].fn)
        for name in (*FAMILY, "exo", "div"):
            self.assertIs(get_axiom(name), AXIOMS[name].fn)
        table = rule_table()
        self.assertCountEqual([row["rule"] for row in table], RULES)
        for row in table:
            name = row["rule"]
            with self.subTest(rule=name):
                info = rule_info(name)
                self.assertEqual(info.name, name)
                self.assertIs(info.fn, get_rule(name))
                self.assertEqual(row["guarantees"], list(info.guarantees))
                for field in ("goal", "complexity", "partial", "reference", "description"):
                    self.assertEqual(row[field], getattr(info, field))
                if name in FULL | PARTIAL:
                    self.assertEqual(info.partial, name in PARTIAL)
                self.assertTrue(set(info.guarantees) <= AXIOMS.keys(), info.guarantees)


class AxiomIntegrationTests(unittest.TestCase):
    def _check_endogenous(self, instance, committees):
        from method.axioms.endogenous import check_all

        checkers = {name: get_axiom(name) for name in FAMILY}
        for strength in STRENGTHS:
            groups = list(_coalitions(instance, strength))
            for committee in committees:
                expected = _coalition_verdicts(groups, committee)
                degrees = _degrees(instance, committee)
                batch = check_all(instance, committee, strength=strength)
                self.assertEqual(set(batch), set(FAMILY))
                for name, checker in checkers.items():
                    result = checker(instance, committee, strength=strength)
                    context = (name, instance.to_dict(), committee, strength)
                    self.assertEqual((result.axiom, batch[name].axiom), (name, name), context)
                    self.assertIs(result.satisfied, expected[name], context)
                    self.assertIs(batch[name].satisfied, result.satisfied, context)
                    self.assertEqual(batch[name].degree, result.degree, context)
                    if name in degrees:
                        self.assertAlmostEqual(result.degree, float(degrees[name]), msg=context)
                    else:
                        self.assertIsNone(result.degree, context)

    def test_endogenous_against_all_tiny_coalitions(self):
        for instance, _ in _tiny_profiles():
            self._check_endogenous(instance, list(combinations(range(instance.m), instance.k)))

    def test_partial_committees_use_the_instance_seat_count(self):
        instance = Instance(((0, 1), (0, 1), (2,), (2,), (3,), ()), 4, 3)
        committees = [w for size in range(instance.k) for w in combinations(range(instance.m), size)]
        self._check_endogenous(instance, committees)

    def test_profiles_separating_the_cohesion_definitions(self):
        # In the last two profiles every voter approves two members of T = {3, 4, 5}.
        examples = (
            (Instance([(0, 2), (0, 2), (2,)], 3, 2), (0, 1), {"pjr+", "ejr+"}),
            (Instance([(0, 2, 3), (1, 2, 3)], 4, 2), (0, 1), {"ejr", "ejr+", "fjr"}),
            (Instance([(0, 3, 4), (0, 3, 5), (0, 4, 5), (3, 4)], 6, 3),
             (0, 1, 2), {"pjr+", "ejr+", "fpjr", "fjr"}),
            (Instance([(0, 3, 4), (1, 3, 5), (2, 4, 5)], 6, 3),
             (0, 1, 2), {"ejr+", "fjr"}),
        )
        for instance, committee, violated in examples:
            verdicts = _coalition_verdicts(_coalitions(instance, 1), committee)
            self.assertEqual({name for name in FAMILY if not verdicts[name]}, violated)
            self._check_endogenous(instance, [committee])

    def test_exo_and_div_against_group_definitions(self):
        exo, div = get_axiom("exo"), get_axiom("div")
        for instance, quotas in _tiny_profiles():
            for committee in combinations(range(instance.m), instance.k):
                for attributes in (("group",), ("district",), None):
                    expected = _exo_oracle(instance, committee, attributes or instance.voter_attributes)
                    for strength in STRENGTHS:
                        result = exo(instance, committee, attributes=attributes, strength=strength)
                        context = (instance.to_dict(), committee, attributes, strength)
                        self.assertIs(result.satisfied, expected >= strength, context)
                        self.assertAlmostEqual(result.degree, float(expected), msg=context)
                for bounds in ({"class": quotas["class"]}, quotas):
                    missed = _div_oracle(instance, committee, bounds)
                    result = div(instance, committee, quotas=bounds)
                    context = (instance.to_dict(), committee, bounds)
                    self.assertIs(result.satisfied, missed == 0, context)
                    self.assertEqual(result.degree, missed, context)

    def test_implications_on_100_medium_profiles(self):
        rng = random.Random(91002)
        checkers = {name: get_axiom(name) for name in FAMILY}
        for _ in range(100):
            types = [tuple(c for c in range(8) if rng.randrange(2)) for _ in range(8)]
            instance = Instance([rng.choice(types) for _ in range(30)], 8, 4)
            committee = tuple(sorted(rng.sample(range(8), 4)))
            verdicts = {name: fn(instance, committee).satisfied for name, fn in checkers.items()}
            context = (instance.to_dict(), committee, verdicts)
            self.assertNotIn(None, verdicts.values(), context)
            for stronger, weaker in IMPLICATIONS:
                self.assertFalse(verdicts[stronger] and not verdicts[weaker], (stronger, weaker, context))

    def test_constraint_round_trip(self):
        instance = Instance(((0,), (0,), (1,), (1,)), 3, 2)
        for strength, committee, expected in (
                (1, (0, 2), False), (1, (0, 1), True), (Fraction(1, 2), (0, 2), True)):
            spec = constraint(" EJR_PLUS ", strength=strength)
            self.assertEqual(spec, Constraint("ejr+", {"strength": strength}))
            result = spec.check(instance, committee)
            self.assertIsInstance(result, CheckResult)
            self.assertEqual(result, get_axiom("ejr+")(instance, committee, strength=strength))
            self.assertIs(result.satisfied, expected)
            self.assertIs(spec.holds(instance, committee), expected)

    def test_holds_raises_on_budget_exhaustion(self):
        rng = random.Random(91003)
        for _ in range(12):
            ballots = [tuple(c for c in range(8) if rng.randrange(2)) for _ in range(10)]
            instance = Instance(ballots, 8, 4)
            committee = tuple(sorted(rng.sample(range(8), 4)))
            for name in ("fjr", "fpjr", "pjr", "ejr", "pjr+"):
                spec = constraint(name, budget=1)
                if spec.check(instance, committee).satisfied is None:
                    with self.assertRaises(UndecidedError):
                        spec.holds(instance, committee)
                    self.assertIsNotNone(constraint(name).check(instance, committee).satisfied)
                    return
        self.fail("The hard-axiom fixtures never exercised the undecided verdict at budget 1.")
