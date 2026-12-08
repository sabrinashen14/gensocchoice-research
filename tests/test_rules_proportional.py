"""Independent coalition, payment and load checks for the proportional rules."""

import random
import unittest
from fractions import Fraction
from itertools import combinations
from time import perf_counter

from method.core import Instance, TooLargeError, get_rule, meets_quota, rule_info
from method.rules.gcr import gcr
from method.rules.gjcr import gjcr
from method.rules.greedy_cc import greedy_cc
from method.rules.mes import _purchases, mes
from method.rules.phragmen import mes_phragmen, seq_phragmen


MES_CLAIMS = ("ejr+", "ejr", "fpjr", "pjr+", "pjr", "jr")
RULES = {
    "greedy_cc": (greedy_cc, True, ("jr",)),
    "gjcr": (gjcr, True, ("ejr+", "ejr", "pjr+", "pjr", "jr")),
    "mes": (mes, True, MES_CLAIMS),
    "seq_phragmen": (seq_phragmen, False, ("pjr", "jr")),
    "mes+phragmen": (mes_phragmen, False, MES_CLAIMS),
    "gcr": (gcr, True, ("fjr", "ejr", "fpjr", "pjr", "jr")),
}
TRIALS = 400


def _instances():
    rng = random.Random(82173)
    for _ in range(TRIALS):
        n, m = rng.randint(1, 7), rng.randint(1, 6)
        k = rng.randint(1, min(m, 4))
        p = rng.choice((0.15, 0.4, 0.65, 0.85))
        ballots = []
        for _ in range(n):
            if ballots and rng.randrange(4) == 0:
                ballots.append(rng.choice(ballots))
            else:
                ballots.append(frozenset(c for c in range(m) if rng.random() < p))
        yield Instance(tuple(ballots), m, k)


def _coalition_verdicts(instance, committee):
    """Enumerate coalitions of voters and all candidate sets they can afford."""
    winners = frozenset(committee)
    holds = dict.fromkeys(("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr"), True)
    for size in range(1, instance.n + 1):
        levels = [ell for ell in range(1, instance.k + 1)
                  if meets_quota(size, ell, instance.n, instance.k)]
        if not levels:
            continue
        affordable = [frozenset(t) for seats in levels
                      for t in combinations(range(instance.m), seats)]
        for ballots in combinations(instance.approvals, size):
            common = frozenset.intersection(*ballots)
            represented = len(winners & frozenset.union(*ballots))
            best_utility = max(len(winners & ballot) for ballot in ballots)
            for ell in levels:
                if len(common) >= ell:
                    if ell == 1 and best_utility == 0:
                        holds["jr"] = False
                    if represented < ell:
                        holds["pjr"] = False
                    if best_utility < ell:
                        holds["ejr"] = False
                if common - winners:
                    if represented < ell:
                        holds["pjr+"] = False
                    if best_utility < ell:
                        holds["ejr+"] = False
            for t in affordable:
                weak_level = min(len(ballot & t) for ballot in ballots)
                if represented < weak_level:
                    holds["fpjr"] = False
                if best_utility < weak_level:
                    holds["fjr"] = False
    return holds


def _reference_greedy(instance, levels, strength=1):
    winners = set()
    for ell in levels:
        while len(winners) < instance.k:
            scores = {c: sum(c in ballot and len(winners & ballot) < ell for ballot in instance.approvals)
                      for c in range(instance.m) if c not in winners}
            c = max(scores, key=scores.get)
            if not meets_quota(scores[c], ell, instance.n, instance.k, strength):
                break
            winners.add(c)
    return tuple(sorted(winners))


def _reference_gcr(instance):
    active = list(range(instance.n))
    winners = set()
    while active:
        feasible = []
        for ell in range(instance.k, 0, -1):
            for size in range(ell, instance.k + 1):
                for t in combinations(range(instance.m), size):
                    group = [i for i in active if len(instance.approvals[i].intersection(t)) >= ell]
                    if meets_quota(len(group), size, instance.n, instance.k):
                        feasible.append((size, -len(group), t, group))
            if feasible:
                break
        if not feasible:
            break
        _, _, t, group = min(feasible)
        winners.update(t)
        active = [i for i in active if i not in group]
    return tuple(sorted(winners))


def _reference_mes(instance):
    """Price each candidate separately by exhausting the poorest supporters first."""
    budgets = [Fraction(instance.k, instance.n)] * instance.n
    purchases = []
    remaining = set(range(instance.m))
    while len(purchases) < instance.k:
        offers = []
        for c in remaining:
            money = sorted(budgets[i] for i, ballot in enumerate(instance.approvals) if c in ballot)
            if sum(money) < 1:
                continue
            cost = Fraction(1)
            for j, balance in enumerate(money):
                price = cost / (len(money) - j)
                if price <= balance:
                    offers.append((price, c))
                    break
                cost -= balance
        if not offers:
            break
        price, winner = min(offers)
        remaining.remove(winner)
        purchases.append((winner, price))
        for i, ballot in enumerate(instance.approvals):
            if winner in ballot:
                budgets[i] -= min(budgets[i], price)
    return purchases, tuple(budgets)


def _reference_loads(instance):
    """Sequential Phragmén in the load formulation, one load per voter."""
    loads = [Fraction(0)] * instance.n
    winners = set()
    while len(winners) < instance.k:
        scores = []
        for c in range(instance.m):
            if c not in winners:
                group = [i for i, ballot in enumerate(instance.approvals) if c in ballot]
                if group:
                    scores.append(((1 + sum(loads[i] for i in group)) / len(group), c, group))
        if not scores:
            winners.add(min(set(range(instance.m)) - winners))
            continue
        new_load, c, group = min(scores)
        winners.add(c)
        for voter in group:
            loads[voter] = new_load
    return tuple(sorted(winners))


def _reference_money(instance, start, budgets):
    """Directly advance every voter's clock, including voters with initial credit."""
    winners = set(start)
    money = list(budgets)
    while len(winners) < instance.k:
        waits = []
        for c in range(instance.m):
            if c not in winners:
                group = [i for i, ballot in enumerate(instance.approvals) if c in ballot]
                if group:
                    wait = (1 - sum(money[i] for i in group)) / len(group)
                    waits.append((max(Fraction(0), wait), c, group))
        if not waits:
            winners.add(min(set(range(instance.m)) - winners))
            continue
        wait, c, group = min(waits)
        winners.add(c)
        money = [balance + wait for balance in money]
        for i in group:
            money[i] = Fraction(0)
    return tuple(sorted(winners))


class ProportionalRuleTests(unittest.TestCase):
    def test_registry(self):
        for name, (rule, partial, claims) in RULES.items():
            with self.subTest(rule=name):
                info = rule_info(name)
                self.assertIs(get_rule(name), rule)
                self.assertEqual(info.goal, "proportionality-endogenous")
                self.assertEqual(info.partial, partial)
                self.assertEqual(info.guarantees, claims)
                self.assertEqual(info.complexity, "exponential" if rule is gcr else "polynomial")
                self.assertTrue(info.reference)

    def test_claims_on_voter_coalitions(self):
        phragmen_pjr_plus = greedy_pjr = 0
        for instance in _instances():
            checked = {}
            for name, (rule, partial, claims) in RULES.items():
                with self.subTest(rule=name, election=instance.to_dict()):
                    committee = rule(instance)
                    self.assertEqual(committee, tuple(sorted(set(committee))))
                    self.assertTrue(all(0 <= c < instance.m for c in committee))
                    self.assertLessEqual(len(committee), instance.k)
                    if not partial:
                        self.assertEqual(len(committee), instance.k)
                    if committee not in checked:
                        checked[committee] = _coalition_verdicts(instance, committee)
                    holds = checked[committee]
                    self.assertEqual([axiom for axiom in claims if not holds[axiom]], [], msg=committee)
                    if rule is seq_phragmen:
                        phragmen_pjr_plus += holds["pjr+"]
                    if rule is greedy_cc:
                        greedy_pjr += holds["pjr"]
        print(f"Observed over {TRIALS} elections: seq_phragmen satisfied PJR+ in {phragmen_pjr_plus}, "
              f"greedy_cc satisfied PJR in {greedy_pjr}.")

    def test_coalition_witnesses(self):
        # Candidate 0 has three supporters, but the whole group shares only one candidate.
        instance = Instance(({0, 1}, {0, 1}, {0}), 2, 2)
        holds = _coalition_verdicts(instance, (1,))
        self.assertEqual({a for a in holds if not holds[a]}, {"pjr+", "ejr+"})
        # Everyone approves two members of {0, 1, 2} and one distinct winner.
        instance = Instance(({0, 1, 3}, {0, 2, 4}, {1, 2, 5}), 6, 3)
        holds = _coalition_verdicts(instance, (3, 4, 5))
        self.assertEqual({a for a in holds if not holds[a]}, {"fjr", "ejr+"})

    def test_greedy_and_cohesive_choices(self):
        for instance in _instances():
            with self.subTest(election=instance.to_dict()):
                for strength in (1, Fraction(2, 3)):
                    self.assertEqual(greedy_cc(instance, strength=strength),
                                     _reference_greedy(instance, (1,), strength))
                    self.assertEqual(gjcr(instance, strength=strength),
                                     _reference_greedy(instance, range(instance.k, 0, -1), strength))
                self.assertEqual(gcr(instance), _reference_gcr(instance))

    def test_mes_payments_and_balances(self):
        for instance in _instances():
            with self.subTest(election=instance.to_dict()):
                expected_purchases, expected_budgets = _reference_mes(instance)
                committee, budgets = mes(instance, return_budgets=True)
                self.assertEqual(committee, tuple(sorted(c for c, _ in expected_purchases)))
                self.assertEqual(budgets, expected_budgets)
                self.assertTrue(all(isinstance(b, Fraction) and b >= 0 for b in budgets))
                self.assertEqual(sum(budgets), instance.k - len(committee))

                types = instance.ballot_types
                balances = [Fraction(instance.k, instance.n)] * len(types)
                before = balances.copy()
                purchases = []
                for winner, price in _purchases(instance, types, balances):
                    payments = [a - b for a, b in zip(before, balances)]
                    self.assertEqual(payments, [min(b, price) if winner in ballot else 0
                                                for b, (ballot, _) in zip(before, types)])
                    self.assertEqual(sum(p * count for p, (_, count) in zip(payments, types)), 1)
                    purchases.append((winner, price))
                    before = balances.copy()
                self.assertEqual(purchases, expected_purchases)

    def test_mes_split_payment_and_completion(self):
        # Voter 0 spends 1/3 on candidate 0 and the remaining 5/12 on candidate 1.
        instance = Instance(({0, 1}, {0}, {1}, {0}), 3, 3)
        self.assertEqual(mes(instance, return_budgets=True),
                         ((0, 1), (0, Fraction(5, 12), Fraction(1, 6), Fraction(5, 12))))
        instance = Instance(({0, 1}, {0}, {2}), 3, 2)
        self.assertEqual(mes(instance), (0,))
        self.assertEqual(seq_phragmen(instance, start=(0,)), (0, 1))
        self.assertEqual(mes_phragmen(instance), (0, 2))

    def test_phragmen_loads_and_completion(self):
        rng = random.Random(1846)
        for instance in _instances():
            with self.subTest(election=instance.to_dict()):
                self.assertEqual(seq_phragmen(instance), _reference_loads(instance))
                winners, budgets = mes(instance, return_budgets=True)
                completion = mes_phragmen(instance)
                self.assertTrue(set(winners).issubset(completion))
                self.assertEqual(completion, _reference_money(instance, winners, budgets))

                start = rng.sample(range(instance.m), rng.randrange(instance.k))
                credit = [Fraction(rng.randrange(7), rng.randint(1, 13)) for _ in range(instance.n)]
                self.assertEqual(seq_phragmen(instance, start=start, initial_budgets=credit),
                                 _reference_money(instance, start, credit))

    def test_exact_thresholds_and_overflow(self):
        instance = Instance(({0}, {1}, {1}, set()), 2, 2)
        for rule in (greedy_cc, gjcr):
            with self.subTest(rule=rule.__name__):
                self.assertEqual(rule(instance), (1,))
                self.assertEqual(rule(instance, strength=Fraction(10**30 - 1, 10**30)), ())
                self.assertEqual(rule(instance, strength=0), ())
        strong = Instance(({0}, {1}), 2, 1)
        with self.assertRaisesRegex(RuntimeError, "approvals"):
            gjcr(strong, strength=2)

    def test_gcr_budget(self):
        # Three sets in the first round. The remaining type requires one more set.
        instance = Instance(({0}, {1}), 2, 2)
        self.assertEqual(gcr(instance, budget=4), (0, 1))
        with self.assertRaises(TooLargeError):
            gcr(instance, budget=3)
        with self.assertRaises(TooLargeError):
            gcr(Instance((range(100),), 100, 20))

    def test_gcr_group_priorities(self):
        # At level two, {0, 1} wins on size over {0, 1, 2}. The next group buys 0 again.
        instance = Instance(({0, 1},) * 4 + ({0, 2},) * 2, 3, 3)
        self.assertEqual(gcr(instance), (0, 1))
        # At level one, both singletons qualify and 1 has more supporters.
        self.assertEqual(gcr(Instance(({0, 1}, {0, 1}, {1}), 2, 2)), (1,))

    def test_phragmen_cash_ties_and_empty_ballots(self):
        instance = Instance(({0}, {1}), 2, 1)
        self.assertEqual(seq_phragmen(instance, initial_budgets=[1, 3]), (0,))
        credit = Fraction(1, 3)
        balances = [credit, credit + Fraction(1, 10**40)]
        self.assertEqual(seq_phragmen(instance, initial_budgets=balances), (1,))
        with self.assertRaises(ValueError):
            seq_phragmen(instance, initial_budgets=[0])
        with self.assertRaises(ValueError):
            seq_phragmen(instance, start=(2,))
        empty = Instance((set(), set()), 5, 3)
        self.assertEqual(seq_phragmen(empty, start=(4,)), (0, 1, 4))
        self.assertEqual(mes_phragmen(empty), (0, 1, 2))
        for rule in (greedy_cc, gjcr, mes, gcr):
            self.assertEqual(rule(empty), ())

    def test_party_list(self):
        parties = [frozenset(range(start, start + 12)) for start in (0, 12, 24)]
        instance = Instance((parties[0],) * 6 + (parties[1],) * 3 + (parties[2],), 36, 10)
        for rule in (mes_phragmen, seq_phragmen):
            with self.subTest(rule=rule.__name__):
                winners = set(rule(instance))
                self.assertEqual([len(winners & party) for party in parties], [6, 3, 1])

    def test_large_random_profile(self):
        rng = random.Random(476851)
        instance = Instance(tuple(frozenset(c for c in range(100) if rng.random() < 0.5)
                                  for _ in range(50_000)), 100, 20)
        timings = []
        for rule in (greedy_cc, gjcr, mes, seq_phragmen):
            with self.subTest(rule=rule.__name__):
                began = perf_counter()
                committee = rule(instance)
                elapsed = perf_counter() - began
                self.assertLess(elapsed, 5.0)
                self.assertEqual(committee, instance.committee(committee))
                timings.append(f"{rule.__name__} {elapsed:.3f}s")
        print("50,000-voter timings: " + ", ".join(timings))


if __name__ == "__main__":
    unittest.main()
