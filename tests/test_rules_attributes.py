"""Independent checks for exogenous proportionality and candidate quota rules."""
import random
import unittest
from itertools import combinations

from method.core import InfeasibleError, Instance, TooLargeError, proportional_seats, rule_info
from method.rules.div import _div_seq_cc_order, div_av, div_seq_cc
from method.rules.exo import exo_first_stage, exo_greedy


def _ballots(rng, n, m):
    return tuple({c for c in range(m) if rng.randrange(3) == 0} for _ in range(n))


def _welfare(ballots, committee):
    return sum(len(ballot.intersection(committee)) for ballot in ballots)


def _exo_reference(instance):
    values = instance.voter_attributes["district"]
    targets = []
    chosen = set()
    for value in set(values) - {None}:
        ballots = [b for b, label in zip(instance.approvals, values) if label == value]
        seats = proportional_seats(len(ballots), instance.n, instance.k)
        # Nonnegative approvals make a best set of exactly this size sufficient.
        best = max(combinations(range(instance.m), seats), key=lambda w: _welfare(ballots, w))
        targets.append((ballots, _welfare(ballots, best)))
        chosen.update(best)
    return tuple(sorted(chosen)), targets


def _feasible_committees(instance, quotas):
    def satisfies(committee):
        for attribute, bounds in quotas.items():
            labels = instance.candidate_attributes[attribute]
            for value, (lower, upper) in bounds.items():
                count = sum(labels[c] is not None and labels[c] == value for c in committee)
                if not lower <= count <= upper:
                    return False
        return True

    return [w for w in combinations(range(instance.m), instance.k) if satisfies(w)]


def _sequential_reference_order(instance, feasible):
    """Use all feasible extensions and recount voter coverage for every choice."""
    chosen = set()
    order = []
    for _ in range(instance.k):
        candidates = set().union(*feasible) - chosen

        def rank(candidate):
            committee = chosen | {candidate}
            return (sum(bool(b & committee) for b in instance.approvals),
                    sum(candidate in b for b in instance.approvals), -candidate)

        winner = max(candidates, key=rank)
        chosen.add(winner)
        order.append(winner)
        feasible = [w for w in feasible if winner in w]
    return tuple(order)


class ExogenousRuleTests(unittest.TestCase):
    def test_random_groups_and_supersets(self):
        rng = random.Random(817)
        for trial in range(200):
            n, m = rng.randint(1, 12), rng.randint(1, 8)
            values = tuple(rng.choice((None, "a", "b", "c")) for _ in range(n))
            inst = Instance(_ballots(rng, n, m), m, rng.randint(1, m),
                            voter_attributes={"district": values})
            with self.subTest(trial=trial):
                expected, targets = _exo_reference(inst)
                partial = exo_first_stage(inst, attribute="district")
                self.assertEqual(partial, expected)
                self.assertLessEqual(len(partial), inst.k)
                remaining = sorted(set(range(m)) - set(partial))
                extra = rng.sample(remaining, rng.randint(0, inst.k - len(partial)))
                for committee in (partial, partial + tuple(extra)):
                    for ballots, threshold in targets:
                        self.assertGreaterEqual(_welfare(ballots, committee), threshold)

    def test_av_completion_exo_and_welfare_bound(self):
        rng = random.Random(7919)
        for trial in range(600):
            m = rng.randint(2, 8)
            k = rng.randint(1, m)
            if trial % 2:
                # Each group has exactly one seat, so the first stage can fill the committee.
                size = rng.randint(1, 5)
                values = tuple(group for group in range(k) for _ in range(size))
            else:
                values = tuple(rng.choice((None, 0, 1, 2)) for _ in range(rng.randint(1, 15)))
            inst = Instance(_ballots(rng, len(values), m), m, k, voter_attributes={"district": values})
            with self.subTest(trial=trial):
                committee = exo_greedy(inst, attribute="district")
                self.assertEqual(committee, inst.committee(committee, size=k))
                expected, targets = _exo_reference(inst)
                self.assertTrue(set(expected).issubset(committee))
                for ballots, threshold in targets:
                    self.assertGreaterEqual(_welfare(ballots, committee), threshold)
                best_single = max(sum(c in b for b in inst.approvals) for c in range(m))
                self.assertGreaterEqual(_welfare(inst.approvals, committee), best_single)

    def test_welfare_bound_with_no_spare_seat(self):
        inst = Instance(({0, 2}, set(), {1, 2}, set()), 3, 2,
                        voter_attributes={"district": ("a", "a", "b", "b")})
        # Both groups break a tie against the unique most popular candidate.
        committee = exo_greedy(inst, attribute="district")
        self.assertEqual(committee, (0, 1))
        self.assertEqual(_welfare(inst.approvals, committee), _welfare(inst.approvals, (2,)))

    def test_completion_method_and_missing_values(self):
        inst = Instance(({0, 1}, {0, 1}, {0, 1}, {0}, {2}), 3, 2,
                        voter_attributes={"district": ("a", "a", "a", "b", None)})
        self.assertEqual(exo_first_stage(inst, attribute="district"), (0,))
        self.assertEqual(exo_greedy(inst, attribute="district"), (0, 1))
        self.assertEqual(exo_greedy(inst, attribute="district", completion="seq_cc"), (0, 2))
        missing = inst.with_attributes(voter={"district": (None,) * inst.n})
        self.assertEqual(exo_first_stage(missing, attribute="district"), ())

    def test_zero_approval_ties(self):
        inst = Instance((set(), set()), 4, 3, voter_attributes={"district": ("a", "a")})
        self.assertEqual(exo_first_stage(inst, attribute="district"), (0, 1, 2))


class DiversityRuleTests(unittest.TestCase):
    def test_random_quotas_against_enumeration(self):
        rng = random.Random(401)
        for trial in range(300):
            m = rng.randint(1, 8)
            k = rng.randint(1, m)
            values = tuple(rng.choice(("red", "blue", "unlisted", None)) for _ in range(m))
            inst = Instance(_ballots(rng, rng.randint(1, 12), m), m, k,
                            candidate_attributes={"class": values})
            witness = rng.sample(range(m), k)
            bounds = {}
            for value in rng.sample(("red", "blue", "absent"), rng.randrange(4)):
                if trial % 2:
                    lo, hi = sorted((rng.randint(0, k), rng.randint(0, k)))
                else:
                    count = sum(values[c] == value for c in witness)
                    lo, hi = rng.randint(0, count), rng.randint(count, k)
                bounds[value] = (lo, hi)
            quotas = {"class": bounds}
            feasible = _feasible_committees(inst, quotas)
            with self.subTest(trial=trial, quotas=quotas):
                if feasible:
                    optimum = max(feasible, key=lambda w: _welfare(inst.approvals, w))
                    self.assertEqual(div_av(inst, quotas=quotas), optimum)
                    sequential = div_seq_cc(inst, quotas=quotas)
                    self.assertIn(sequential, feasible)
                    order = _sequential_reference_order(inst, feasible)
                    self.assertEqual(sequential, tuple(sorted(order)))
                else:
                    for rule in (div_av, div_seq_cc):
                        with self.assertRaises(InfeasibleError):
                            rule(inst, quotas=quotas)

    def test_coverage_ties_and_lower_quota(self):
        inst = Instance(({0, 2}, {0, 2}, {0}, {1, 2, 3}), 4, 2,
                        candidate_attributes={"class": ("a", "a", "a", "b")})
        # Candidates 0 and 2 tie initially. After 0 wins, 2 wins the tie on new coverage by score.
        self.assertEqual(div_seq_cc(inst, quotas={}), (0, 2))
        self.assertEqual(div_av(inst, quotas={}), (0, 2))
        self.assertEqual(div_seq_cc(inst, quotas={"class": {"b": (1, 1)}}), (0, 3))

    def test_unlisted_and_missing_candidates_fill_seats(self):
        inst = Instance(({0, 1, 2}, {0, 1}, {3, 4}), 5, 3,
                        candidate_attributes={"class": (None, "other", "a", "b", "b")})
        quotas = {"class": {"a": (0, 0), "b": (1, 1), "absent": (0, 3)}}
        for rule in (div_av, div_seq_cc):
            with self.subTest(rule=rule.__name__):
                self.assertEqual(rule(inst, quotas=quotas), (0, 1, 3))

    def test_infeasible_single_attribute(self):
        inst = Instance(({0},), 4, 2, candidate_attributes={"class": ("a", "a", "b", "b")})
        for bounds in ({"absent": (1, 1)}, {"a": (2, 1)}, {"a": (3, 4)},
                       {"a": (2, 2), "b": (1, 2)}, {"a": (0, 0), "b": (0, 1)}):
            for rule in (div_av, div_seq_cc):
                with self.subTest(bounds=bounds, rule=rule.__name__), self.assertRaises(InfeasibleError):
                    rule(inst, quotas={"class": bounds})

    def test_multiple_attributes(self):
        inst = Instance(({0, 1, 2}, {0, 1}, {0, 2, 3}), 4, 2,
                        candidate_attributes={"class": ("a", "a", "b", "b"),
                                              "region": ("x", "y", "x", "y")})
        quotas = {"class": {"a": (1, 1)}, "region": {"x": (1, 1)}}
        feasible = _feasible_committees(inst, quotas)
        for ballots in (inst.approvals, ({1, 2}, {1, 2}, {0, 3})):
            profile = inst.with_approvals(ballots)
            expected = max(feasible, key=lambda w: _welfare(profile.approvals, w))
            self.assertEqual(div_av(profile, quotas=quotas), expected)
            self.assertEqual(div_seq_cc(profile, quotas=quotas),
                             tuple(sorted(_sequential_reference_order(profile, feasible))))
        impossible = {"class": {"a": (2, 2)}, "region": {"x": (2, 2)}}
        self.assertFalse(_feasible_committees(inst, impossible))
        for rule in (div_av, div_seq_cc):
            with self.subTest(rule=rule.__name__), self.assertRaises(InfeasibleError):
                rule(inst, quotas=impossible)

    def test_two_attribute_greedy_prefixes_against_enumeration(self):
        rng = random.Random(1057)
        for trial in range(300):
            m = rng.randint(2, 8)
            k = rng.randint(1, m)
            labels = {name: tuple(rng.choice((0, 1, 2, None)) for _ in range(m))
                      for name in ("class", "region")}
            inst = Instance(_ballots(rng, rng.randint(1, 12), m), m, k, candidate_attributes=labels)
            witness = rng.sample(range(m), k)
            quotas = {}
            for name, values in labels.items():
                bounds = {}
                for value in (0, 1):
                    seats = sum(values[c] == value for c in witness)
                    if trial % 2:
                        lo, hi = sorted((rng.randint(0, k), rng.randint(0, k)))
                    else:
                        lo, hi = rng.randint(0, seats), rng.randint(seats, k)
                    bounds[value] = (lo, hi)
                quotas[name] = bounds
            feasible = _feasible_committees(inst, quotas)
            with self.subTest(trial=trial, quotas=quotas):
                if not feasible:
                    with self.assertRaises(InfeasibleError):
                        div_seq_cc(inst, quotas=quotas)
                    continue
                committee = div_seq_cc(inst, quotas=quotas)
                self.assertIn(committee, feasible)
                order = tuple(_div_seq_cc_order(inst, quotas, 2_000_000))
                self.assertEqual(committee, tuple(sorted(order)))
                self.assertEqual(order, _sequential_reference_order(inst, feasible))
                for length in range(1, k + 1):
                    prefix = set(order[:length])
                    self.assertTrue(any(prefix.issubset(w) for w in feasible), order[:length])

    def test_joint_completion_and_search_budget(self):
        # With 0 elected, each lower bound is reachable alone, but no one candidate meets both.
        inst = Instance(({0}, {0}, {0}, {2}, {2}, {1}), 3, 2,
                        candidate_attributes={"class": (None, 1, None), "region": (None, None, 1)})
        quotas = {"class": {1: (1, 2)}, "region": {1: (1, 2)}}
        # The first expansion rejects candidate 0. The next search shares the remaining budget.
        for budget in (0, 1):
            with self.subTest(budget=budget), self.assertRaises(TooLargeError):
                div_seq_cc(inst, quotas=quotas, budget=budget)
        self.assertEqual(tuple(_div_seq_cc_order(inst, quotas, 20)), (2, 1))
        self.assertEqual(div_seq_cc(inst, quotas=quotas, budget=20), (1, 2))
        self.assertEqual(div_seq_cc(inst, quotas={"class": quotas["class"]}, budget=0), (0, 1))

    def test_three_attributes_must_hold_together(self):
        # Any pair of the three quotas permits candidate 0, who has the most approvals.
        attrs = {"a": (0, 1, 1, 0), "b": (0, 1, 0, 1), "c": (0, 0, 1, 1)}
        inst = Instance(({0}, {0}, {0}, {3}, {3}, {2}), 4, 2, candidate_attributes=attrs)
        quotas = {name: {1: (1, 2)} for name in attrs}
        feasible = _feasible_committees(inst, quotas)
        self.assertEqual(_sequential_reference_order(inst, feasible), (3, 2))
        self.assertEqual(div_seq_cc(inst, quotas=quotas), (2, 3))


class RegistrationTests(unittest.TestCase):
    def test_registered_guarantees(self):
        for fn, goal, axiom, partial in (
            (exo_first_stage, "proportionality-exogenous", "exo", True),
            (exo_greedy, "proportionality-exogenous", "exo", False),
            (div_av, "diversity-candidates", "div", False),
            (div_seq_cc, "diversity-candidates", "div", False),
        ):
            with self.subTest(rule=fn.__name__):
                info = rule_info(fn.__name__)
                self.assertIs(info.fn, fn)
                self.assertEqual((info.goal, info.guarantees, info.partial), (goal, (axiom,), partial))


if __name__ == "__main__":
    unittest.main()
