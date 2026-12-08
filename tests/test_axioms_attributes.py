"""Definition-based tests of voter group guarantees and candidate class quotas."""
import random
import unittest
from fractions import Fraction
from itertools import combinations

from method.axioms.diversity import check_div, div_feasible, proportional_quotas
from method.axioms.exogenous import check_exo, exo_seats, exo_thresholds
from method.core import AXIOMS, Instance, get_axiom


def committees(instance):
    for size in range(instance.k + 1):
        yield from combinations(range(instance.m), size)


def reference_exo_groups(instance, attribute):
    groups = {}
    for voter, value in enumerate(instance.voter_attributes[attribute]):
        if value is not None:
            groups.setdefault(value, []).append(voter)
    result = {}
    for value, voters in groups.items():
        seats = instance.k * len(voters) // instance.n
        threshold = max(
            sum(c in instance.approvals[i] for c in subset for i in voters)
            for size in range(seats + 1) for subset in combinations(range(instance.m), size)
        )
        result[value] = (voters, seats, threshold)
    return result


def reference_exo_check(instance, committee, group_data, strength):
    ratios, violations = [], []
    for attribute, groups in group_data.items():
        for value, (voters, seats, threshold) in groups.items():
            utility = sum(c in instance.approvals[i] for i in voters for c in committee)
            ratios.append(Fraction(utility, threshold) if threshold else Fraction(1))
            if utility < strength * threshold:
                violations.append(dict(attribute=attribute, value=value, size=len(voters),
                                       seats=seats, threshold=threshold, utility=utility))
    return min(ratios, default=Fraction(1)), violations


def reference_div(instance, committee, quotas):
    degree, violations = 0, []
    for attribute, classes in quotas.items():
        values = instance.candidate_attributes[attribute]
        for value, (lower, upper) in classes.items():
            count = sum(values[c] is not None and values[c] == value for c in committee)
            if not lower <= count <= upper:
                degree += max(lower - count, 0) + max(count - upper, 0)
                violations.append(dict(attribute=attribute, value=value, count=count, lower=lower, upper=upper))
    return degree, violations


class ExogenousTests(unittest.TestCase):
    def test_paper_two_voter_attributes(self):
        instance = Instance(((0,), (0,), (1,), (1,), (2,), (2,)), 3, 2, voter_attributes={
            "t": (1, 2, 2, 2, 1, 1), "t2": (1, 1, 2, 2, 1, 2),
        })
        self.assertTrue(check_exo(instance, (1, 2), attributes="t").satisfied)
        self.assertTrue(check_exo(instance, (0, 1), attributes="t2").satisfied)
        for committee in combinations(range(3), 2):
            self.assertFalse(check_exo(instance, committee).satisfied)
        result = check_exo(instance, (0, 2), attributes=iter(("t", "t2", "t")))
        self.assertEqual(result.degree, 0.5)
        self.assertEqual(result.witness["violations"], [
            dict(attribute=t, value=2, size=3, seats=1, threshold=2, utility=1) for t in ("t", "t2")
        ])

    def test_against_all_group_subcommittees(self):
        rng = random.Random(7351)
        for trial in range(30):
            n, m = rng.randint(1, 10), rng.randint(1, 6)
            ballots = tuple({c for c in range(m) if rng.random() < 0.45} for _ in range(n))
            attrs = {t: tuple(rng.choice((0, "east", None)) for _ in range(n)) for t in ("t", "t2")}
            instance = Instance(ballots, m, rng.randint(1, m), voter_attributes=attrs)
            group_data = {t: reference_exo_groups(instance, t) for t in attrs}
            for t, groups in group_data.items():
                self.assertEqual(exo_seats(instance, t), {v: q for v, (_, q, _) in groups.items()})
                self.assertEqual(exo_thresholds(instance, t), {v: tau for v, (_, _, tau) in groups.items()})
            for committee in committees(instance):
                for strength in (0, Fraction(2, 3), 1, Fraction(3, 2)):
                    with self.subTest(trial=trial, committee=committee, strength=strength):
                        degree, failures = reference_exo_check(instance, committee, group_data, strength)
                        result = check_exo(instance, committee, strength=strength)
                        self.assertIs(result.satisfied, not failures)
                        self.assertEqual(result.degree, float(degree))
                        self.assertEqual(result.witness, {"violations": failures} if failures else None)

    def test_union_of_group_best_candidates_and_its_supersets(self):
        rng = random.Random(901)
        for trial in range(60):
            n, m = rng.randint(2, 12), rng.randint(2, 7)
            k = rng.randint(1, m)
            ballots = tuple({c for c in range(m) if rng.random() < 0.55} for _ in range(n))
            values = tuple(rng.choice((1, 2, 3, None)) for _ in range(n))
            instance = Instance(ballots, m, k, voter_attributes={"t": values})
            union = set()
            for value in set(values) - {None}:
                group = [ballots[i] for i in range(n) if values[i] == value]
                q = k * len(group) // n
                scores = [sum(c in ballot for ballot in group) for c in range(m)]
                ranked = sorted(range(m), key=lambda c: (-scores[c], c))
                union.update(ranked[:q])
            self.assertLessEqual(len(union), k)
            for committee in committees(instance):
                if union.issubset(committee):
                    with self.subTest(trial=trial, committee=committee):
                        self.assertTrue(check_exo(instance, committee, attributes="t").satisfied)

    def test_exact_strength_and_degenerate_thresholds(self):
        instance = Instance(((0, 1), (0, 1), (0,)), 2, 1, voter_attributes={"t": (0, 0, 0)})
        boundary = Fraction(2, 3)
        self.assertTrue(check_exo(instance, (1,), strength=boundary).satisfied)
        self.assertFalse(check_exo(instance, (1,), strength=boundary + Fraction(1, 10**30)).satisfied)
        sparse = instance.with_attributes(voter={"t": (None, 0, None)})
        self.assertEqual(exo_seats(sparse, "t"), {0: 0})
        self.assertEqual(exo_thresholds(sparse, "t"), {0: 0})
        self.assertTrue(check_exo(sparse, (), strength=2).satisfied)
        self.assertEqual(check_exo(sparse, ()).degree, 1.0)
        self.assertTrue(check_exo(instance, (), attributes=()).satisfied)
        self.assertEqual(check_exo(instance, (), attributes=()).degree, 1.0)
        unanimous = Instance(((0, 1),) * 4, 2, 2, voter_attributes={"t": (0, 0, 1, 1)})
        self.assertEqual(check_exo(unanimous, (0, 1)).degree, 2.0)


class DiversityTests(unittest.TestCase):
    def test_axiom_registry(self):
        for name, fn, goal in (("exo", check_exo, "proportionality-exogenous"),
                               ("div", check_div, "diversity-candidates")):
            self.assertIs(get_axiom(name), fn)
            self.assertEqual(AXIOMS[name].goal, goal)
            self.assertEqual(AXIOMS[name].verification, "polynomial")

    def test_paper_incompatible_attributes(self):
        attrs = {"t": (1, 1, 2), "t2": (1, 1, 2)}
        instance = Instance(((),), 3, 2, candidate_attributes=attrs)
        quotas = {"t": {1: (1, 1), 2: (1, 1)}, "t2": {1: (2, 2), 2: (0, 0)}}
        for t in attrs:
            self.assertTrue(div_feasible(instance, {t: quotas[t]}, budget=0))
        self.assertFalse(div_feasible(instance, quotas))
        for committee in combinations(range(3), 2):
            self.assertFalse(check_div(instance, committee, quotas=quotas).satisfied)

    def test_paper_unique_feasible_committee(self):
        instance = Instance(((),), 6, 4, candidate_attributes={"t": (1, 1, 2, 2, 3, 3)})
        quotas = {"t": {1: (2, 4), 2: (2, 4), 3: (0, 4)}}
        feasible = [w for w in combinations(range(6), 4) if check_div(instance, w, quotas=quotas).satisfied]
        self.assertEqual(feasible, [(0, 1, 2, 3)])
        self.assertTrue(div_feasible(instance, quotas))
        partial = check_div(instance, (0,), quotas=quotas)
        self.assertFalse(partial.satisfied)
        self.assertEqual(partial.degree, 3)
        self.assertEqual(partial.witness["violations"], [
            dict(attribute="t", value=1, count=1, lower=2, upper=4),
            dict(attribute="t", value=2, count=0, lower=2, upper=4),
        ])

    def test_closed_form_unlisted_and_absent_classes(self):
        instance = Instance(((),), 6, 4, candidate_attributes={"t": ("a", "a", "a", "b", None, None)})
        for classes, expected in [
            ({"a": (1, 1)}, True), ({"a": (0, 0)}, False),
            ({"a": (3, 6), "b": (2, 2)}, False), ({"absent": (1, 2)}, False),
            ({None: (0, 0)}, True), ({None: (1, 1)}, False), ({"a": (2, 1)}, False),
        ]:
            self.assertIs(div_feasible(instance, {"t": classes}, budget=0), expected)
        self.assertTrue(div_feasible(instance, {}, budget=0))
        self.assertTrue(check_div(instance, (4, 5), quotas={"t": {None: (0, 0)}}).satisfied)

    def test_profiles_and_search_budget(self):
        instance = Instance(((),), 120, 60, candidate_attributes={
            "a": (0,) * 40 + (1,) * 80, "b": (0,) * 80 + (1,) * 40,
        })
        quotas = {"a": {0: (20, 20), 1: (40, 40)}, "b": {0: (40, 40), 1: (20, 20)}}
        self.assertIsNone(div_feasible(instance, quotas, budget=1))
        self.assertTrue(div_feasible(instance, quotas, budget=8))

    def test_against_enumeration_for_one_and_overlapping_attributes(self):
        rng = random.Random(726)
        for trial in range(52):
            m = rng.randint(2, 7)
            k = rng.randint(1, m)
            attrs = {t: tuple(rng.choice((0, "A", None)) for _ in range(m)) for t in ("x", "y", "z")}
            instance = Instance(((),), m, k, candidate_attributes=attrs)
            sample = rng.sample(range(m), k)
            quotas = {}
            for t, values in attrs.items():
                classes = {}
                for value in (0, "A", "absent"):
                    if rng.random() < 0.65:
                        count = sum(values[c] == value for c in sample)
                        if trial % 2:
                            lower = rng.randint(0, k)
                            upper = rng.randint(lower, k + 1)
                        else:
                            lower, upper = rng.randint(0, count), rng.randint(count, k + 1)
                        classes[value] = lower, upper
                quotas[t] = classes
                feasible = False
                for committee in committees(instance):
                    with self.subTest(trial=trial, attrs=tuple(quotas), committee=committee):
                        degree, failures = reference_div(instance, committee, quotas)
                        if len(committee) == k and not failures:
                            feasible = True
                        result = check_div(instance, committee, quotas=quotas)
                        self.assertIs(result.satisfied, not failures)
                        self.assertEqual(result.degree, degree)
                        self.assertEqual(result.witness, {"violations": failures} if failures else None)
                self.assertIs(div_feasible(instance, quotas), feasible)

    def test_quota_bases_and_missing_values(self):
        instance = Instance(((0, 2, 5), (0, 5), (1, 5), (5,)), 6, 4,
                            voter_attributes={"t": ("x", "y", None, "other")},
                            candidate_attributes={"t": ("x", "x", "y", "y", "y", None),
                                                  "district": (1, 1, 1, 2, 2, 2)})
        for basis, expected in [
            ("pool", {"x": (1, 2), "y": (2, 2)}),
            ("approvals", {"x": (1, 2), "y": (0, 1)}),
            ("voters", {"x": (1, 1), "y": (1, 1)}),
        ]:
            self.assertEqual(proportional_quotas(instance, "t", basis=basis)["t"], expected)
            loose = proportional_quotas(instance, ("t",), tightness=0, basis=basis)
            self.assertEqual(loose, {"t": {"x": (0, 2), "y": (0, 3)}})
            for committee in committees(instance):
                self.assertEqual(reference_div(instance, committee, loose)[0], 0)
        fallback = proportional_quotas(instance, iter(("t", "district")), basis="voters")
        self.assertEqual(fallback["district"], {1: (2, 2), 2: (2, 2)})
        empty = instance.with_approvals(((),) * 4)
        self.assertEqual(proportional_quotas(empty, "t", basis="approvals")["t"],
                         {"x": (1, 2), "y": (2, 2)})

    def test_quota_interpolation_and_class_capacity(self):
        instance = Instance(((0,),), 60, 50, candidate_attributes={"t": (1,) * 60})
        self.assertEqual(proportional_quotas(instance, "t", tightness=0.58), {"t": {1: (29, 50)}})
        instance = Instance(((0,),), 4, 3, candidate_attributes={"t": (1, 2, 2, 2)})
        exact = proportional_quotas(instance, "t", basis="approvals")
        self.assertEqual(exact, {"t": {1: (3, 1), 2: (0, 0)}})
        self.assertFalse(div_feasible(instance, exact))
        relaxed = proportional_quotas(instance, "t", basis="approvals", tightness=Fraction(1, 3))
        self.assertEqual(relaxed, {"t": {1: (1, 1), 2: (0, 2)}})
        self.assertTrue(div_feasible(instance, relaxed))

    def test_quota_rounding_against_integer_seat_counts(self):
        rng = random.Random(367)
        for _ in range(30):
            n, m = rng.randint(1, 12), rng.randint(1, 7)
            k = rng.randint(1, m)
            values = tuple(rng.choice((0, 1, None)) for _ in range(m))
            voters = tuple(rng.choice((0, 1, None)) for _ in range(n))
            ballots = tuple({c for c in range(m) if rng.random() < 0.3} for _ in range(n))
            instance = Instance(ballots, m, k, voter_attributes={"t": voters}, candidate_attributes={"t": values})
            approvals = tuple(values[c] for ballot in ballots for c in ballot)
            tightness = Fraction(rng.randint(0, 10), 10)
            for basis, population in (("pool", values), ("voters", voters), ("approvals", approvals or values)):
                expected = {}
                for value in set(values) - {None}:
                    target = k * Fraction(population.count(value), len(population))
                    lower = max(seats for seats in range(k + 1) if seats <= tightness * target)
                    upper = min(seats for seats in range(k + 1) if seats >= k - tightness * (k - target))
                    expected[value] = lower, min(upper, values.count(value))
                self.assertEqual(proportional_quotas(instance, "t", basis=basis, tightness=tightness),
                                 {"t": expected})


if __name__ == "__main__":
    unittest.main()
