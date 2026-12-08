"""Check the published constructions by enumeration and the sampling laws independently."""
import math
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations

import numpy as np

from method.core import Instance
from method.core.thresholds import max_justified_seats, proportional_seats
from synthetic_exp.generators import (
    MODELS, add_candidate_classes, add_voter_attribute, div_infinite_price,
    div_two_attributes_infeasible, elkind_coverage, euclidean, exo_single_attribute,
    exo_two_attributes_infeasible, fjr_not_ejr_plus_example, flip_noise, fpjr_pav_example,
    grouped_electorate, impartial_culture, lackner_skowron, party_list, resampling, truncate_ballots,
)


def committees(instance):
    return map(frozenset, combinations(range(instance.m), instance.k))


def sw(ballots, committee):
    return sum(len(ballot & committee) for ballot in ballots)


def cov(ballots, committee):
    return sum(bool(ballot & committee) for ballot in ballots)


def optima(instance, objective, accepts):
    outcomes = [(objective(instance.approvals, w), accepts(w)) for w in committees(instance)]
    return max(value for value, _ in outcomes), max((v for v, ok in outcomes if ok), default=None)


def coalitions(instance):
    for size in range(1, instance.n + 1):
        seats = max_justified_seats(size, instance.n, instance.k)
        if seats:
            for group in combinations(instance.approvals, size):
                yield group, seats


def cohesive_demands(instance):
    demands = {}
    for group, seats in coalitions(instance):
        ell = min(seats, len(frozenset.intersection(*group)))
        if ell:
            union = frozenset.union(*group)
            demands[union] = max(ell, demands.get(union, 0))
    return demands


def jr(committee, demands):
    return all(committee & union for union in demands)


def pjr(committee, demands):
    return all(len(committee & union) >= ell for union, ell in demands.items())


def ejr_plus(instance, committee):
    for group, seats in coalitions(instance):
        if frozenset.intersection(*group) - committee and max(len(b & committee) for b in group) < seats:
            return False
    return True


def full_representation(instance, committee, *, individual):
    for group, seats in coalitions(instance):
        union = frozenset.union(*group)
        represented = max(len(b & committee) for b in group) if individual else len(union & committee)
        for size in range(represented + 1, min(seats, len(union)) + 1):
            for witness in map(frozenset, combinations(sorted(union), size)):
                if all(len(ballot & witness) > represented for ballot in group):
                    return False
    return True


def exo_demands(instance, *attributes):
    demands = []
    for attribute in attributes:
        labels = instance.voter_attributes[attribute]
        for value in set(labels) - {None}:
            group = [b for b, label in zip(instance.approvals, labels) if label == value]
            seats = proportional_seats(len(group), instance.n, instance.k)
            subsets = combinations(range(instance.m), seats)
            demands.append((group, max(sw(group, frozenset(b)) for b in subsets)))
    return demands


def exo(committee, demands):
    return all(sw(group, committee) >= threshold for group, threshold in demands)


def div(instance, committee, quotas):
    for name, bounds in quotas.items():
        counts = Counter(instance.candidate_attributes[name][c] for c in committee)
        if any(not lo <= counts[d] <= hi for d, (lo, hi) in bounds.items()):
            return False
    return True


def rates_by_group(instance, name):
    """Observed entry rates conditional on voter and candidate group labels matching or differing."""
    voters, candidates = instance.voter_attributes[name], instance.candidate_attributes[name]
    sizes = Counter(candidates)
    own_entries = sum(sizes[v] for v in voters)
    own_approvals = sum(sum(candidates[c] == v for c in ballot) for v, ballot in zip(voters, instance.approvals))
    approvals = sum(map(len, instance.approvals))
    return own_approvals / own_entries, (approvals - own_approvals) / (instance.n * instance.m - own_entries)


class ConstructionTests(unittest.TestCase):
    def test_lackner_skowron(self):
        for s in (1, 2, 3):
            with self.subTest(s=s):
                inst = lackner_skowron(s)
                k = s * s
                self.assertEqual((inst.n, inst.m, inst.k), (k, 2 * k - s, k))
                self.assertEqual(inst.approvals[:s], (frozenset(range(k)),) * s)
                self.assertEqual(inst.approvals[s:], tuple({c} for c in range(k, inst.m)))
                demands = cohesive_demands(inst)
                best, constrained = optima(inst, sw, lambda w: jr(w, demands))
                self.assertEqual((best, constrained), (s * k, 2 * k - s))
                self.assertEqual(Fraction(best, constrained), Fraction(k, 2 * s - 1))
                self.assertEqual((inst.meta["optimal_sw"], inst.meta["optimal_sw_jr"]), (best, constrained))
                self.assertEqual(inst.meta["price_sw_jr"], best / constrained)

    def test_elkind_coverage(self):
        for k in (2, 4, 6):
            with self.subTest(k=k):
                inst = elkind_coverage(k)
                self.assertEqual((inst.n, inst.m, inst.k), (2 * k, 3 * k // 2, k))
                self.assertEqual(inst.approvals[:k], (frozenset(range(k // 2)),) * k)
                self.assertEqual(inst.approvals[k:], tuple({c} for c in range(k // 2, inst.m)))
                demands = cohesive_demands(inst)
                best, constrained = optima(inst, cov, lambda w: pjr(w, demands))
                self.assertEqual((best, constrained), (2 * k - 1, 3 * k // 2))
                self.assertEqual(Fraction(best, constrained), Fraction(4 * k - 2, 3 * k))
                self.assertEqual((inst.meta["optimal_cov"], inst.meta["optimal_cov_pjr"]), (best, constrained))
                self.assertEqual(inst.meta["price_cov_pjr"], best / constrained)

    def test_one_attribute_exo_price(self):
        for k, r in ((1, 2), (3, 1), (2, 3), (3, 2), (3, 4)):
            with self.subTest(k=k, r=r):
                inst = exo_single_attribute(k, r)
                self.assertEqual((inst.n, inst.m, inst.k), (k * r, k + (k - 1) * r, k))
                self.assertEqual(inst.approvals[:r], (frozenset(range(k)),) * r)
                self.assertEqual(inst.approvals[r:], tuple({c} for c in range(k, inst.m)))
                self.assertEqual(Counter(inst.voter_attributes["group"]), {g: r for g in range(k)})
                demands = exo_demands(inst, "group")
                best, constrained = optima(inst, sw, lambda w: exo(w, demands))
                self.assertEqual((best, constrained), (k * r, r + k - 1))
                self.assertEqual((inst.meta["optimal_sw"], inst.meta["optimal_sw_exo"]), (best, constrained))
                self.assertEqual(inst.meta["price_sw_exo"], best / constrained)

    def test_incompatible_exo_partitions(self):
        inst = exo_two_attributes_infeasible()
        for name, winner in (("t", {1, 2}), ("t2", {0, 1})):
            demands = exo_demands(inst, name)
            self.assertEqual([w for w in committees(inst) if exo(w, demands)], [winner])
        both = exo_demands(inst, "t", "t2")
        self.assertEqual(optima(inst, sw, lambda w: exo(w, both)), (4, None))
        self.assertIsNone(inst.meta["optimal_sw_exo"])
        self.assertEqual(inst.meta["price_sw_exo"], math.inf)

    def test_axiom_separations(self):
        inst = fpjr_pav_example()
        self.assertEqual(inst.meta["committee"], (0, 1, 2, *range(6, 15)))
        winner = frozenset(inst.meta["committee"])
        self.assertTrue(ejr_plus(inst, winner))
        self.assertFalse(full_representation(inst, winner, individual=False))
        harmonic = [sum((Fraction(1, j) for j in range(1, u + 1)), Fraction()) for u in range(inst.k + 1)]

        def pav(w):
            return sum(harmonic[len(b & w)] for b in inst.approvals)

        self.assertEqual(pav(winner), max(map(pav, committees(inst))))
        self.assertEqual((inst.meta["optimal_sw"], inst.meta["optimal_cov"]),
                         (max(sw(inst.approvals, w) for w in committees(inst)),
                          max(cov(inst.approvals, w) for w in committees(inst))))
        inst = fjr_not_ejr_plus_example()
        self.assertEqual(inst.meta["committee"], (1, 2))
        winner = frozenset(inst.meta["committee"])
        self.assertTrue(full_representation(inst, winner, individual=True))
        self.assertFalse(ejr_plus(inst, winner))
        self.assertEqual(optima(inst, sw, lambda w: True)[0], inst.meta["optimal_sw"])
        self.assertEqual(optima(inst, cov, lambda w: True)[0], inst.meta["optimal_cov"])

    def test_diversity_prices(self):
        inst, quotas = div_two_attributes_infeasible()
        for name, witness in (("t", {0, 2}), ("t2", {0, 1})):
            self.assertTrue(div(inst, witness, {name: quotas[name]}))
        self.assertEqual(optima(inst, sw, lambda w: div(inst, w, quotas)), (2, None))
        self.assertIsNone(inst.meta["optimal_sw_div"])
        self.assertEqual(inst.meta["price_sw_div"], math.inf)

        inst, quotas = div_infinite_price()
        feasible = [w for w in committees(inst) if div(inst, w, quotas)]
        self.assertEqual(feasible, [{0, 1, 2, 3}])
        for objective in (sw, cov):
            best, constrained = optima(inst, objective, lambda w: div(inst, w, quotas))
            self.assertGreater(best, 0)
            self.assertEqual(constrained, 0)
            self.assertEqual(inst.meta["optimal_" + objective.__name__], best)
            self.assertEqual(inst.meta["optimal_" + objective.__name__ + "_div"], constrained)
            self.assertEqual(inst.meta["price_" + objective.__name__ + "_div"], math.inf)


class SamplingTests(unittest.TestCase):
    def test_model_registry_shapes_and_seeds(self):
        cases = {"impartial_culture": dict(p=0.3), "euclidean": dict(dim=2, radius=0.35),
                 "resampling": dict(p=0.4, phi=0.6), "party_list": dict(parties=3, noise=0.1)}
        self.assertEqual(set(MODELS), set(cases))
        for name, params in cases.items():
            with self.subTest(name=name):
                fn = MODELS[name]
                inst = fn(40, 13, 4, seed=17, **params)
                self.assertEqual(inst.to_dict(), fn(40, 13, 4, seed=17, **params).to_dict())
                self.assertNotEqual(inst.approvals, fn(40, 13, 4, seed=18, **params).approvals)
                self.assertEqual((inst.n, inst.m, inst.k), (40, 13, 4))
                self.assertTrue(all(b <= set(range(inst.m)) for b in inst.approvals))
                for key, value in dict(n=40, m=13, k=4, seed=17, **params).items():
                    self.assertEqual(inst.meta[key], value)

    def test_impartial_and_spatial_rates(self):
        inst = impartial_culture(4000, 50, 3, p=0.3, seed=62)
        self.assertAlmostEqual(sum(map(len, inst.approvals)) / (inst.n * inst.m), 0.3, delta=0.008)
        self.assertAlmostEqual(sum({0, 1} <= b for b in inst.approvals) / inst.n, 0.3**2, delta=0.016)
        for p in (0, 1):
            self.assertTrue(all(len(b) == 8 * p for b in impartial_culture(9, 8, 1, p=p, seed=1).approvals))

        inst = euclidean(2500, 100, 4, dim=1, radius=0.25, seed=367)
        # P(|X-Y| <= r) = 1 - (1-r)² for two independent uniform points on the unit interval.
        self.assertAlmostEqual(sum(map(len, inst.approvals)) / (inst.n * inst.m), 1 - 0.75**2, delta=0.035)
        rng = np.random.default_rng(73)
        voters, candidates = rng.random((29, 3)), rng.random((13, 3))
        expected = tuple(frozenset(c for c, y in enumerate(candidates) if math.dist(x, y) <= 0.5) for x in voters)
        self.assertEqual(euclidean(29, 13, 4, dim=3, radius=0.5, seed=73).approvals, expected)

    def test_resampling_center_and_conditional_rates(self):
        inst = resampling(24, 100, 4, p=0.29, phi=0, seed=3)
        self.assertEqual(len(inst.approvals[0]), 29)
        self.assertEqual(set(inst.approvals), {frozenset(inst.meta["central_ballot"])})
        thirds = resampling(1, 3, 1, p=Fraction(1, 3), phi=0, seed=1)
        self.assertEqual(len(thirds.approvals[0]), 1)
        replay = resampling(1, 3, 1, p=thirds.meta["p"], phi=0, seed=1)
        self.assertEqual(replay.to_dict(), thirds.to_dict())
        inst = resampling(2, 100, 1, p=np.float32(0.29), phi=0, seed=np.int64(1))
        self.assertEqual(len(inst.approvals[0]), 29)
        self.assertIsInstance(inst.meta["seed"], int)
        for phi in (0.4, 1):
            inst = resampling(4000, 30, 4, p=0.3, phi=phi, seed=5)
            center = frozenset(inst.meta["central_ballot"])
            inside = sum(len(b & center) for b in inst.approvals) / (inst.n * len(center))
            outside = sum(len(b - center) for b in inst.approvals) / (inst.n * (inst.m - len(center)))
            self.assertEqual(len(center), 9)
            self.assertAlmostEqual(inside, 1 - phi + phi * 0.3, delta=0.012)
            self.assertAlmostEqual(outside, phi * 0.3, delta=0.012)

    def test_party_blocks_weights_and_flips(self):
        inst = party_list(6000, 10, 3, parties=3, weights=(1, 3, 0), noise=0.12, seed=81)
        labels = inst.voter_attributes["party"]
        self.assertEqual(inst.candidate_attributes["party"], (0,) * 4 + (1,) * 3 + (2,) * 3)
        self.assertAlmostEqual(labels.count(0) / inst.n, 0.25, delta=0.02)
        self.assertNotIn(2, labels)
        own, other = rates_by_group(inst, "party")
        self.assertAlmostEqual(own, 0.88, delta=0.012)
        self.assertAlmostEqual(other, 0.12, delta=0.012)
        for noise in (0, 1):
            inst = party_list(100, 8, 2, noise=noise, seed=81)
            for group, ballot in zip(inst.voter_attributes["party"], inst.approvals):
                self.assertEqual(ballot, {c for c, g in enumerate(inst.candidate_attributes["party"])
                                          if (g == group) != bool(noise)})

    def test_homophily_and_group_sizes(self):
        sizes = (1500, 500, 2000)
        for h in (0, 0.75, 1):
            params = dict(groups=3, homophily=h, approval_rate=0.2, group_sizes=sizes, seed=42)
            inst = grouped_electorate(sum(sizes), 30, 5, **params)
            self.assertEqual(inst.to_dict(), grouped_electorate(sum(sizes), 30, 5, **params).to_dict())
            self.assertEqual(Counter(inst.voter_attributes["group"]), dict(enumerate(sizes)))
            self.assertEqual(inst.candidate_attributes["group"], (0,) * 10 + (1,) * 10 + (2,) * 10)
            inside, outside = rates_by_group(inst, "group")
            self.assertAlmostEqual(inside, 0.2 * (1 + 2 * h), delta=0.012)
            self.assertAlmostEqual(outside, 0.2 * (1 - h), delta=0.012)
        clipped = grouped_electorate(9, 8, 3, groups=4, homophily=1, approval_rate=0.6, seed=52)
        self.assertEqual(rates_by_group(clipped, "group"), (1, 0))
        self.assertEqual(Counter(clipped.voter_attributes["group"]), {0: 3, 1: 2, 2: 2, 3: 2})

    def test_added_voter_attributes(self):
        inst = grouped_electorate(6000, 9, 3, groups=3, homophily=0.4, seed=51)
        for rho in (0, 0.65, 1):
            kwargs = dict(groups=3, source="group", correlation=rho, seed=88)
            with_attr = add_voter_attribute(inst, "district", **kwargs)
            self.assertEqual(with_attr.to_dict(), add_voter_attribute(inst, "district", **kwargs).to_dict())
            labels = with_attr.voter_attributes["district"]
            matches = sum(a == b for a, b in zip(labels, inst.voter_attributes["group"]))
            self.assertAlmostEqual(matches / inst.n, rho + (1 - rho) / 3, delta=0.02)
            self.assertEqual(with_attr.approvals, inst.approvals)
            self.assertEqual(with_attr.candidate_attributes, inst.candidate_attributes)
            self.assertEqual(with_attr.meta["correlation"], rho)
        self.assertNotIn("district", inst.voter_attributes)
        inst = Instance(((),) * 6, 2, 1, voter_attributes={"a": ("b", None, "a", "c", "a", "b")})
        labels = add_voter_attribute(inst, "b", groups=2, source="a", correlation=1, seed=4).voter_attributes["b"]
        self.assertIn(labels[1], (0, 1))
        self.assertEqual((labels[0], *labels[2:]), (0, 1, 0, 1, 0))

    def test_popularity_skew_and_ties(self):
        m = 300
        inst = Instance((range(0, m, 3), [c for c in range(m) if c % 3 < 2], range(m)), m, 4)
        expected = tuple(c % 3 for c in range(m))
        for skew in (0, 0.6, 1):
            params = dict(classes=3, skew=skew, seed=12)
            result = add_candidate_classes(inst, "class", **params)
            labels = result.candidate_attributes["class"]
            self.assertEqual(result.to_dict(), add_candidate_classes(inst, "class", **params).to_dict())
            self.assertAlmostEqual(sum(a == b for a, b in zip(expected, labels)) / m,
                                   skew + (1 - skew) / 3, delta=0.08)
            if skew == 1:
                self.assertEqual(labels, expected)
        tied = add_candidate_classes(Instance((range(7),), 7, 2), "class", classes=3, skew=1, seed=5)
        self.assertEqual(tied.candidate_attributes["class"], (0, 0, 0, 1, 1, 2, 2))

    def test_perturbation_identities_and_endpoints(self):
        inst = Instance(((0, 2), (), (0, 1, 2)), 3, 2, {"g": (0, 0, 1)}, {"t": (1, 2, 3)},
                        ("A", "B", "C"), {"example": True})
        self.assertIs(flip_noise(inst, eps=0, seed=3), inst)
        self.assertIs(truncate_ballots(inst, max_length=100, seed=3), inst)
        flipped = flip_noise(inst, eps=1, seed=3)
        self.assertEqual(flipped.approvals, tuple(set(range(inst.m)) - b for b in inst.approvals))
        truncated = truncate_ballots(inst, max_length=0, seed=4)
        self.assertTrue(all(not b for b in truncated.approvals))
        for changed in (flipped, truncated):
            self.assertEqual(changed.k, inst.k)
            self.assertEqual(changed.voter_attributes, inst.voter_attributes)
            self.assertEqual(changed.candidate_attributes, inst.candidate_attributes)
            self.assertEqual(changed.candidate_names, inst.candidate_names)
            self.assertEqual(changed.meta["source_meta"], inst.meta)

    def test_independent_flips_and_uniform_truncation(self):
        base = frozenset((0, 2, 4, 5))
        inst = Instance((base,) * 6000 + ((1,), ()), 6, 2)
        flipped = flip_noise(inst, eps=0.2, seed=28)
        self.assertEqual(flipped.to_dict(), flip_noise(inst, eps=0.2, seed=28).to_dict())
        flips = sum(len(a ^ b) for a, b in zip(inst.approvals, flipped.approvals))
        self.assertAlmostEqual(flips / (inst.n * inst.m), 0.2, delta=0.012)
        truncated = truncate_ballots(inst, max_length=2, seed=28)
        self.assertEqual(truncated.to_dict(), truncate_ballots(inst, max_length=2, seed=28).to_dict())
        self.assertEqual(truncated.approvals[-2:], inst.approvals[-2:])
        counts = Counter(truncated.approvals[:-2])
        self.assertEqual(set(counts), set(map(frozenset, combinations(base, 2))))
        for count in counts.values():
            self.assertAlmostEqual(count / 6000, 1 / 6, delta=0.018)

    def test_invalid_parameters(self):
        invalid = (
            lambda: lackner_skowron(0), lambda: elkind_coverage(3), lambda: exo_single_attribute(2, 0),
            lambda: impartial_culture(10, 5, 6, p=0.5, seed=1),
            lambda: resampling(10, 5, 2, p=0.5, phi=-0.1, seed=1),
            lambda: euclidean(10, 5, 2, dim=2, radius=float("nan"), seed=1),
            lambda: party_list(10, 5, 2, parties=2, weights=(0, 0), seed=1),
            lambda: grouped_electorate(10, 5, 2, groups=2, homophily=0.5, group_sizes=(2, 7), seed=1),
            lambda: truncate_ballots(fjr_not_ejr_plus_example(), max_length=-1, seed=1),
        )
        for make in invalid:
            with self.assertRaises(ValueError):
                make()


if __name__ == "__main__":
    unittest.main()
