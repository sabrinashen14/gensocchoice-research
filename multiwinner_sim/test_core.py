"""Compare the candidate-based checker against all voter coalitions."""
from itertools import combinations
import random
import unittest

from .core import Profile, check_axioms, elect, evaluate


def reference(profile, committee):
    winners = set(committee)
    result = dict(jr=True, pjr=True, ejr=True)
    n = len(profile.ballots)
    for size in range(1, n + 1):
        for ids in combinations(range(n), size):
            common = set.intersection(*(set(profile.ballots[i]) for i in ids))
            union = set.union(*(set(profile.ballots[i]) for i in ids))
            utility = [len(profile.ballots[i] & winners) for i in ids]
            for level in range(1, profile.seats + 1):
                if size * profile.seats >= level * n and len(common) >= level:
                    if len(union & winners) < level:
                        result["pjr"] = False
                    if max(utility) < level:
                        result["ejr"] = False
                        if level == 1:
                            result["jr"] = False
    return result


class VotingTests(unittest.TestCase):
    def test_checker_matches_all_coalitions_and_witnesses(self):
        rng = random.Random(2026)
        for _ in range(60):
            profile = Profile(tuple(frozenset(c for c in range(5) if rng.random() < .45)
                                    for _ in range(6)), 5, 3)
            for committee in combinations(range(5), 3):
                actual = check_axioms(profile, committee)
                self.assertEqual({name: value["satisfied"] for name, value in actual.items()},
                                 reference(profile, committee))
                for name, value in actual.items():
                    witness = value["witness"]
                    if witness is None:
                        continue
                    ids = witness["voter_ids"]
                    level = witness["ell"]
                    self.assertGreaterEqual(len(ids) * profile.seats, level * len(profile.ballots))
                    common = set.intersection(*(set(profile.ballots[i]) for i in ids))
                    self.assertGreaterEqual(len(common), level)
                    if name in ["jr", "ejr"]:
                        self.assertLess(max(witness["voter_utilities"]), level)
                    else:
                        self.assertLess(len(witness["approved_winners_union"]), level)

    def test_majority_minority_demonstration(self):
        p = Profile(tuple([frozenset([0, 1, 2])] * 8 + [frozenset([3, 4, 5])] * 4), 6, 3)
        self.assertEqual(elect(p, "av"), (0, 1, 2))
        self.assertEqual(elect(p, "pav"), (0, 1, 3))
        self.assertFalse(check_axioms(p, elect(p, "av"))["jr"]["satisfied"])
        self.assertTrue(check_axioms(p, elect(p, "pav"))["ejr"]["satisfied"])

    def test_jr_does_not_imply_pjr(self):
        p = Profile(tuple([frozenset([0, 1, 2])] * 4 + [frozenset([3, 4, 5])] * 2), 6, 3)
        result = check_axioms(p, [0, 3, 4])
        self.assertTrue(result["jr"]["satisfied"])
        self.assertFalse(result["pjr"]["satisfied"])

    def test_pjr_does_not_imply_ejr(self):
        ballots = [{0, 1, 2}] * 2 + [{0, 1, 3}] * 2 + [{4}] * 2
        result = check_axioms(Profile(tuple(map(frozenset, ballots)), 5, 3), [2, 3, 4])
        self.assertTrue(result["pjr"]["satisfied"])
        self.assertFalse(result["ejr"]["satisfied"])

    def test_fractional_quota_and_empty_ballots(self):
        p = Profile(tuple(map(frozenset, [{0}, {0}, {1}, {1}, set()])), 3, 2)
        self.assertTrue(check_axioms(p, [1, 2])["jr"]["satisfied"])
        p = Profile(tuple(map(frozenset, [{0}, {0}, {0}, {1}, set()])), 3, 2)
        self.assertFalse(check_axioms(p, [1, 2])["jr"]["satisfied"])
        empty = Profile((frozenset(),) * 3, 4, 2)
        for rule in ["av", "seq_pav", "pav"]:
            self.assertEqual(elect(empty, rule), (0, 1))
            self.assertEqual(evaluate(empty, (0, 1))["mean_utility"], 0)

    def test_invalid_inputs_are_rejected(self):
        for ballots, m, k in [((), 2, 1), (({3},), 2, 1), (({0},), 2, 0), (({0},), 2, 3)]:
            with self.assertRaises(ValueError):
                Profile(ballots, m, k)
        p = Profile(({0},), 3, 2)
        for committee in [[0], [0, 0], [0, 3]]:
            with self.assertRaises(ValueError):
                check_axioms(p, committee)

    def test_exact_pav_satisfies_ejr_on_random_profiles(self):
        rng = random.Random(7)
        for _ in range(50):
            p = Profile(tuple(frozenset(c for c in range(6) if rng.random() < .4)
                              for _ in range(7)), 6, 3)
            self.assertTrue(check_axioms(p, elect(p, "pav"))["ejr"]["satisfied"])


if __name__ == "__main__":
    unittest.main()
