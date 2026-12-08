"""Sanity tests for the core contract."""
import unittest
from fractions import Fraction

from method.core import (Instance, as_fraction, constraint, max_justified_seats, meets_quota,
                         min_group_size, proportional_seats)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.instance = Instance(
            approvals=(frozenset({0, 1}), frozenset({0, 1}), frozenset({2}), frozenset()),
            num_candidates=3, k=2,
            voter_attributes={"district": ("a", "a", "b", None)},
            candidate_attributes={"party": ("x", "y", "x")},
        )

    def test_structure(self):
        inst = self.instance
        self.assertEqual((inst.n, inst.m), (4, 3))
        self.assertEqual(inst.approval_scores, (2, 2, 1))
        self.assertEqual(inst.supporters(2), frozenset({2}))
        self.assertEqual(inst.ballot_types,
                         ((frozenset({0, 1}), 2), (frozenset({2}), 1), (frozenset(), 1)))
        self.assertEqual(inst.ballot_type_voters, ((0, 1), (2,), (3,)))
        self.assertEqual(inst.voter_groups("district"), {"a": (0, 1), "b": (2,)})
        self.assertEqual(inst.candidate_groups("party"), {"x": (0, 2), "y": (1,)})
        self.assertEqual(inst.utilities((0, 2)), (1, 1, 1, 0))

    def test_committee_validation(self):
        inst = self.instance
        self.assertEqual(inst.committee([2, 0]), (0, 2))
        self.assertEqual(inst.committee([1]), (1,))
        for bad in ([0, 0], [5], [0, 1, 2]):
            with self.assertRaises(ValueError):
                inst.committee(bad)
        with self.assertRaises(ValueError):
            inst.committee([0], size=2)

    def test_round_trip_and_derivations(self):
        inst = self.instance
        self.assertEqual(Instance.from_dict(inst.to_dict()).to_dict(), inst.to_dict())
        self.assertEqual(inst.with_k(1).k, 1)
        self.assertEqual(inst.with_approvals([[0], [1], [2], []]).approval_scores, (1, 1, 1))
        extended = inst.with_attributes(voter={"sex": ("F", "M", "F", "M")})
        self.assertEqual(set(extended.voter_attributes), {"district", "sex"})
        with self.assertRaises(ValueError):
            Instance((frozenset({3}),), 3, 1)
        with self.assertRaises(ValueError):
            Instance((frozenset({0}),), 3, 4)

    def test_thresholds_are_exact(self):
        self.assertTrue(meets_quota(2, 1, 6, 3))
        self.assertFalse(meets_quota(1, 1, 6, 3))
        self.assertFalse(meets_quota(3, 2, 6, 3))
        self.assertTrue(meets_quota(4, 2, 6, 3))
        self.assertFalse(meets_quota(2, 1, 6, 3, strength=0.5))
        self.assertTrue(meets_quota(4, 1, 6, 3, strength=0.5))
        self.assertFalse(meets_quota(6, 1, 6, 3, strength=0))
        self.assertEqual(as_fraction(0.1), Fraction(1, 10))
        self.assertEqual(min_group_size(1, 7, 3), 3)
        self.assertEqual(min_group_size(2, 6, 3, strength=0.5), 8)
        self.assertIsNone(min_group_size(1, 6, 3, strength=0))
        self.assertEqual(max_justified_seats(5, 6, 3), 2)
        self.assertEqual(proportional_seats(5, 6, 3), 2)
        for size in range(0, 13):
            for ell in range(1, 5):
                self.assertEqual(meets_quota(size, ell, 12, 4), max_justified_seats(size, 12, 4) >= ell)
                self.assertEqual(meets_quota(size, ell, 12, 4), size >= min_group_size(ell, 12, 4))

    def test_constraint_names_are_canonical(self):
        self.assertEqual(constraint("EJR_plus").name, "ejr+")
        self.assertEqual(constraint("jr", strength=0.5).params, {"strength": 0.5})


if __name__ == "__main__":
    unittest.main()
