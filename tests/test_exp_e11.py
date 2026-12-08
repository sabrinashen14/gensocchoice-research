"""Independent committee and voter-coalition enumeration for the extremal search."""
import csv
import json
import math
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from method.core.thresholds import proportional_seats
from synthetic_exp.experiments import e11_extremal_search as experiment


AXIOMS = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")


def _subsets(size, count):
    return [sum(1 << i for i in s) for s in combinations(range(size), count)]


def _committee(mask, m):
    return tuple(c for c in range(m) if (1 << c) & mask)


def _reference(data, name, quotas=None):
    """Check the definitions by enumerating coalitions and candidate portfolios."""
    ballots = [sum(1 << c for c in a) for a in data["approvals"]]
    n, m, k = len(ballots), data["num_candidates"], data["k"]
    checks = ("exo", "jr") if name == "exo+jr" else (name,)
    committees = _subsets(m, k)
    portfolios = [_subsets(m, q) for q in range(k + 1)]
    groups = []
    if "exo" in checks:
        labels = data["voter_attributes"]["group"]
        for label in set(labels) - {None}:
            group = [a for a, v in zip(ballots, labels) if v == label]
            seats = proportional_seats(len(group), n, k)
            threshold = max(sum((a & s).bit_count() for a in group) for s in portfolios[seats])
            groups.append((group, threshold))
    coalitions = []
    if any(a in AXIOMS for a in checks):
        for coalition in range(1, 1 << n):
            voters = [i for i in range(n) if (1 << i) & coalition]
            entitled = proportional_seats(len(voters), n, k)
            if not entitled:
                continue
            union, common = 0, (1 << m) - 1
            for i in voters:
                union |= ballots[i]
                common &= ballots[i]
            weak = 0
            if name in ("fpjr", "fjr"):
                weak = max(min((ballots[i] & s).bit_count() for i in voters)
                           for size in range(1, entitled + 1) for s in portfolios[size])
            coalitions.append((voters, entitled, union, common, weak))

    def holds(w, utilities):
        for group, threshold in groups:
            if sum((a & w).bit_count() for a in group) < threshold:
                return False
        if "div" in checks:
            labels = data["candidate_attributes"]["class"]
            counts = Counter(labels[c] for c in _committee(w, m))
            return all(lo <= counts[label] <= hi for label, (lo, hi) in quotas["class"].items())
        for voters, entitled, union, common, weak in coalitions:
            represented = (w & union).bit_count()
            best_voter = max(utilities[i] for i in voters)
            cohesive = min(entitled, common.bit_count())
            if "jr" in checks and cohesive and best_voter == 0:
                return False
            if name == "pjr" and represented < cohesive or name == "ejr" and best_voter < cohesive:
                return False
            if common & ~w:
                if name == "pjr+" and represented < entitled or name == "ejr+" and best_voter < entitled:
                    return False
            if name == "fpjr" and represented < weak or name == "fjr" and best_voter < weak:
                return False
        return True

    result = {}
    for w in committees:
        utility = [(w & a).bit_count() for a in ballots]
        result[_committee(w, m)] = (sum(utility), sum(u > 0 for u in utility), holds(w, utility))
    return result


def verify_witness(test, witness):
    """Verify a saved price or compatibility certificate from its serialized inputs."""
    test.assertEqual(witness["status"], "ok")
    if witness["kind"] == "compatibility":
        for box, result in ((witness["base_box"], witness["base_witness"]),
                            (witness["extended_box"], witness["witness"])):
            if result is None:
                continue
            data = result["instance"]
            test.assertTrue(all(x <= limit for x, limit in zip((result["n"], result["m"], result["k"]), box)))
            families = []
            for name in witness["pair"]:
                scores = _reference(data, name, result["quotas"])
                feasible = {w for w, (_, _, ok) in scores.items() if ok}
                test.assertTrue(feasible)
                test.assertEqual(tuple(result["individual_committees"][name]), min(feasible))
                families.append(feasible)
            test.assertFalse(families[0] & families[1])
            test.assertIsNone(result["joint_committee"])
        return
    data, name, obj = witness["instance"], witness["axiom"], witness["objective"]
    test.assertLessEqual(len(data["approvals"]), 8)
    test.assertLessEqual(data["num_candidates"], 7)
    rows = _reference(data, name)
    col = {"sw": 0, "cov": 1}[obj]
    values = []
    for prefix in ("unconstrained", "constrained"):
        eligible = {w: scores[col] for w, scores in rows.items() if prefix == "unconstrained" or scores[2]}
        maximum = max(eligible.values())
        test.assertEqual(witness[f"{prefix}_value"], maximum)
        test.assertEqual(tuple(witness[f"{prefix}_committee"]), min(w for w, v in eligible.items() if v == maximum))
        values.append(maximum)
    price = Fraction(*values) if values[1] else Fraction(1) if not values[0] else math.inf
    test.assertEqual(price, Fraction(witness["price_numerator"], witness["price_denominator"]))
    test.assertEqual(price, Fraction(witness["exact_price"]))
    k = data["k"]
    if name in AXIOMS and obj == "cov":
        test.assertLessEqual(price, Fraction(4, 3))
        if name == "jr":
            test.assertEqual(price, 1)
        elif k % 2 == 0:
            test.assertGreaterEqual(price, Fraction(4 * k - 2, 3 * k))
        else:
            test.assertGreaterEqual(price, Fraction(4 * k, 3 * k + 1))
    if name in AXIOMS and obj == "sw":
        if k == 4:
            test.assertGreaterEqual(price, Fraction(4, 3))
        if name not in ("fpjr", "fjr"):
            # Rationalizing the bound gives a second exact test independent of the search comparison.
            test.assertLessEqual(((4 * k - 1) * price - k)**2, 4 * k**3)


class ExtremalSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = experiment.run("quick", Path(cls.tmp.name), workers=1)
        cls.paths = experiment.plot(cls.out)
        with (cls.out / "trials.csv").open() as stream:
            cls.trials = list(csv.DictReader(stream))
        with (cls.out / "summary.csv").open() as stream:
            cls.summary = list(csv.DictReader(stream))
        cls.witnesses = json.loads((cls.out / "witnesses.json").read_text())

    def test_files_targets_and_statistics(self):
        self.assertEqual({p.name for p in self.paths}, {"e11_max_price_found.pdf", "e11_max_price_found.png"})
        for path in self.paths:
            self.assertGreater(path.stat().st_size, 1000)
            if path.suffix == ".png":
                with Image.open(path) as picture:
                    picture.verify()
        with self.assertRaises(FileExistsError):
            experiment.run("quick", self.out)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(len(manifest["seeds"]), len(self.trials))
        self.assertEqual(len(set(manifest["seeds"])), len(self.trials))
        self.assertIn("method/core/thresholds.py", manifest["sources"])
        expected = {f"{obj}/{ax}/k{k}" for k in (2, 3, 4) for obj in ("sw", "cov")
                    for ax in (*AXIOMS, "exo" if obj == "cov" else "exo+jr")}
        expected |= {f"compatibility/{a}/{b}" for a, b in
                     (("jr", "div"), ("exo", "div"), ("exo", "jr"), ("exo", "ejr+"))}
        self.assertEqual(set(self.witnesses), expected)
        self.assertEqual(len(self.summary), len(expected))
        by_target = defaultdict(list)
        for row in self.trials:
            by_target[row["target"]].append(row)
        for row in self.summary:
            self.assertEqual(row["status"], "ok")
            if row["kind"] != "price":
                continue
            raw = by_target[row["target"]]
            values = [Fraction(int(r["price_numerator"]), int(r["price_denominator"])) for r in raw if r["status"] == "ok"]
            self.assertEqual(len(values), int(row["count"]))
            self.assertEqual(max(values), Fraction(int(row["price_numerator"]), int(row["price_denominator"])))
            self.assertAlmostEqual(float(row["mean"]), float(sum(values) / len(values)))
            self.assertAlmostEqual(float(row["max"]), float(max(values)))
            self.assertAlmostEqual(float(row["min"]), float(min(values)))
            self.assertLessEqual(float(row["ci_low"]), float(row["mean"]))
            self.assertGreaterEqual(float(row["ci_high"]), float(row["mean"]))
            self.assertGreaterEqual(float(row["std"]), 0)
            self.assertEqual(sum(int(r["evaluations"]) for r in raw), 100)
            for r in raw:
                self.assertEqual(sum(int(r[f"{s}_evaluations"]) for s in ("ok", "too_large", "undecided", "infeasible")),
                                 int(r["evaluations"]))
                if r["start_price"]:
                    self.assertGreaterEqual(max(values), Fraction(r["start_price"]))
            starts = {r["start"] for r in raw}
            k = int(row["k"])
            self.assertIn("random", starts)
            if k % 2 == 0:
                self.assertIn(f"elkind_coverage({k})", starts)
            if k == 4:
                self.assertIn("lackner_skowron(2)", starts)
            if row["axiom"] == "exo":
                self.assertIn("coverage_blocks", starts)
                self.assertGreaterEqual(max(values), {2: Fraction(7, 4), 3: Fraction(7, 3), 4: Fraction(8, 3)}[k])
            if row["axiom"] == "exo+jr":
                r = 8 // k
                self.assertGreaterEqual(max(values), Fraction(k * r, r + k - 1))
            for r in range(1, 9 // k + 1):
                if k * r <= 8 and k + (k - 1) * r <= 7:
                    self.assertIn(f"exo_single_attribute({k},{r})", starts)
                    if row["axiom"] == "exo+jr":
                        self.assertGreaterEqual(max(values), Fraction(k * r, r + k - 1))

    def test_every_witness(self):
        for target, witness in self.witnesses.items():
            with self.subTest(target=target):
                verify_witness(self, witness)

    def test_exhaustive_boxes_and_minimal_sizes(self):
        for key, witness in self.witnesses.items():
            if witness["kind"] != "compatibility":
                continue
            self.assertEqual(witness["base_box"], [4, 4, 2])
            self.assertEqual(witness["extended_box"], [5, 5, 3])
            found = witness["witness"]
            if witness["pair"][1] == "div":
                self.assertEqual((found["n"], found["m"], found["k"]), (1, 2, 1))
                self.assertEqual(witness["base_outcome"], "incompatible")
            else:
                self.assertEqual((found["n"], found["m"], found["k"]), (3, 4, 3))
                self.assertEqual(witness["base_outcome"], "none up to the bounds searched")
                self.assertIsNone(witness["base_witness"])

    def test_negative_compatibility_search_independently(self):
        # Enumerate columns (candidate supporter sets) and labeled voter attributes.
        # An EXO/EJR+ committee in every case also certifies EXO/JR compatibility.
        boxes = {(n, m, k) for n in range(1, 5) for m in range(1, 5) for k in range(1, min(2, m) + 1)}
        boxes.update((n, m, k) for n in range(1, 4) for m in range(1, 6) if (n, m) < (3, 4)
                     for k in range(1, min(3, m) + 1))
        for n, m, k in sorted(boxes):
            partitions = set()
            for labels in product(range(-1, n), repeat=n):
                groups = [sum(1 << i for i, v in enumerate(labels) if v == label) for label in set(labels) - {-1}]
                partitions.add(tuple(sorted(g for g in groups if proportional_seats(g.bit_count(), n, k))))
            active = set().union(*partitions)
            for supporters in combinations_with_replacement(range(1 << n), m):
                ballots = [[c for c in range(m) if supporters[c] & (1 << i)] for i in range(n)]
                scores = _reference(dict(approvals=ballots, num_candidates=m, k=k), "ejr+")
                fair = {w for w, (_, _, ok) in scores.items() if ok}
                by_group = {}
                for group in active:
                    utilities = [(s & group).bit_count() for s in supporters]
                    q = proportional_seats(group.bit_count(), n, k)
                    tau = max(sum(utilities[c] for c in s) for s in combinations(range(m), q))
                    by_group[group] = {w for w in fair if sum(utilities[c] for c in w) >= tau}
                for partition in partitions:
                    self.assertTrue(fair.intersection(*(by_group[g] for g in partition)),
                                    (n, m, k, ballots, partition))

    def test_seeded_restart_and_exact_boundary(self):
        task = next(t for t in experiment._tasks(experiment.PRESETS["quick"])
                    if t["axiom"] == "exo+jr" and t["start"] == "random")
        self.assertEqual(experiment.trial(task), experiment.trial(task))
        for k in (2, 3, 4):
            # Large denominators test the sign even when floats round to the same number.
            den = 10**25
            floor = (k * den + math.isqrt(4 * k**3 * den**2)) // (4 * k - 1)
            for num, expected in ((floor - 1, "below"), (floor + 1, "exceeded")):
                self.assertEqual(experiment._bound_columns("sw", "ejr+", k, Fraction(num, den))["bound_comparison"],
                                 expected)
        self.assertEqual(experiment._bound_columns("sw", "ejr+", 4, Fraction(4, 3))["bound_comparison"], "attained")


if __name__ == "__main__":
    unittest.main()
