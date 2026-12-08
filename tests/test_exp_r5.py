"""Check the Warsaw attribute measurements from ballots, group counts and exact optima."""
import csv
import json
import math
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from functools import reduce
from itertools import combinations
from operator import or_
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset.experiments import r5_real_attributes as r5
from dataset.selection import load_selected
from method.core import Instance


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def group_counts(instance):
    groups = {}
    for attribute in r5.ATTRIBUTES:
        for value in set(instance.voter_attributes.get(attribute, ())) - {None}:
            ballots = [b for b, a in zip(instance.approvals, instance.voter_attributes[attribute]) if a == value]
            scores = Counter(c for ballot in ballots for c in ballot)
            q = len(ballots) * instance.k // instance.n
            groups[attribute, value] = (len(ballots), scores, q, sum(sorted(scores.values(), reverse=True)[:q]))
    return groups


def fraction(row, field):
    return Fraction(int(row[field + "_numerator"]), int(row[field + "_denominator"]))


class RealAttributes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = r5.run("quick", Path(cls.temp.name), workers=1)
        cls.files = r5.plot(cls.out)
        cls.rows = read_rows(cls.out / "trials.csv")
        cls.summary = read_rows(cls.out / "summary.csv")

    def test_outputs_and_configuration_statistics(self):
        stems = ("r5_exo_ratio_by_group", "r5_category_shares", "r5_div_price")
        self.assertEqual({p.name for p in self.files}, {s + ext for s in stems for ext in (".pdf", ".png")})
        self.assertTrue(all(p.stat().st_size > 1000 for p in self.files))
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(len(set(manifest["seeds"])), 2)
        self.assertIn("dataset/pabulib/loader.py", manifest["sources"])
        self.assertTrue(set(r5.TRIAL_COLUMNS).issubset(self.rows[0]))
        self.assertEqual({r["measure"] for r in self.rows}, set(r5.METRICS))
        self.assertEqual({r["status"] for r in self.rows}, {"ok"})
        exo_trials = {(r["instance"], r["attribute"]): r for r in self.rows if r["measure"] == "exo_price"}
        exo_summary = [r for r in self.summary if r["measure"] == "exo_price"]
        self.assertEqual(len(exo_summary), len(exo_trials))
        for row in exo_summary:
            source = exo_trials[row["instance"], row["attribute"]]
            self.assertEqual(fraction(row, "price"), fraction(source, "price"))
            self.assertEqual(float(row["price"]), float(source["price"]))
        summaries = [r for r in self.summary if r["scope"] == "across_instances"]
        self.assertEqual(len(summaries), 12)
        for row in summaries:
            matches = [r for r in self.rows if r["measure"] == "div_price" and
                       all(r[key] == row[key] for key in ("basis", "tightness", "objective"))]
            values = [float(r["loss_percent"]) for r in matches]
            self.assertEqual(int(row["count"]), len(values))
            self.assertEqual(len(values), 2)
            self.assertAlmostEqual(float(row["mean"]), sum(values) / len(values))
            self.assertEqual((float(row["min"]), float(row["max"])), (min(values), max(values)))
            sd = abs(values[0] - values[1]) / math.sqrt(2)
            self.assertAlmostEqual(float(row["std"]), sd)
            self.assertAlmostEqual(float(row["ci_low"]), max(0, sum(values)/2 - 12.706204736 * sd/math.sqrt(2)))
            self.assertAlmostEqual(float(row["ci_high"]), min(100, sum(values)/2 + 12.706204736 * sd/math.sqrt(2)))
        with self.assertRaises(FileExistsError):
            r5.run("quick", self.out)

    def test_group_measurements_and_exact_single_joint_prices(self):
        for name in r5.PRESETS["quick"]["instances"]:
            instance = load_selected(name)
            counts = group_counts(instance)
            panel = [r for r in self.rows if r["instance"] == name]
            minimums = defaultdict(list)
            for row in (r for r in panel if r["measure"] == "exo_group"):
                group = row["attribute"], row["group"]
                size, scores, q, tau = counts[group]
                winners = json.loads(row["committee"])
                self.assertEqual(len(winners), instance.k)
                total = sum(scores[c] for c in winners)
                self.assertEqual([int(row[c]) for c in ("size", "q_s", "tau_s", "group_utility")],
                                 [size, q, tau, total])
                ratio = Fraction(total, tau) if tau else Fraction(1)
                self.assertEqual(fraction(row, "ratio"), ratio)
                minimums[row["attribute"], row["rule"]].append(ratio)
            checks = [r for r in panel if r["measure"] == "exo_check"]
            self.assertEqual(len(checks), len(r5.RULES) * len({a for a, _ in counts}))
            for row in checks:
                degree = min(minimums[row["attribute"], row["rule"]])
                self.assertEqual(fraction(row, "degree"), degree)
                self.assertEqual(row["satisfied"] == "True", degree >= 1)
                if row["rule"] == "exo_greedy":
                    self.assertGreaterEqual(degree, 1)
            prices = {r["attribute"]: fraction(r, "price") for r in panel if r["measure"] == "exo_price"}
            self.assertTrue(all(p >= 1 and p <= prices["all"] for p in prices.values()))

    def test_category_shares_and_monotonicity(self):
        for name in r5.PRESETS["quick"]["instances"]:
            instance = load_selected(name)
            categories = [c if c is not None else "Uncategorized" for c in instance.candidate_attributes["primary_category"]]
            scores = Counter(c for ballot in instance.approvals for c in ballot)
            av = sorted(range(instance.m), key=lambda c: (-scores[c], c))[:instance.k]
            expected = {"pool": Counter(categories), "approvals": Counter(categories[c] for b in instance.approvals for c in b),
                        "av": Counter(categories[c] for c in av)}
            sums = Counter()
            sequences = defaultdict(dict)
            for row in (r for r in self.rows if r["instance"] == name):
                if row["measure"] == "category_share":
                    basis, label = row["basis"], row["category"]
                    share = Fraction(int(row["units"]), int(row["total_units"]))
                    self.assertEqual(share, Fraction(expected[basis][label], expected[basis].total()))
                    sums[basis] += share
                elif row["measure"] == "div_price":
                    sequences[row["basis"], row["objective"]][float(row["tightness"])] = fraction(row, "price")
            self.assertEqual(sums, {"pool": 1, "approvals": 1, "av": 1})
            for curve in sequences.values():
                ordered = [curve[t] for t in (0.5, 0.75, 1)]
                self.assertEqual(ordered, sorted(ordered))

    def test_wola_optima_against_all_committees(self):
        name = "wola_2018"
        instance = load_selected(name)
        counts = group_counts(instance)
        categories = instance.candidate_attributes["primary_category"]
        supports = [sum(1 << i for i, b in enumerate(instance.approvals) if c in b) for c in range(instance.m)]
        scores = [s.bit_count() for s in supports]
        pool = Counter(categories)
        approval = Counter()
        for label, score in zip(categories, scores):
            approval[label] += score
        committees = []
        for w in combinations(range(instance.m), instance.k):
            welfare = sum(scores[c] for c in w)
            coverage = reduce(or_, (supports[c] for c in w), 0).bit_count()
            failed = {a for (a, _), (_, s, _, tau) in counts.items() if sum(s[c] for c in w) < tau}
            committees.append((w, {"sw": welfare, "cov": coverage}, failed, Counter(categories[c] for c in w)))
        for row in (r for r in self.rows if r["instance"] == name):
            kind = row["measure"]
            if kind not in ("exo_price", "div_price", "div_feasible", "div_check"):
                continue
            if kind == "exo_price":
                attrs = set(json.loads(row["attributes"]))
                feasible = [scores_["sw"] for _, scores_, failed, _ in committees if not attrs & failed]
            else:
                b = pool if row["basis"] == "pool" else approval
                t = Fraction(row["tightness"])
                target = {c: Fraction(instance.k * b[c], b.total()) for c in pool}
                bounds = {c: [math.floor(t * v), min(pool[c], math.ceil(v + (1-t) * (instance.k-v)))]
                          for c, v in target.items()}
                if kind == "div_feasible":
                    self.assertEqual(json.loads(row["quota_bounds"]), bounds)
                    self.assertEqual(row["feasible"] == "True", any(all(lo <= freq[c] <= hi for c, (lo, hi)
                                     in bounds.items()) for _, _, _, freq in committees))
                    continue
                if kind == "div_check":
                    freq = Counter(categories[c] for c in json.loads(row["committee"]))
                    degree = sum(max(lo - freq[c], 0) + max(freq[c] - hi, 0) for c, (lo, hi) in bounds.items())
                    self.assertEqual(int(row["degree"]), degree)
                    self.assertEqual(row["satisfied"] == "True", degree == 0)
                    continue
                feasible = [s[row["objective"]] for _, s, _, freq in committees
                            if all(lo <= freq[c] <= hi for c, (lo, hi) in bounds.items())]
            optimum = max(s[row["objective"]] for _, s, _, _ in committees)
            self.assertEqual((int(row["optimum"]), int(row["constrained_optimum"])), (optimum, max(feasible)))
            self.assertEqual(fraction(row, "price"), Fraction(optimum, max(feasible)))

    def test_joint_infeasibility_and_missing_category(self):
        election = Instance(((0,), (0,), (1,), (1,), (2,), (2,)), 3, 2,
                            voter_attributes={"sex": ("a", "b", "b", "b", "a", "a"),
                                              "age_group": ("x", "x", "y", "y", "x", "y")},
                            candidate_attributes={"primary_category": ("sport", None, "health")})
        task = dict(attributes=r5.ATTRIBUTES, rules=r5.RULES, objectives=("sw", "cov"),
                    bases=r5.BASES, tightness=r5.TIGHTNESS)
        rows = list(r5._measure(election, task))
        prices = {r["attribute"]: r for r in rows if r["measure"] == "exo_price"}
        self.assertTrue(all(prices[a]["status"] == "ok" for a in ("sex", "age_group")))
        self.assertEqual((prices["all"]["status"], prices["all"]["price"]), ("infeasible", math.inf))
        self.assertIsNone(prices["all"]["loss_percent"])
        unavailable = next(r for r in r5._summary(rows) if r["measure"] == "exo_price" and r["attribute"] == "all")
        self.assertEqual((unavailable["count"], unavailable["mean"]), (0, None))
        missing = [r for r in rows if r["measure"] == "category_share" and r["category"] == "Uncategorized"]
        self.assertEqual({r["basis"]: r["share"] for r in missing}, {"pool": 1/3, "approvals": 1/3, "av": 1/2})


if __name__ == "__main__":
    unittest.main()
