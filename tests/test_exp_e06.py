"""Independent quick-preset checks and the polarized paper welfare-price curve."""
from collections import Counter
import csv
from fractions import Fraction
from functools import cache
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from method.core import Instance, min_group_size
from synthetic_exp.experiments import e06_relaxation as exp
from synthetic_exp.generators.random_models import euclidean, impartial_culture, party_list


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _ratio(row, name):
    return Fraction(int(row[name + "_num"]), int(row[name + "_den"]))


def _instance(model, seed, noise=None):
    if model == "party_list_skewed":
        return party_list(60, 14, 5, parties=3, weights=(0.5, 0.3, 0.2), noise=float(noise), seed=seed)
    if model == "party_list":
        return party_list(60, 14, 5, parties=4, noise=0.1, seed=seed)
    if model == "euclidean_2d":
        return euclidean(60, 14, 5, dim=2, radius=0.3, seed=seed)
    return impartial_culture(60, 14, 5, p=0.2, seed=seed)


class _Reference:
    """Rank all size-k committees and count explicit voter sets for feasibility."""

    def __init__(self, instance):
        self.instance = instance
        self.support = [frozenset(i for i, ballot in enumerate(instance.approvals) if c in ballot)
                        for c in range(instance.m)]
        self.scores = {}
        for w in combinations(range(instance.m), instance.k):
            groups = [self.support[c] for c in w]
            self.scores[w] = (sum(map(len, groups)), len(frozenset.union(*groups)))
        self.ranking = {obj: sorted(self.scores, key=lambda w: (-self.scores[w][j], w))
                        for j, obj in enumerate(("sw", "cov"))}

    @cache
    def degrees(self, w):
        inst = self.instance
        utilities = [len(b.intersection(w)) for b in inst.approvals]
        degrees = []
        for ell in range(1, inst.k + 1):
            counts = [sum(utilities[i] < ell for i in self.support[c]) for c in range(inst.m) if c not in w]
            degrees.append(Fraction(max(counts, default=0) * inst.k, ell * inst.n))
        return {"jr": degrees[0], "ejr+": max(degrees)}

    @cache
    def cohesive_groups(self, strength):
        inst = self.instance
        groups = []
        for ell in range(1, inst.k + 1):
            quota = min_group_size(ell, inst.n, inst.k, strength)
            if quota is None or quota > inst.n:
                break
            possible = [g for g in self.support if len(g) >= quota]
            for shared in combinations(possible, ell):
                voters = frozenset.intersection(*shared)
                if len(voters) >= quota:
                    groups.append((ell, quota, voters))
        return groups

    def holds(self, w, axiom, strength=1):
        if axiom in ("jr", "ejr+"):
            return strength * self.degrees(w)[axiom] < 1
        utilities = [len(b.intersection(w)) for b in self.instance.approvals]
        return all(sum(utilities[i] < ell for i in group) < quota
                   for ell, quota, group in self.cohesive_groups(strength))

    def price(self, objective, axiom, strength=1):
        ordered = self.ranking[objective]
        winner = next(w for w in ordered if self.holds(w, axiom, strength))
        j = 0 if objective == "sw" else 1
        best, constrained = self.scores[ordered[0]][j], self.scores[winner][j]
        return Fraction(best, constrained) if best else Fraction(1)


class RelaxationExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = exp.run("quick", Path(tmp.name), workers=1)
        cls.figures = exp.plot(cls.out)
        cls.raw = _read(cls.out / "trials.csv")
        cls.summary = _read(cls.out / "summary.csv")
        cls.refs = {int(r["seed"]): _Reference(_instance(r["model"], int(r["seed"]), r["noise"]))
                    for r in cls.raw if r["part"] == "A" and r["strength"] == "0.0"
                    and r["objective"] == "sw" and r["axiom"] == "jr"}

    def test_artifacts_and_summary(self):
        self.assertEqual(len(self.raw), 12 * (3 * 8 + 4) + 2 * 21 * 2)
        self.assertEqual(len(self.refs), 12)
        self.assertEqual({r["status"] for r in self.raw + self.summary}, {"ok"})
        self.assertTrue({"part", "metric", "noise", "count", "mean", "std", "min", "max", "ci_low", "ci_high",
                         "price_one_count", "price_one_share"} <= self.summary[0].keys())
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(len(set(manifest["seeds"])), 14)
        self.assertEqual(manifest["experiment"], "e06")
        self.assertIn("synthetic_exp/experiments/e06_relaxation.py", manifest["sources"])
        prices_by_config = [r for r in self.summary if r["part"] == "A"]
        self.assertEqual(len(prices_by_config), 6 * 3 * 2 * 3)
        for group in prices_by_config:
            models = ({"impartial_culture", "euclidean_2d", "party_list"} if group["model"] == "pooled"
                      else {group["model"]})
            prices = [_ratio(r, "price") for r in self.raw if r["part"] == "A" and r["model"] in models
                      and (not group["noise"] or group["noise"] == r["noise"])
                      and all(r[k] == group[k] for k in ("strength", "axiom", "objective"))]
            self.assertEqual(int(group["count"]), len(prices))
            self.assertAlmostEqual(float(group["mean"]), float(sum(prices) / len(prices)))
            self.assertAlmostEqual(float(group["max"]), float(max(prices)))
            self.assertEqual(int(group["price_one_count"]), prices.count(1))
            self.assertAlmostEqual(float(group["price_one_share"]), prices.count(1) / len(prices))
            self.assertLessEqual(float(group["ci_low"]), float(group["mean"]) + 1e-14)
            self.assertGreaterEqual(float(group["ci_high"]), float(group["mean"]) - 1e-14)
        skewed = [r for r in self.raw if r["model"] == "party_list_skewed"]
        self.assertEqual({r["noise"] for r in skewed}, {"0.05"})
        self.assertEqual(Counter(r["part"] for r in skewed), {"A": 54, "C": 18, "D": 12})
        slugs = ("price_vs_strength", "worst_case_steps", "rules_vs_strength", "accidental_strength")
        self.assertEqual(set(self.figures), {self.out / "figures" / f"e06_{slug}.{ext}"
                                             for slug in slugs for ext in ("png", "pdf")})
        for path in self.figures:
            if path.suffix == ".png":
                with Image.open(path) as image:
                    self.assertGreater(image.width, image.height)
                    image.verify()
            else:
                self.assertTrue(path.read_bytes().startswith(b"%PDF"))
        with self.assertRaises(FileExistsError):
            exp.run("quick", self.out, workers=1)

    def test_random_prices_and_plain_endpoints(self):
        curves = {}
        for row in self.raw:
            if row["part"] != "A":
                continue
            seed, axiom, objective = int(row["seed"]), row["axiom"], row["objective"]
            ref = self.refs[seed]
            s, value = _ratio(row, "strength"), _ratio(row, "price")
            expected = ref.price(objective, axiom) if s == 1 else ref.price(objective, axiom, s)
            self.assertEqual(value, expected, (seed, axiom, objective, s))
            self.assertEqual(int(row["price_is_one"]), expected == 1)
            curves.setdefault((seed, axiom, objective), {})[s] = value
        self.assertEqual(len(curves), 72)
        for curve in curves.values():
            self.assertEqual(set(curve), {0, Fraction(1, 2), 1})
            self.assertEqual(curve[0], 1)
            self.assertEqual([curve[s] for s in sorted(curve)], sorted(curve.values()))

    def test_polarized_paper_ejr_plus_binds(self):
        tasks = [t for t in exp._tasks("paper") if t["model"] == "party_list_skewed"]
        self.assertEqual(Counter(t["model_params"]["noise"] for t in tasks), {0.05: 60, 0.15: 60})
        self.assertEqual(len({t["seed"] for t in tasks}), 120)
        endpoints = []
        for task in tasks:
            seed, options = task["seed"], task["model_params"]
            self.assertEqual((task["n"], task["m"], task["k"]), (60, 14, 5))
            self.assertEqual((options["parties"], options["weights"]), (3, (0.5, 0.3, 0.2)))
            inst = _instance(task["model"], seed, options["noise"])
            prices = [_ratio(exp._price(inst, "sw", "ejr+", s), "price") for s in task["strengths"]]
            self.assertEqual(prices, sorted(prices), (seed, options["noise"]))
            self.assertEqual(prices[0], 1)
            endpoints.append(prices[-1])
        self.assertGreater(sum(endpoints) / len(endpoints), 1)

    def test_family_steps_include_each_boundary(self):
        for row in self.raw:
            if row["part"] != "B":
                continue
            s = _ratio(row, "strength")
            if row["model"] == "lackner_skowron":
                expected = Fraction(9, 5) if s == 1 else Fraction(1)
            elif row["axiom"] == "jr" or s < Fraction(1, 2):
                expected = Fraction(1)
            elif s < Fraction(3, 4):
                expected = Fraction(15, 14)
            else:
                expected = Fraction(5, 4) if s == 1 else Fraction(15, 13)
            self.assertEqual(_ratio(row, "price"), expected)
            self.assertEqual(_ratio(row, "expected_price"), expected)
            self.assertEqual(row["matches_theory"], "1")

    def test_first_stages_and_completions(self):
        for row in self.raw:
            if row["part"] != "C":
                continue
            ref, s = self.refs[int(row["seed"])], _ratio(row, "strength")
            partial, full = (tuple(json.loads(row[k])) for k in ("partial_committee", "committee"))
            self.assertTrue(set(partial) <= set(full))
            self.assertEqual(len(full), ref.instance.k)
            if not s:
                self.assertEqual(partial, ())
            self.assertEqual(_ratio(row, "first_stage_share"), Fraction(len(partial), ref.instance.k))
            for w in (partial, full):
                self.assertTrue(ref.holds(w, row["axiom"], s), (row["seed"], row["rule"], s, w))
            self.assertEqual((row["partial_satisfied"], row["satisfied"]), ("1", "1"))
            for j, (metric, obj) in enumerate((("welfare_share", "sw"), ("coverage_share", "cov"))):
                self.assertEqual(_ratio(row, metric),
                                 Fraction(ref.scores[full][j], ref.scores[ref.ranking[obj][0]][j]))

    def test_accidental_cutoff_and_cdf(self):
        values = {}
        for row in self.raw:
            if row["part"] != "D":
                continue
            ref, rule, axiom = self.refs[int(row["seed"])], row["rule"], row["axiom"]
            w = tuple(json.loads(row["committee"]))
            self.assertEqual(w, ref.ranking["sw" if rule == "av" else "cov"][0])
            degree = ref.degrees(w)[axiom]
            cutoff = 1 / degree if degree else float("inf")
            self.assertEqual(_ratio(row, "degree"), degree)
            self.assertEqual(_ratio(row, "critical_strength"), min(4, cutoff))
            self.assertEqual(int(row["infinite"]), degree == 0)
            self.assertEqual(int(row["capped"]), cutoff > 4)
            if degree:
                self.assertFalse(ref.holds(w, axiom, cutoff))
            model = "pooled" if row["model"] != "party_list_skewed" else row["model"]
            values.setdefault((model, rule, axiom), []).append(min(4, cutoff))
        for row in self.summary:
            if row["metric"] == "cutoff_cdf" and row["model"] in ("pooled", "party_list_skewed"):
                x = _ratio(row, "strength")
                cutoffs = values[(row["model"], row["rule"], row["axiom"])]
                self.assertAlmostEqual(float(row["mean"]), sum(v <= x for v in cutoffs) / len(cutoffs))

    def test_capping_flags_distinguish_infinity_and_exactly_four(self):
        for ballots, capped, infinite in (([(0,)] * 8, 1, 1),
                                          ([(0,)] * 7 + [(2,)], 0, 0),
                                          ([(0,)] * 9 + [(2,)], 1, 0)):
            ref = Instance(ballots, 3, 2)
            for axiom in ("jr", "ejr+"):
                row = exp._accidental(ref, (0, 1), axiom)
                self.assertEqual(_ratio(row, "critical_strength"), 4)
                self.assertEqual((row["capped"], row["infinite"]), (capped, infinite))


if __name__ == "__main__":
    unittest.main()
