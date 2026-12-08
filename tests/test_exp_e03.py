"""Check normalized tradeoffs and the complete example against direct enumeration."""
import csv
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from method.core import Instance, min_group_size
from synthetic_exp.experiments import e03_frontier as experiment
from synthetic_exp.generators.random_models import impartial_culture, party_list


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _fraction(row, name):
    return Fraction(int(row[name + "_num"]), int(row[name + "_den"]))


def _committees(instance):
    """Direct voter counts for every committee, including both exact axiom decisions."""
    thresholds = [min_group_size(ell, instance.n, instance.k) for ell in range(1, instance.k + 1)]
    supporters = [[i for i, b in enumerate(instance.approvals) if c in b] for c in range(instance.m)]
    for w in combinations(range(instance.m), instance.k):
        u = [len(ballot.intersection(w)) for ballot in instance.approvals]
        jr, plus = True, True
        for c in set(range(instance.m)).difference(w):
            counts = [0] * (instance.k + 1)
            for i in supporters[c]:
                counts[u[i]] += 1
            jr &= counts[0] < thresholds[0]
            plus &= all(sum(counts[:ell]) < threshold for ell, threshold in enumerate(thresholds, 1))
        yield w, (sum(u), sum(v > 0 for v in u)), jr, plus


def _frontier(points):
    representatives = {}
    for committee, pair in points.items():
        representatives.setdefault(pair, committee)
    return {p: w for p, w in representatives.items()
            if not any(q != p and q[0] >= p[0] and q[1] >= p[1] for q in representatives)}


class FrontierTest(unittest.TestCase):
    def test_zero_gap_and_unattainable_floors(self):
        instance = Instance(([0, 1], [0, 1], [2], [2]), 3, 2)
        task = dict(experiment._tasks("quick")[0], n=4, m=3, k=2, example=False)
        av = next(r for r in experiment._measure(instance, task) if r.get("rule") == "av")
        self.assertEqual((av["sw"], av["cov"], _fraction(av, "sw_gap"), av["on_frontier"]), (4, 2, 0, 0))
        instance = Instance(([0, 1],) * 4 + ([2], [3], [4], [5]), 6, 4)
        task.update(n=8, m=6, k=4)
        curves = {r["constraint"]: r for r in experiment._measure(instance, task)
                  if r["kind"] == "curve" and _fraction(r, "alpha") == 1}
        self.assertEqual(curves["ejr+"]["status"], "infeasible")
        self.assertNotIn("sw_share", curves["ejr+"])
        self.assertEqual(_fraction(curves["jr"], "sw_share"), _fraction(curves["none"], "sw_share"))

    def test_quick(self):
        with TemporaryDirectory() as temp:
            out = experiment.run("quick", Path(temp), workers=1)
            raw = _read(out / "trials.csv")
            summary = _read(out / "summary.csv")
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(set(manifest["seeds"])), 15)
            self.assertEqual(len(raw), 15 * (3 * 22 + 13))
            self.assertTrue({3_000_000, 3_001_000, 3_002_000, 3_003_000, 3_004_000} <= set(manifest["seeds"]))
            self.assertEqual({r["model"] for r in raw}, set(experiment.MODELS))
            self.assertEqual(manifest["experiment"], "e03")
            self.assertTrue({"kind", "model", "constraint", "rule", "alpha", "sw_share", "cov_share",
                             "sw_gap", "frontier_size", "satisfies_jr", "satisfies_ejr_plus",
                             "sw_gap_den", "sw_gap_num", "status"} <= raw[0].keys())
            self.assertTrue({"count", "sw_share_mean", "sw_share_std", "sw_share_ci_low", "sw_share_ci_high",
                             "sw_share_min", "sw_share_max", "n_infeasible", "status"} <= summary[0].keys())
            self.assertEqual({int(r["attempted"]) for r in summary}, {3})
            self.assertTrue(all(int(r["count"]) + int(r["n_infeasible"]) == 3 for r in summary))
            curves = defaultdict(dict)
            for r in raw:
                if r["kind"] == "curve":
                    a = _fraction(r, "alpha")
                    if r["status"] == "ok":
                        value = _fraction(r, "sw_share")
                        self.assertEqual(float(value), float(r["sw_share"]))
                    else:
                        self.assertEqual((r["constraint"], r["status"], r["sw_share"]), ("ejr+", "infeasible", ""))
                        value = None
                    curves[r["seed"], r["constraint"]][a] = value
                elif r["kind"] == "rule":
                    self.assertEqual(r["status"], "ok")
                    self.assertGreaterEqual(_fraction(r, "sw_gap"), 0)
                    for metric in ("sw_share", "cov_share", "sw_gap"):
                        self.assertEqual(float(_fraction(r, metric)), float(r[metric]))
                        self.assertLessEqual(_fraction(r, metric), 1)
                else:
                    self.assertGreaterEqual(int(r["frontier_size"]), 1)
                    self.assertEqual(r["status"], "ok")
            for seed, name in curves:
                curve, full = curves[seed, name], curves[seed, "none"]
                self.assertEqual(set(curve), set(Fraction(i, 20) for i in range(21)))
                previous = Fraction(1)
                for a, value in sorted(curve.items()):
                    if value is not None:
                        self.assertIsNotNone(previous)
                        self.assertLessEqual(value, previous)
                        self.assertLessEqual(value, full[a])
                    previous = value
                self.assertEqual(full[0], 1)
                self.assertEqual(curves[seed, "jr"][1], full[1])
            self._check_example(out, raw)
            self._check_cohesive(raw)
            with self.assertRaises(FileExistsError):
                experiment.run("quick", out, workers=1)
            paths = experiment.plot(out)
            self.assertEqual({p.name for p in paths},
                             {f"e03_{slug}.{ext}" for slug in ("tradeoff_curves", "rules", "frontier_example")
                              for ext in ("pdf", "png")})
            for path in paths:
                self.assertGreater(path.stat().st_size, 1000)
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        image.load()
                        self.assertGreater(image.width, 600)

    def _check_cohesive(self, raw):
        rows = [r for r in raw if r["model"] == "party_list_cohesive" and r["replicate"] == "0"]
        instance = party_list(60, 14, 5, parties=3, weights=(0.5, 0.3, 0.2), noise=0.02, seed=3_004_000)
        tables = {name: {} for name in ("none", "jr", "ejr+")}
        for w, scores, jr, ejr_plus in _committees(instance):
            for name, valid in (("none", True), ("jr", jr), ("ejr+", ejr_plus)):
                if valid:
                    tables[name][w] = scores
        maximum_sw = max(s for s, _ in tables["none"].values())
        maximum_cov = max(c for _, c in tables["none"].values())
        self.assertEqual({r["rule"] for r in rows if r["kind"] == "rule"}, set(experiment.RULES))
        for r in rows:
            if r["kind"] == "rule":
                w = tuple(json.loads(r["committee"]))
                self.assertEqual((int(r["sw"]), int(r["cov"])), tables["none"][w])
                self.assertEqual(int(r["satisfies_ejr_plus"]), int(w in tables["ejr+"]))
            elif r["kind"] == "frontier":
                self.assertEqual(int(r["frontier_size"]), len(_frontier(tables[r["constraint"]])))
            else:
                floor = maximum_cov * _fraction(r, "alpha")
                best = max((s for s, c in tables[r["constraint"]].values() if c >= floor), default=None)
                if best is None:
                    self.assertEqual(r["status"], "infeasible")
                else:
                    self.assertEqual(_fraction(r, "sw_share"), Fraction(best, maximum_sw))

    def _check_example(self, out, raw):
        points = _read(out / "example_points.csv")
        seed = points[0]["seed"]
        instance = impartial_culture(60, 14, 5, p=0.2, seed=int(seed))
        all_scores = {w: (pair, jr, plus) for w, pair, jr, plus in _committees(instance)}
        scores = {"none": {w: v[0] for w, v in all_scores.items()},
                  "jr": {w: v[0] for w, v in all_scores.items() if v[1]},
                  "ejr+": {w: v[0] for w, v in all_scores.items() if v[2]}}
        self.assertEqual(len(points), comb(14, 5))
        self.assertEqual({r["status"] for r in points}, {"ok"})
        self.assertEqual({tuple(json.loads(r["committee"])): (int(r["sw"]), int(r["cov"])) for r in points},
                         scores["none"])
        optimal_sw = max(s for s, _ in scores["none"].values())
        optimal_cov = max(c for _, c in scores["none"].values())
        frontiers = {name: _frontier(table) for name, table in scores.items()}
        saved = _read(out / "example_frontiers.csv")
        for name, expected in frontiers.items():
            self.assertEqual({(int(r["sw"]), int(r["cov"])): tuple(json.loads(r["committee"]))
                              for r in saved if r["constraint"] == name}, expected)
        for r in (r for r in raw if r["seed"] == seed):
            if r["kind"] == "frontier":
                self.assertEqual(int(r["frontier_size"]), len(frontiers[r["constraint"]]))
            elif r["kind"] == "curve":
                floor = _fraction(r, "alpha") * optimal_cov
                best = max((s for s, c in scores[r["constraint"]].values() if c >= floor), default=None)
                if best is None:
                    self.assertEqual(r["status"], "infeasible")
                else:
                    self.assertEqual(_fraction(r, "sw_share"), Fraction(best, optimal_sw))
            else:
                pair, jr, plus = all_scores[tuple(json.loads(r["committee"]))]
                s, c = pair
                best = max(w for w, coverage in scores["none"].values() if coverage >= c)
                self.assertEqual(_fraction(r, "sw_gap"), Fraction(best - s, optimal_sw))
                self.assertEqual(_fraction(r, "sw_share"), Fraction(s, optimal_sw))
                self.assertEqual(_fraction(r, "cov_share"), Fraction(c, optimal_cov))
                self.assertEqual(int(r["on_frontier"]), int(pair in frontiers["none"]))
                self.assertEqual((int(r["satisfies_jr"]), int(r["satisfies_ejr_plus"])), (jr, plus))


if __name__ == "__main__":
    unittest.main()
