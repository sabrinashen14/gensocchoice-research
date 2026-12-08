"""Check noisy-election outcomes against the original voters' ballots."""
import csv
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from method.core import rule_info
from synthetic_exp.experiments import e09_noise as exp
from synthetic_exp.generators.perturb import flip_noise, truncate_ballots
from synthetic_exp.generators.random_models import euclidean, impartial_culture, party_list


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _ratio(row, name):
    return Fraction(int(row[name + "_num"]), int(row[name + "_den"]))


@cache
def _true(model, seed):
    if model == "party_list":
        return party_list(100, 14, 4, parties=4, noise=0.05, seed=seed)
    if model == "euclidean_2d":
        return euclidean(100, 14, 4, dim=2, radius=0.25, seed=seed)
    return impartial_culture(100, 14, 4, p=0.15, seed=seed)


def _approval_scores(instance):
    return [sum(c in ballot for ballot in instance.approvals) for c in range(instance.m)]


@cache
def _reference(instance, committee):
    scores = _approval_scores(instance)
    best = sum(sorted(scores, reverse=True)[:instance.k])
    utilities = [len(set(committee) & ballot) for ballot in instance.approvals]
    degrees = []
    for ell in range(1, instance.k + 1):
        deficient = [b for u, b in zip(utilities, instance.approvals) if u < ell]
        counts = [sum(c in b for b in deficient) for c in range(instance.m) if c not in committee]
        degrees.append(Fraction(max(counts, default=0) * instance.k, instance.n * ell))
    return {"sw_share": Fraction(sum(utilities), best) if best else Fraction(1),
            "coverage_fraction": Fraction(sum(u > 0 for u in utilities), instance.n),
            "jr_degree": degrees[0], "ejr_plus_degree": max(degrees)}


class NoiseExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = exp.run("quick", Path(tmp.name), workers=1)
        cls.figures = exp.plot(cls.out)
        cls.raw = _read(cls.out / "trials.csv")
        cls.summary = _read(cls.out / "summary.csv")

    def test_artifacts_and_paired_design(self):
        self.assertEqual(len(self.raw), 3 * 3 * 4 * 8)
        self.assertEqual({r["status"] for r in self.raw + self.summary}, {"ok"})
        groups = {}
        for row in self.raw:
            key = (row["seed"], row["perturbation"], row["eps"], row["max_length"])
            groups.setdefault(key, set()).add(row["rule"])
        self.assertEqual(len(groups), 9 * 4)
        self.assertTrue(all(rules == set(exp.RULES) for rules in groups.values()))
        self.assertTrue({"rule", "model", "perturbation", "eps", "max_length", "metric", "count",
                         "mean", "std", "min", "max", "ci_low", "ci_high"} <= self.summary[0].keys())
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["experiment"], "e09")
        seeds = {s["seed"]: s for s in manifest["seeds"]}
        self.assertEqual(len(seeds), 9)
        for r in self.raw:
            key = "flip_seed" if r["perturbation"] == "flip" else "truncation_seed"
            self.assertEqual(int(r["perturbation_seed"]), seeds[int(r["seed"])][key])
        self.assertIn("synthetic_exp/generators/perturb.py", manifest["sources"])
        slugs = ("noise_ejr_plus", "noise_degree", "noise_objectives", "truncation")
        self.assertEqual(set(self.figures), {self.out / "figures" / f"e09_{slug}.{ext}"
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

    def test_clean_committees_and_registry_guarantees(self):
        clean = [r for r in self.raw if (r["perturbation"] == "flip" and float(r["eps"]) == 0)
                 or r["max_length"] == "none"]
        self.assertEqual(len(clean), 9 * 8 * 2)
        guaranteed = {rule for rule in exp.RULES if "ejr+" in rule_info(rule).guarantees}
        self.assertTrue(guaranteed)
        for r in clean:
            self.assertEqual(r["committee"], r["clean_committee"])
            self.assertEqual(_ratio(r, "overlap"), 1)
            if r["rule"] == "av":
                self.assertEqual(_ratio(r, "sw_share"), 1)
            if r["rule"] in guaranteed:
                self.assertEqual(r["ejr_plus"], "1", (r["seed"], r["rule"], r["committee"]))

    def test_true_profile_metrics_and_av_on_observed_ballots(self):
        changed = False
        for row in self.raw:
            inst = _true(row["model"], int(row["seed"]))
            w = tuple(json.loads(row["committee"]))
            clean = tuple(json.loads(row["clean_committee"]))
            overlap = Fraction(len(set(clean) & set(w)), inst.k)
            self.assertEqual(_ratio(row, "overlap"), overlap)
            changed |= overlap < 1
            reference = _reference(inst, w)
            for name, expected in reference.items():
                self.assertEqual(_ratio(row, name), expected, (row["seed"], row["rule"], name))
                self.assertAlmostEqual(float(row[name]), float(expected))
            for name in ("jr", "ejr_plus"):
                self.assertEqual(int(row[name]), reference[name + "_degree"] < 1)
            if row["rule"] == "av":
                seed = int(row["perturbation_seed"])
                if row["perturbation"] == "flip":
                    observed = flip_noise(inst, eps=float(row["eps"]), seed=seed)
                else:
                    cap = inst.m if row["max_length"] == "none" else int(row["max_length"])
                    observed = truncate_ballots(inst, max_length=cap, seed=seed)
                support = _approval_scores(observed)
                expected = sorted(range(inst.m), key=lambda c: (-support[c], c))[:inst.k]
                self.assertEqual(w, tuple(sorted(expected)))
        self.assertTrue(changed)

    def test_summary_uses_independent_profiles(self):
        self.assertEqual(len(self.summary), 4 * 4 * 8 * len(exp.METRICS))
        for group in self.summary:
            values = [float(r[group["metric"]]) for r in self.raw
                      if all(r[k] == group[k] for k in ("rule", "perturbation", "max_length"))
                      and (not r["eps"] or float(r["eps"]) == float(group["eps"]))
                      and (group["model"] == "pooled" or group["model"] == r["model"])]
            self.assertEqual(int(group["count"]), len(values))
            for stat, fn in (("mean", mean), ("std", stdev), ("min", min), ("max", max)):
                self.assertAlmostEqual(float(group[stat]), fn(values))
            self.assertLessEqual(float(group["ci_low"]), mean(values) + 1e-13)
            self.assertGreaterEqual(float(group["ci_high"]), mean(values) - 1e-13)


if __name__ == "__main__":
    unittest.main()
