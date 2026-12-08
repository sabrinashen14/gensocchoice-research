"""End-to-end checks and a small voter-coalition oracle for the guarantee matrix."""
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import unittest

from method.core import meets_quota, rule_info
from synthetic_exp.experiments import e12_guarantee_matrix as e12
from synthetic_exp.generators.random_models import party_list

POOLED = ("impartial_culture", "euclidean_2d", "party_list", "resampling")
COHESIVE = "party_list_cohesive"


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _coalition_verdicts(instance, committee):
    """Enumerate all coalitions and candidate witness sets directly from the definitions."""
    winners = set(committee)
    pool = range(instance.m)
    passed = dict.fromkeys(("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr"), True)
    for size in range(1, instance.n + 1):
        levels = [l for l in range(1, instance.k + 1) if meets_quota(size, l, instance.n, instance.k)]
        witnesses = [set(t) for h in levels for t in combinations(pool, h)]
        for ballots in combinations(instance.approvals, size):
            common = set.intersection(set(pool), *ballots)
            union = set.union(set(), *ballots)
            individual = max(len(winners & a) for a in ballots)
            collective = len(winners & union)
            for level in levels:
                if len(common) >= level:
                    passed["pjr"] &= collective >= level
                    passed["ejr"] &= individual >= level
                    if level == 1:
                        passed["jr"] &= individual >= 1
                if common - winners:
                    passed["pjr+"] &= collective >= level
                    passed["ejr+"] &= individual >= level
                if any(all(len(a & t) >= level for a in ballots) for t in witnesses):
                    passed["fpjr"] &= collective >= level
                    passed["fjr"] &= individual >= level
    return passed


class GuaranteeMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = e12.run("quick", Path(cls.temp.name), workers=1)
        cls.figures = e12.plot(cls.out)
        cls.trials = _read(cls.out / "trials.csv")
        cls.summary = _read(cls.out / "summary.csv")

    def test_outputs_design_and_provenance(self):
        from matplotlib.image import imread

        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual((manifest["experiment"], manifest["preset"]), ("e12", "quick"))
        self.assertEqual(len(set(manifest["seeds"])), 25)
        self.assertEqual(manifest["params"]["pooled_models"], list(POOLED))
        self.assertEqual(manifest["params"]["models"][COHESIVE],
                         {"parties": 3, "weights": [0.5, 0.3, 0.2], "noise": 0.02})
        self.assertIn("synthetic_exp/experiments/e12_guarantee_matrix.py", manifest["sources"])
        self.assertEqual(json.loads((self.out / "counterexamples.json").read_text()), [])
        self.assertEqual({p.name for p in self.figures}, {
            stem + ext for stem in ("e12_guarantee_matrix", "e12_guarantee_matrix_cohesive")
            for ext in (".pdf", ".png")})
        shapes = set()
        for p in self.figures:
            self.assertEqual(p.parent, self.out / "figures")
            self.assertGreater(p.stat().st_size, 1000)
            if p.suffix == ".png":
                pixels = imread(p)
                shapes.add(pixels.shape)
                self.assertGreater(pixels.shape[1], 1000)
                self.assertGreater(pixels.max() - pixels.min(), 0.5)
        self.assertEqual(len(shapes), 1)
        with self.assertRaises(FileExistsError):
            e12.run("quick", self.out)

        required = {"model", "rule", "metric", "axiom", "guaranteed", "status"}
        self.assertTrue(required.union({"seed", "committee", "satisfied", "score", "optimum",
                                        "numerator", "denominator", "value"}) <= self.trials[0].keys())
        self.assertTrue(required.union({"included_models", "instances", "count", "share_satisfied", "counterexamples",
                                        "mean", "std", "min", "max", "ci_low", "ci_high"}) <= self.summary[0].keys())
        self.assertEqual(len(self.trials), 25 * 15 * 9)
        self.assertEqual(len(self.summary), 6 * 15 * 9)
        self.assertEqual({r["status"] for r in self.trials}, {"ok"})
        self.assertEqual(len({(r["seed"], r["rule"], r["metric"], r["axiom"]) for r in self.trials}),
                         len(self.trials))
        for j, model in enumerate((*POOLED, COHESIVE)):
            rows = [r for r in self.trials if r["model"] == model]
            self.assertEqual({int(r["seed"]) for r in rows}, {12_000_000 + 10_000 * j + i for i in range(5)})
            self.assertTrue(all(int(r["rule_seed"]) == int(r["seed"]) + 1_000_000 for r in rows))
            self.assertEqual({(r["n"], r["m"], r["k"]) for r in rows},
                             {("30", "12" if model == COHESIVE else "9", "4")})

    def test_cohesive_party_list_inputs(self):
        for row in self.trials:
            if (row["model"], row["rule"], row["metric"]) != (COHESIVE, "av", "sw_share"):
                continue
            instance = party_list(30, 12, 4, parties=3, weights=(0.5, 0.3, 0.2), noise=0.02, seed=int(row["seed"]))
            approvals = [sum(c in a for a in instance.approvals) for c in range(12)]
            winners = sorted(range(12), key=lambda c: (-approvals[c], c))[:4]
            self.assertEqual(tuple(sorted(winners)), tuple(map(int, row["committee"].split())))
            self.assertEqual(int(row["score"]), sum(approvals[c] for c in winners))

    def test_registry_guarantees_and_implications(self):
        implications = (("ejr+", "ejr"), ("ejr", "pjr"), ("pjr", "jr"), ("ejr+", "pjr+"),
                        ("pjr+", "pjr"), ("fjr", "ejr"), ("fjr", "fpjr"), ("fpjr", "pjr"))
        for row in self.trials:
            if row["guaranteed"] == "True":
                self.assertEqual(row["satisfied"], "True", (row["seed"], row["rule"], row["axiom"]))
        counts = {}
        for row in self.summary:
            rule, axiom, model = row["rule"], row["axiom"], row["model"]
            self.assertEqual(tuple(row["included_models"].split(", ")), POOLED if model == "pooled" else (model,))
            self.assertEqual((row["n"], row["m"], row["k"]), ("30", "12" if model == COHESIVE else "9", "4"))
            count = int(row["count"])
            self.assertEqual(count, 20 if model == "pooled" else 5)
            self.assertEqual(count, int(row["instances"]))
            if not axiom:
                continue
            hits = int(row["satisfied_count"])
            counts[rule, model, axiom] = hits
            self.assertAlmostEqual(float(row["share_satisfied"]), hits / count)
            guaranteed = axiom in rule_info("gcr" if rule == "gcr+av" else rule).guarantees
            self.assertEqual(row["guaranteed"], str(guaranteed))
            if guaranteed:
                self.assertEqual((hits, int(row["counterexamples"])), (count, 0), (rule, model, axiom))
        for rule, model in {(r, m) for r, m, _ in counts}:
            for strong, weak in implications:
                self.assertLessEqual(counts[rule, model, strong], counts[rule, model, weak],
                                     (rule, model, strong, weak))
            if model == "pooled":
                for axiom in e12.AXIOMS:
                    self.assertEqual(counts[rule, model, axiom], sum(counts[rule, m, axiom] for m in POOLED))

    def test_means_and_intervals(self):
        for row in self.summary:
            low, mean, high = (float(row[key]) for key in ("ci_low", "mean", "ci_high"))
            self.assertTrue(0 <= low <= mean <= high <= 1)
            self.assertTrue(float(row["min"]) <= mean <= float(row["max"]))
            if row["model"] in ("pooled", COHESIVE) and row["metric"] != "satisfied":
                members = POOLED if row["model"] == "pooled" else (COHESIVE,)
                observations = [Fraction(int(r["score"]), int(r["optimum"])) for r in self.trials
                                if r["model"] in members and r["metric"] == row["metric"] and r["rule"] == row["rule"]]
                self.assertAlmostEqual(mean, fmean(observations))
            if row["rule"] == "av" and row["metric"] == "sw_share":
                self.assertEqual(float(row["min"]), 1.0)
            if row["rule"] == "cc" and row["metric"] == "cov_share":
                self.assertEqual(float(row["min"]), 1.0)

    def test_against_coalitions_and_enumerated_scores(self):
        task = dict(e12._tasks(1)[0], model="party_list", model_params={"parties": 2, "noise": 0},
                    n=6, m=5, k=3, seed=17)
        instance = party_list(6, 5, 3, parties=2, noise=0, seed=17)
        judgments = {}
        optima = {}
        for committee in combinations(range(instance.m), instance.k):
            utilities = [len(a.intersection(committee)) for a in instance.approvals]
            for g, score in (("sw_share", sum(utilities)), ("cov_share", sum(u > 0 for u in utilities))):
                optima[g] = max(optima.get(g, 0), score)
        for row in e12.trial(task):
            committee = tuple(map(int, row["committee"].split()))
            if committee not in judgments:
                judgments[committee] = _coalition_verdicts(instance, committee)
            axiom, metric = row["axiom"], row["metric"]
            if axiom:
                self.assertIs(row["satisfied"], judgments[committee][axiom], (committee, axiom))
            else:
                utilities = [len(a.intersection(committee)) for a in instance.approvals]
                score = sum(utilities) if metric == "sw_share" else sum(u > 0 for u in utilities)
                self.assertEqual((row["score"], row["optimum"]), (score, optima[metric]))
                self.assertEqual(Fraction(row["numerator"], row["denominator"]), Fraction(score, optima[metric]))
        self.assertTrue(any(not all(verdicts.values()) for verdicts in judgments.values()))

    def test_empty_profile_and_missing_values(self):
        task = dict(e12._tasks(1)[0], model_params={"p": 0}, rules=("av",))
        objectives = [r for r in e12.trial(task) if r["metric"] != "satisfied"]
        self.assertEqual([(r["score"], r["optimum"], r["value"]) for r in objectives],
                         [(0, 0, 1), (0, 0, 1)])
        raw = [dict(model="test", n=30, m=9, k=4, rule="av", metric="satisfied", axiom="fjr", guaranteed=False,
                    status=status, value=value) for status, value in
               (("ok", 0), ("undecided", None), ("too_large", None), ("infeasible", None))]
        for row in e12._summarize(raw):
            self.assertEqual((row["instances"], row["count"], row["mean"]), (4, 1, 0))
            self.assertEqual((row["undecided_count"], row["too_large_count"], row["infeasible_count"]), (1, 1, 1))
        for row in e12._summarize(raw[1:2]):
            self.assertEqual((row["count"], row["mean"], row["status"]), (0, None, "undecided"))


if __name__ == "__main__":
    unittest.main()
