"""Check the random-committee experiment against an exhaustive coalition oracle."""
import json
import random
import unittest
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory

from matplotlib.image import imread

from dataset.experiments import r1_axiom_likelihood as r1
from dataset.selection import load_selected
from method.core import Instance, min_group_size
from synthetic_exp.common import read_table


def check_files(test, out, paths, stems, experiment):
    test.assertEqual({path.name for path in paths}, {f"{s}.{ext}" for s in stems for ext in ("pdf", "png")})
    for path in paths:
        test.assertEqual(path.parent, out / "figures")
        if path.suffix == ".pdf":
            test.assertTrue(path.read_bytes().startswith(b"%PDF"))
        else:
            pixels = imread(path)
            test.assertGreater(min(pixels.shape[:2]), 100)
            test.assertGreater(float(pixels[:, :, :3].max() - pixels[:, :, :3].min()), 0.5)
    manifest = json.loads((out / "manifest.json").read_text())
    test.assertEqual((manifest["experiment"], manifest["preset"]), (experiment, "quick"))
    test.assertEqual(len(set(manifest["seeds"])), len(manifest["seeds"]))
    for key in ("synthetic_exp/common.py", "dataset/selection.py", "dataset/pabulib/loader.py"):
        test.assertIn(key, manifest["sources"])
    test.assertTrue(any(key.endswith(".pb") for key in manifest["sources"]))
    test.assertTrue((out / "trials.csv").is_file() and (out / "summary.csv").is_file())


def coalition_verdicts(instance, committee):
    winners = set(committee)
    thresholds = {ell: min_group_size(ell, instance.n, instance.k) for ell in range(1, instance.k + 1)}
    jr, plus = True, True
    for size in range(thresholds[1], instance.n + 1):
        for group in combinations(instance.approvals, size):
            if not frozenset.intersection(*group) - winners:
                continue
            highest = max(len(ballot & winners) for ballot in group)
            if highest == 0:
                jr = False
            if any(size >= quota and highest < ell for ell, quota in thresholds.items()):
                plus = False
    return jr, plus


class TestR1(unittest.TestCase):
    def test_uniform_draws_and_exact_verdicts(self):
        for seed in range(4):
            rng = random.Random(seed)
            ballots = tuple(frozenset(c for c in range(5) if rng.randrange(2)) for _ in range(6))
            instance = Instance(ballots, 5, 3)
            reference = random.Random(100 + seed)
            for committee, jr, plus in r1._sample_committees(instance, 30, 100 + seed):
                self.assertEqual(committee, tuple(sorted(reference.sample(range(5), 3))))
                self.assertEqual((jr, plus), coalition_verdicts(instance, committee), (seed, committee))

    def test_quick(self):
        with TemporaryDirectory() as tmp:
            out = r1.run("quick", Path(tmp), workers=1)
            check_files(self, out, r1.plot(out), {"r1_share_vs_k"}, "r1")
            trials = read_table(out / "trials.csv")
            summary = read_table(out / "summary.csv")
            self.assertEqual((len(trials), len(summary)), (9, 18))
            self.assertTrue({"instance", "m", "n", "k", "k_over_m", "samples", "share_jr",
                             "share_ejr_plus", "av_jr", "av_ejr_plus", "av_ejr_plus_degree",
                             "mes_phragmen_jr_degree", "mes_phragmen_ejr_plus_degree"} <= set(trials))
            self.assertTrue(trials.status.eq("ok").all())
            self.assertTrue(trials.samples.eq(30).all())
            self.assertTrue((trials.count_ejr_plus <= trials.count_jr).all())
            self.assertTrue(trials.mes_phragmen_jr.all() and trials.mes_phragmen_ejr_plus.all())
            for _, group in trials.groupby("instance"):
                m = int(group.m.iloc[0])
                self.assertEqual(set(group.k), {round(Fraction(m * j, 10)) for j in (2, 5, 8)})
            example = trials[trials["instance"] == "wysokie_okecie_2017"].sort_values("k").iloc[1]
            instance = load_selected(example["instance"], k=int(example.k))
            for prefix in ("av", "mes_phragmen"):
                committee = set(map(int, example[f"{prefix}_committee"].split()))
                levels = [[len(ballot & committee) for ballot in instance.approvals if c in ballot]
                          for c in range(instance.m) if c not in committee]
                jr = max(Fraction(s.count(0) * instance.k, instance.n) for s in levels)
                plus = max(Fraction(sum(u < ell for u in s) * instance.k, ell * instance.n)
                           for s in levels for ell in range(1, instance.k + 1))
                for tag, degree in (("jr", jr), ("ejr_plus", plus)):
                    self.assertEqual(example[f"{prefix}_{tag}_degree"], float(degree))
                    self.assertEqual(example[f"{prefix}_{tag}"], degree < 1)
            self.assertTrue(summary.status.eq("ok").all())
            for _, row in summary.iterrows():
                raw = trials[(trials["instance"] == row["instance"]) & (trials.k == row.k)].iloc[0]
                field = row.axiom.replace("+", "_plus")
                hits = int(raw[f"count_{field}"])
                values = [1] * hits + [0] * (30 - hits)
                self.assertEqual((row["count"], row["min"], row["max"]), (30, min(values), max(values)))
                self.assertAlmostEqual(row["std"], stdev(values))
                self.assertAlmostEqual(raw[f"share_{field}"], hits / 30)
                self.assertEqual(row["mean"], raw[f"share_{field}"])
                self.assertEqual((raw[f"share_{field}_ci_low"], raw[f"share_{field}_ci_high"]),
                                 (row.ci_low, row.ci_high))
                self.assertTrue(0 <= row.ci_low <= row["mean"] <= row.ci_high <= 1)
            with self.assertRaises(FileExistsError):
                r1.run("quick", out, workers=1)

    def test_boundary_intervals(self):
        high = 1 / (1 + 30 / 3.841458820694124)
        self.assertEqual(r1._wilson(0, 30)[0], 0)
        self.assertAlmostEqual(r1._wilson(0, 30)[1], high)
        self.assertAlmostEqual(r1._wilson(30, 30)[0], 1 - high)
        self.assertEqual(r1._wilson(30, 30)[1], 1)


if __name__ == "__main__":
    unittest.main()
