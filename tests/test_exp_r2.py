"""Verify conditional inclusion, denominators, ranks and the uniform baseline."""
import math
import random
import unittest
from pathlib import Path
from statistics import correlation
from tempfile import TemporaryDirectory

import pandas as pd

from dataset.experiments import r2_prevalence as r2
from dataset.selection import load_selected
from method.core import min_group_size
from synthetic_exp.common import read_table
from tests.test_exp_r1 import check_files


def inclusion_counts(instance, samples, seed):
    """Straight voter-by-voter counts for both definitions, with no implication shortcut."""
    rng = random.Random(seed)
    hits = {tag: [0] * instance.m for tag in ("all", "jr", "ejr_plus")}
    totals = dict.fromkeys(hits, 0)
    quotas = {ell: min_group_size(ell, instance.n, instance.k) for ell in range(1, instance.k + 1)}
    for _ in range(samples):
        w = set(rng.sample(range(instance.m), instance.k))
        utilities = [len(ballot & w) for ballot in instance.approvals]
        levels = [[u for u, ballot in zip(utilities, instance.approvals) if c in ballot]
                  for c in range(instance.m) if c not in w]
        jr = all(support.count(0) < quotas[1] for support in levels)
        plus = all(sum(u < ell for u in support) < q for support in levels for ell, q in quotas.items())
        for tag, eligible in (("all", True), ("jr", jr), ("ejr_plus", plus)):
            if eligible:
                totals[tag] += 1
                for c in w:
                    hits[tag][c] += 1
    return hits, totals


def ranks(values):
    return [1 + sum(other < item for other in values) + (values.count(item) - 1) / 2 for item in values]


class TestR2(unittest.TestCase):
    def test_quick(self):
        with TemporaryDirectory() as tmp:
            out = r2.run("quick", Path(tmp), workers=1)
            check_files(self, out, r2.plot(out), {"r2_prevalence_vs_approval"}, "r2")
            raw = read_table(out / "trials.csv")
            summary = read_table(out / "summary.csv")
            corrs = read_table(out / "correlations.csv").set_index(["instance", "axiom"])
            self.assertEqual((raw["instance"].nunique(), len(summary), len(corrs)), (2, len(raw) * 3, 4))
            self.assertTrue({"approval_score", "approval_share", "prevalence_all", "prevalence_jr",
                             "prevalence_ejr_plus", "feasible_jr", "feasible_ejr_plus", "in_av",
                             "in_mes_phragmen", "sample_quality_ejr_plus", "status"} <= set(raw))
            self.assertTrue(raw.status.eq("ok").all() and summary.status.eq("ok").all())
            self.assertTrue(raw.samples.eq(60).all())
            for name, group in raw.groupby("instance", sort=False):
                instance = load_selected(name, k="half")
                by_candidate = group.sort_values("candidate")
                scores = [sum(c in ballot for ballot in instance.approvals) for c in range(instance.m)]
                av = sorted(range(instance.m), key=lambda c: (-scores[c], c))[:instance.k]
                self.assertEqual(by_candidate.approval_score.tolist(), scores)
                self.assertEqual(set(group.loc[group.in_av, "candidate"]), set(av))
                self.assertEqual(group.in_mes_phragmen.sum(), instance.k)
                self.assertEqual(by_candidate.approval_share.tolist(), [s / instance.n for s in scores])
                hits, totals = inclusion_counts(instance, 60, int(group.seed.iloc[0]))
                for tag, total in totals.items():
                    self.assertTrue(group[f"feasible_{tag}"].eq(total).all())
                    self.assertEqual(by_candidate[f"prevalence_{tag}_num"].tolist(), hits[tag])
                    self.assertEqual(sum(hits[tag]), instance.k * total)
                    quality = "insufficient" if total < 30 else "sufficient"
                    self.assertTrue(group[f"sample_quality_{tag}"].eq(quality).all())
                    prevalence = by_candidate[f"prevalence_{tag}"]
                    if total:
                        self.assertTrue(prevalence.between(0, 1).all())
                        self.assertAlmostEqual(prevalence.sum(), instance.k)
                    else:
                        self.assertTrue(prevalence.isna().all())
                    axiom = tag.replace("_plus", "+")
                    points = summary[(summary["instance"] == name) & (summary.axiom == axiom)]
                    self.assertEqual(points.sort_values("candidate").successes.tolist(), hits[tag])
                    self.assertTrue((points.ci_low <= points["mean"]).all() and
                                    (points["mean"] <= points.ci_high).all())
                    if tag != "all":
                        row = corrs.loc[(name, axiom)]
                        self.assertEqual((row.feasible_count, row.sample_quality), (total, quality))
                        if len(set(hits[tag])) > 1:
                            self.assertAlmostEqual(row.spearman_rho, correlation(ranks(scores), ranks(hits[tag])))
                # Simultaneous 99% Hoeffding bound for the unconditional inclusion shares.
                tolerance = math.sqrt(math.log(2 * instance.m / 0.01) / (2 * 60))
                self.assertLess((group.prevalence_all - instance.k / instance.m).abs().max(), tolerance)
            with self.assertRaises(FileExistsError):
                r2.run("quick", out, workers=1)

    def test_zero_denominator_is_insufficient(self):
        task = dict(instance="wysokie_okecie_2017", samples=1, seed=220000)
        instance = load_selected(task["instance"])
        _, totals = inclusion_counts(instance, task["samples"], task["seed"])
        self.assertEqual(totals["ejr_plus"], 0)
        for row in r2.trial(task):
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["sample_quality_ejr_plus"], "insufficient")
            self.assertEqual(row["prevalence_ejr_plus_den"], 0)
            self.assertTrue(pd.isna(row["prevalence_ejr_plus"]))


if __name__ == "__main__":
    unittest.main()
