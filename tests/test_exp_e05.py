"""Check completion measurements and exact loss accounting against all committees."""
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from method.core import InfeasibleError, Instance, TooLargeError, UndecidedError, meets_quota
from synthetic_exp.experiments import e05_completion as exp


def _fraction(row, name):
    return Fraction(int(row[f"{name}_num"]), int(row[f"{name}_den"]))


def _read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _reference(instance, committee):
    u = [len(b.intersection(committee)) for b in instance.approvals]
    verdicts = {"jr": True, "ejr+": True}
    for c in set(range(instance.m)).difference(committee):
        for ell in range(1, instance.k + 1):
            underserved = sum(c in b and value < ell for b, value in zip(instance.approvals, u))
            if meets_quota(underserved, ell, instance.n, instance.k):
                verdicts["ejr+"] = False
                if ell == 1:
                    verdicts["jr"] = False
    return {"sw": sum(u), "cov": sum(v > 0 for v in u), **verdicts}


def _task(instance):
    return dict(n=instance.n, m=instance.m, k=instance.k, model="impartial_culture",
                model_params={"p": .2}, seed=19, replicate=0, bases=exp.BASES,
                completions=exp.COMPLETIONS, defaults=exp.DEFAULTS)


class CompletionTest(unittest.TestCase):
    def test_polarized_draws_against_all_committees(self):
        import numpy as np

        n, m, k = 12, 6, 3
        weights = (.5, .3, .2)
        for noise, seed in ((.05, 505000), (.15, 506000)):
            # Two candidates per party. Draw each voter and each flipped approval independently.
            rng = np.random.default_rng(seed)
            voters = rng.choice(3, size=n, p=weights)
            approvals = []
            for party in voters:
                approvals.append([c for c in range(m) if (c // 2 == party) != (rng.random() < noise)])
            profile = Instance(approvals, m, k)
            committees = {w: _reference(profile, w) for w in combinations(range(m), k)}
            task = {**_task(profile), "model": "party_list_skewed", "seed": seed,
                    "model_params": {"parties": 3, "weights": weights, "noise": noise}}
            rows = exp.trial(task)
            self.assertEqual(len(rows), 3 * (6 + 2))
            for row in rows:
                with self.subTest(noise=noise, kind=row["kind"], base=row["base"], completion=row["completion"]):
                    self.assertEqual((row["model"], row["model_group"], row["noise"], row["status"]),
                                     ("party_list_skewed", "polarized", noise, "ok"))
                    committee = tuple(json.loads(row["committee"]))
                    observed = committees[committee]
                    self.assertTrue(observed[row["axiom"]])
                    if row["kind"] == "completion":
                        for name in ("sw", "cov", "jr", "ejr+"):
                            self.assertEqual(row[name], observed[name])
                        continue
                    g = row["objective"]
                    first = set(json.loads(row["first_stage"]))
                    opt = max(scores[g] for scores in committees.values())
                    opt_x = max(scores[g] for scores in committees.values() if scores[row["axiom"]])
                    best = max(scores[g] for w, scores in committees.items() if first.issubset(w))
                    gaps = (opt - opt_x, opt_x - best, best - observed[g])
                    self.assertEqual([_fraction(row, name) for name in exp.LOSSES],
                                     [Fraction(d, opt) for d in gaps])

    def test_committee_enumeration(self):
        elections = (
            Instance(((0, 1, 2, 3), (0, 1, 2, 3), (4,), (5,)), 6, 4),
            Instance(((0, 1), (1, 3, 5), (1, 3), (3, 5), (0, 2, 3), (2, 4),
                      (0, 4), (2, 4), (3, 5), (1,), (4, 5)), 6, 3),
            Instance(((), (), ()), 3, 2),
        )
        for instance in elections:
            with patch.object(exp, "_instance", return_value=instance):
                rows = exp.trial(_task(instance))
            ref = {w: _reference(instance, w) for w in combinations(range(instance.m), instance.k)}
            self.assertEqual(len(rows), 24)
            for row in rows:
                with self.subTest(n=instance.n, base=row["base"], rule=row["completion"], kind=row["kind"]):
                    self.assertEqual(row["status"], "ok")
                    w0, w = set(json.loads(row["first_stage"])), tuple(json.loads(row["committee"]))
                    self.assertTrue(w0.issubset(w))
                    self.assertEqual(row["first_stage_size"], len(w0))
                    self.assertEqual(row["first_stage_satisfies"], _reference(instance, w0)[row["axiom"]])
                    self.assertEqual(_fraction(row, "x"), Fraction(len(w0), instance.k))
                    actual = ref[w]
                    if row["kind"] == "completion":
                        for name in ("jr", "ejr+"):
                            self.assertEqual(row[name], actual[name])
                        self.assertTrue(actual[row["axiom"]])
                        for g in ("sw", "cov"):
                            opt = max(r[g] for r in ref.values())
                            self.assertEqual((row[g], row[f"opt_{g}"]), (actual[g], opt))
                            self.assertEqual(_fraction(row, f"{g}_share"), Fraction(actual[g], opt) if opt else 1)
                        if row["completion"] in ("av", "cc"):
                            g = "sw" if row["completion"] == "av" else "cov"
                            self.assertEqual(actual[g], max(r[g] for v, r in ref.items() if w0.issubset(v)))
                    else:
                        g = row["objective"]
                        opt = max(r[g] for r in ref.values())
                        opt_x = max(r[g] for r in ref.values() if r[row["axiom"]])
                        best = max(r[g] for v, r in ref.items() if w0.issubset(v))
                        self.assertEqual((row["opt"], row["opt_x"], row["best_completion"], row["achieved"]),
                                         (opt, opt_x, best, actual[g]))
                        gaps = (opt - opt_x, opt_x - best, best - actual[g])
                        self.assertEqual([_fraction(row, name) for name in exp.LOSSES],
                                         [Fraction(d, opt) if opt else 0 for d in gaps])
            if instance.n == 4:
                self.assertTrue(all(_fraction(r, "price_loss") == Fraction(1, 4) for r in rows
                                    if r["kind"] == "loss" and r["objective"] == "sw"))

    def test_constrained_optimum_failures_stay_local(self):
        instance = Instance(((0,), (1, 2), (2,)), 3, 2)
        original = exp._optimum
        for error, status in ((TooLargeError, "too_large"), (UndecidedError, "undecided"),
                              (InfeasibleError, "infeasible")):
            def solve(instance, objective, constraints=()):
                if constraints and constraints[0].name == "ejr+" and objective == "cov":
                    raise error()
                return original(instance, objective, constraints)

            with self.subTest(status=status), patch.object(exp, "_instance", return_value=instance), \
                    patch.object(exp, "_optimum", side_effect=solve):
                rows = exp.trial(_task(instance))
                failures = [(r["base"], r.get("objective"), r["status"]) for r in rows if r["status"] != "ok"]
                self.assertEqual(failures, [("gjcr", "cov", status), ("mes", "cov", status)])

    def test_loss_axis_includes_both_objectives_intervals(self):
        import matplotlib.pyplot as plt
        import pandas as pd

        rows = []
        for group, scale in (("unstructured", .01), ("polarized", .1)):
            for objective, piece in (("sw", scale / 10), ("cov", scale)):
                for base in exp.BASES:
                    for name in (*exp.LOSSES, "total_loss"):
                        value = 3 * piece if name == "total_loss" else piece
                        rows.append(dict(model_group=group, objective=objective, base=base,
                                         metric=name, mean=value, ci_low=value - piece / 2, ci_high=value + piece / 2))
        fig = exp._plot_losses(pd.DataFrame(rows), list(exp.MODEL_GROUPS))
        try:
            self.assertEqual(len(fig.axes), 4)
            for index, group in enumerate(exp.MODEL_GROUPS):
                top, bottom = fig.axes[index], fig.axes[index + 2]
                self.assertEqual(top.get_ylim(), bottom.get_ylim())
                self.assertGreaterEqual(top.get_ylim()[1], max(r["ci_high"] for r in rows if r["model_group"] == group))
            self.assertLess(fig.axes[0].get_ylim()[1], fig.axes[1].get_ylim()[1])
        finally:
            plt.close(fig)

    def test_quick(self):
        import matplotlib.image as mpimg

        with TemporaryDirectory() as directory:
            out = exp.run("quick", Path(directory), workers=1)
            paths = exp.plot(out)
            self.assertEqual({p.name for p in paths}, {f"e05_{slug}.{ext}" for slug in
                             ("loss_decomposition", "coverage_vs_first_stage", "completions")
                             for ext in ("png", "pdf")})
            for path in paths:
                self.assertGreater(path.stat().st_size, 1000)
                if path.suffix == ".png":
                    self.assertGreater(mpimg.imread(path).std(), .05)
            with self.assertRaises(FileExistsError):
                exp.run("quick", out, workers=1)
            raw, summary = _read(out / "trials.csv"), _read(out / "summary.csv")
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(set(manifest["seeds"])), 18)
            self.assertEqual(manifest["params"]["cells"][-1],
                             ["party_list_skewed", {"parties": 3, "weights": [.5, .3, .2], "noise": .05}])
            self.assertEqual(tuple(exp.PRESETS["paper"]["polarized_noise"]), (.05, .15))
            self.assertIn("synthetic_exp/generators/random_models.py", manifest["sources"])
            self.assertIn("method/rules/completion.py", manifest["sources"])
            self.assertTrue({"kind", "model_group", "noise", "first_stage_size", "x", "sw_share", "cov_share", "jr", "ejr+",
                             "opt", "opt_x", "best_completion", *exp.LOSSES} <= raw[0].keys())
            self.assertTrue({"count", "mean", "std", "min", "max", "ci_low", "ci_high", "status"} <= summary[0].keys())
            self.assertEqual(sum(r["kind"] == "completion" for r in raw), 18*3*6)
            self.assertEqual(sum(r["kind"] == "loss" for r in raw), 18*3*2)
            new = [r for r in raw if r["model"] == "party_list_skewed"]
            self.assertEqual({(int(r["seed"]), r["model_group"], float(r["noise"])) for r in new},
                             {(505000 + rep, "polarized", .05) for rep in range(3)})
            for r in raw:
                with self.subTest(seed=r["seed"], base=r["base"], rule=r["completion"], kind=r["kind"]):
                    self.assertEqual(r["status"], "ok")
                    k, j = int(r["k"]), int(r["first_stage_size"])
                    if r["kind"] == "loss":
                        values = [_fraction(r, name) for name in exp.LOSSES]
                        self.assertGreaterEqual(min(values), 0)
                        total = 1 - Fraction(int(r["achieved"]), int(r["opt"]))
                        self.assertEqual(sum(values), total)
                        self.assertEqual(sum(values), _fraction(r, "total_loss"))
                        if r["objective"] == "sw":
                            self.assertEqual(values[-1], 0)
                        continue
                    self.assertEqual(r[r["axiom"]], "1")
                    self.assertEqual(r["first_stage_satisfies"], "1")
                    self.assertTrue(set(json.loads(r["first_stage"])).issubset(json.loads(r["committee"])))
                    self.assertEqual(_fraction(r, "x"), Fraction(j, k))
                    if r["completion"] == "cc":
                        cov, opt = int(r["cov"]), int(r["opt_cov"])
                        self.assertGreaterEqual(cov*k*k, opt*(k*k - j*k + j*j))
                        self.assertGreaterEqual(4*cov, 3*opt)
                        self.assertEqual(_fraction(r, "coverage_bound"), Fraction(k*k-j*k+j*j, k*k))
                    if r["completion"] == "av" and r["base"] in ("gjcr", "mes"):
                        d = 1 if r["base"] == "gjcr" else 2
                        share = _fraction(r, "sw_share")
                        self.assertGreaterEqual((k*share + d)**2, 4*k)
            for r in summary:
                self.assertEqual(r["status"], "ok")
                if r["aggregation"] in ("cell", "pooled"):
                    self.assertEqual(int(r["count"]), 3 if r["aggregation"] == "cell" else 18)
            group_loss = [r for r in summary if r["kind"] == "loss" and r["aggregation"] == "model_group"]
            self.assertEqual(len(group_loss), 2 * 3 * 2 * 5)
            for stat in group_loss:
                group, base, objective, metric = (stat[k] for k in ("model_group", "base", "objective", "metric"))
                sample = [float(_fraction(r, metric)) for r in raw if r["kind"] == "loss" and
                          (r["model_group"], r["base"], r["objective"]) == (group, base, objective)]
                self.assertEqual(int(stat["count"]), len(sample))
                self.assertEqual(len(sample), 15 if group == "unstructured" else 3)
                self.assertAlmostEqual(float(stat["mean"]), mean(sample))
                self.assertAlmostEqual(float(stat["std"]), stdev(sample))
                # Two-sided 95% Student t critical values for 14 and 2 degrees of freedom.
                critical = 2.1447866879169 if len(sample) == 15 else 4.3026527296961
                half = critical * stdev(sample) / len(sample)**.5
                self.assertAlmostEqual(float(stat["ci_low"]), max(0, mean(sample) - half))
                self.assertAlmostEqual(float(stat["ci_high"]), min(1, mean(sample) + half))
            stat = next(r for r in summary if (r["aggregation"], r["metric"], r["base"], r["objective"]) ==
                        ("pooled", "total_loss", "mes", "cov"))
            sample = [float(r["total_loss"]) for r in raw if r["base"] == "mes" and r["objective"] == "cov"]
            self.assertAlmostEqual(float(stat["mean"]), mean(sample))
            self.assertAlmostEqual(float(stat["std"]), stdev(sample))
            self.assertLessEqual(float(stat["ci_low"]), mean(sample))
            self.assertGreaterEqual(float(stat["ci_high"]), mean(sample))
            self.assertTrue(all(v["failed"] == 0 for v in manifest["extra"]["checks"].values()))


if __name__ == "__main__":
    unittest.main()
