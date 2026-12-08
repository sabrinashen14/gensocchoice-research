"""Independent reference elections and end-to-end checks for experiment e04."""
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
from method.rules.thiele import thiele
from synthetic_exp.experiments import e04_thiele_interpolation as exp


def _read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _reference(instance, committee):
    ballots, k, n = instance.approvals, instance.k, instance.n
    utilities = [len(ballot.intersection(committee)) for ballot in ballots]
    outside = set(range(instance.m)).difference(committee)
    jr = plus = True
    for size in range(1, n + 1):
        for group in combinations(range(n), size):
            shared = set.intersection(*(set(ballots[i]) for i in group))
            top = max(utilities[i] for i in group)
            if shared and not top and meets_quota(size, 1, n, k):
                jr = False
            if shared & outside:
                for ell in range(top + 1, k + 1):
                    if meets_quota(size, ell, n, k):
                        plus = False
    jr_degree = max(Fraction(k * sum(c in b and u == 0 for b, u in zip(ballots, utilities)), n)
                    for c in range(instance.m))
    plus_degree = max((Fraction(k * sum(c in b and u < ell for b, u in zip(ballots, utilities)), ell*n)
                       for c in outside for ell in range(1, k + 1)), default=Fraction(0))
    return utilities, jr, plus, jr_degree, plus_degree


class ThieleInterpolationTest(unittest.TestCase):
    def test_small_election_against_voter_enumeration(self):
        ballots = ((0, 2, 3), (1, 3), (0, 1, 2), (0, 2, 3), (0, 4), (2,), (4, 5), (), (4, 5))
        instance = Instance(ballots, 6, 3)
        task = dict(n=9, m=6, k=3, model="impartial_culture", model_params={"p": .4},
                    seed=7, replicate=0, exponents=("0", "0.5", "1", "inf"), variants=exp.VARIANTS)
        committees = list(combinations(range(instance.m), instance.k))
        k, n = instance.k, instance.n
        opt_sw = max(sum(len(b.intersection(w)) for b in instance.approvals) for w in committees)
        opt_cov = max(sum(not b.isdisjoint(w) for b in instance.approvals) for w in committees)
        with patch.object(exp, "_instance", return_value=instance):
            rows = exp.trial(task)
        self.assertEqual(len(rows), 8)
        for row in rows:
            with self.subTest(a=row["a"], variant=row["variant"]):
                a = row["a"]
                if a == "inf":
                    weights = (1, 0, 0)
                elif a == "0.5":
                    weights = tuple(Fraction(j**(-.5)).limit_denominator(10**9) for j in range(1, k+1))
                else:
                    weights = tuple(Fraction(1, j**int(a)) for j in range(1, k+1))

                def score(w):
                    return sum(sum(weights[:len(b.intersection(w))]) for b in instance.approvals)

                if row["variant"] == "exact":
                    expected = max(committees, key=score)
                    self.assertEqual(thiele(instance, weights=weights), expected)
                else:
                    chosen = []
                    for _ in range(k):
                        remaining = (c for c in range(instance.m) if c not in chosen)
                        chosen.append(max(remaining, key=lambda c: score([*chosen, c])))
                    expected = tuple(sorted(chosen))
                self.assertEqual(row["status"], "ok")
                self.assertEqual(tuple(json.loads(row["committee"])), expected)
                u, jr, plus, jd, ed = _reference(instance, expected)
                self.assertEqual((row["sw"], row["cov"]), (sum(u), n - u.count(0)))
                self.assertEqual((row["opt_sw"], row["opt_cov"]), (opt_sw, opt_cov))
                self.assertEqual((row["jr"], row["ejr+"]), (jr, plus))
                self.assertEqual((row["jr_degree"], row["ejr+_degree"]), (float(jd), float(ed)))
                self.assertEqual(row["zero_share"], u.count(0) / n)
                self.assertEqual(row["bottom10_mean"], min(u))  # Nine voters give a one-voter bottom decile.
                self.assertAlmostEqual(row["gini"], sum(abs(a-b) for a in u for b in u)/(2*n*sum(u)))

    def test_failure_of_one_exact_search_preserves_other_rows(self):
        task = dict(n=4, m=3, k=2, model="impartial_culture", model_params={"p": .2},
                    seed=11, replicate=0, exponents=("1",), variants=exp.VARIANTS)
        original = exp._optimum
        for error, status in ((TooLargeError, "too_large"), (UndecidedError, "undecided"),
                              (InfeasibleError, "infeasible")):
            def solve(instance, objective):
                if not isinstance(objective, str):
                    raise error()
                return original(instance, objective)

            with self.subTest(status=status), patch.object(exp, "_optimum", side_effect=solve):
                rows = exp.trial(task)
                self.assertEqual([r["status"] for r in rows], [status, "ok"])

    def test_quick(self):
        import matplotlib.image as mpimg

        with TemporaryDirectory() as directory:
            out = exp.run("quick", Path(directory), workers=1)
            paths = exp.plot(out)
            self.assertEqual({p.name for p in paths}, {f"e04_{slug}.{ext}" for slug in
                             ("thiele_interpolation", "exact_vs_sequential") for ext in ("pdf", "png")})
            for path in paths:
                self.assertGreater(path.stat().st_size, 1000)
                if path.suffix == ".png":
                    self.assertGreater(mpimg.imread(path).std(), .05)
            with self.assertRaises(FileExistsError):
                exp.run("quick", out, workers=1)
            raw, summary = _read(out / "trials.csv"), _read(out / "summary.csv")
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(raw), 4*3*3*2)
            self.assertEqual(len(set(manifest["seeds"])), 12)
            self.assertIn("synthetic_exp/generators/random_models.py", manifest["sources"])
            self.assertIn("method/optimize/brute.py", manifest["sources"])
            self.assertTrue(set(exp.METRICS).issubset(raw[0]))
            self.assertTrue({"count", "mean", "std", "min", "max", "ci_low", "ci_high", "status"} <= summary[0].keys())
            self.assertEqual(len(summary), 5*3*2*len(exp.METRICS))
            for row in raw:
                with self.subTest(seed=row["seed"], a=row["a"], variant=row["variant"]):
                    self.assertEqual(row["status"], "ok")
                    for name in ("sw", "cov"):
                        share = Fraction(int(row[f"{name}_share_num"]), int(row[f"{name}_share_den"]))
                        self.assertEqual(share, Fraction(int(row[name]), int(row[f"opt_{name}"])))
                    if row["a"] == "0":
                        self.assertEqual(int(row["sw"]), int(row["opt_sw"]))
                    if row["a"] == "inf" and row["variant"] == "exact":
                        self.assertEqual(int(row["cov"]), int(row["opt_cov"]))
                    if row["a"] == "1" and row["variant"] == "exact":
                        self.assertEqual(row["ejr+"], "1")
            for row in summary:
                self.assertEqual(row["status"], "ok")
                self.assertEqual(int(row["count"]), 12 if row["model"] == "pooled" else 3)
            stat = next(r for r in summary if (r["model"], r["variant"], r["a"], r["metric"]) ==
                        ("pooled", "exact", "inf", "sw_share"))
            sample = [float(r["sw_share"]) for r in raw if r["a"] == "inf" and r["variant"] == "exact"]
            self.assertAlmostEqual(float(stat["mean"]), mean(sample))
            self.assertAlmostEqual(float(stat["std"]), stdev(sample))
            self.assertEqual((float(stat["min"]), float(stat["max"])), (min(sample), max(sample)))
            self.assertLess(float(stat["ci_low"]), mean(sample))
            self.assertGreater(float(stat["ci_high"]), mean(sample))
            self.assertTrue(all(check["failed"] == 0 for check in manifest["extra"]["checks"].values()))


if __name__ == "__main__":
    unittest.main()
