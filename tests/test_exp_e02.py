"""Independent exact prices, paired simulation checks and CSV/figure contracts."""
import csv
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from PIL import Image

from method.core import Instance, max_justified_seats, min_group_size
from synthetic_exp.experiments import e02_average_price as experiment
from synthetic_exp.generators.random_models import party_list


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _reference(instance):
    """Enumerate every voter coalition, candidate witness, and committee."""
    ballots = instance.approvals
    candidates = range(instance.m)
    groups = []
    for size in range(1, instance.n + 1):
        seats = max_justified_seats(size, instance.n, instance.k)
        if not seats:
            continue
        for voters in combinations(range(instance.n), size):
            approvals = [ballots[i] for i in voters]
            common = frozenset.intersection(*approvals)
            union = frozenset.union(*approvals)
            weak = max(min(len(b.intersection(t)) for b in approvals)
                       for h in range(1, seats + 1) for t in combinations(candidates, h))
            groups.append((voters, min(seats, len(common)), common, union, weak, seats))

    optima = defaultdict(int)
    for committee in combinations(candidates, instance.k):
        w = frozenset(committee)
        u = [len(w & b) for b in ballots]
        ok = dict.fromkeys(experiment.AXIOMS, True)
        for voters, cohesive, common, union, weak, seats in groups:
            individual = max(u[i] for i in voters)
            collective = len(w & union)
            ok["jr"] &= not cohesive or individual >= 1
            ok["ejr"] &= individual >= cohesive
            ok["pjr"] &= collective >= cohesive
            ok["ejr+"] &= not (common - w) or individual >= seats
            ok["pjr+"] &= not (common - w) or collective >= seats
            ok["fjr"] &= individual >= weak
            ok["fpjr"] &= collective >= weak
        for name in ("none", *(a for a, holds in ok.items() if holds)):
            for objective, value in (("sw", sum(u)), ("cov", sum(v > 0 for v in u))):
                optima[name, objective] = max(optima[name, objective], value)
    return optima


def _jr_welfare(instance):
    """Scan every committee and count each candidate's unrepresented supporters."""
    voters = range(instance.n)
    supporters = [sum(1 << i for i in voters if c in instance.approvals[i]) for c in range(instance.m)]
    needed = min_group_size(1, instance.n, instance.k)
    unrestricted = constrained = 0
    for committee in combinations(range(instance.m), instance.k):
        covered = 0
        welfare = 0
        for c in committee:
            covered |= supporters[c]
            welfare += supporters[c].bit_count()
        unrestricted = max(unrestricted, welfare)
        if all((group & ~covered).bit_count() < needed for group in supporters):
            constrained = max(constrained, welfare)
    return unrestricted, constrained


class AveragePriceTest(unittest.TestCase):
    def test_party_models_and_sweep_against_coalitions(self):
        cases = [t for t in experiment._tasks("quick") if t["replicate"] == 0
                 and (t["regime"] == "noise_sweep" or t["model"] == "party_list_cohesive")]
        self.assertEqual(len(cases), 5)
        for task in cases:
            cohesive = task["model"] == "party_list_cohesive"
            noise = 0.02 if cohesive else task["noise"]
            weights = (0.5, 0.3, 0.2) if cohesive or task["blocs"] == "50/30/20" else None
            params = dict(parties=3, weights=weights, noise=noise, seed=task["seed"])
            instance = party_list(8, 6, 3, **params)
            optima = _reference(instance)
            for r in experiment.trial(dict(task, n=8, m=6, k=3)):
                self.assertEqual(r["status"], "ok")
                self.assertEqual((r["optimal_score"], r["constrained_score"]),
                                 (optima["none", r["objective"]], optima[r["axiom"], r["objective"]]))
            actual = party_list(task["n"], task["m"], task["k"], **params)
            best, jr = _jr_welfare(actual)
            row, = experiment.trial(dict(task, objectives=("sw",), axioms=("jr",)))
            self.assertEqual((row["optimal_score"], row["constrained_score"]), (best, jr))
            self.assertEqual(Fraction(row["price_num"], row["price_den"]), Fraction(best, jr))
            self.assertGreaterEqual(Fraction(best, jr), 1)

    def test_curve_grouping_uses_paired_prices(self):
        data = pd.DataFrame([dict(axiom=a, seed=i, price_num=p, price_den=1, status="ok")
                             for a, prices in [("ejr", (1, 2)), ("pjr+", (2, 1)), ("fjr", (1, 2))]
                             for i, p in enumerate(prices)])
        self.assertEqual(experiment._equal_prices(data, ("ejr", "pjr+", "fjr")), [["ejr", "fjr"], ["pjr+"]])

    def test_intervals_skip_failed_attempts(self):
        frame = pd.DataFrame([dict(cell="a", status="ok", loss_percent=v) for v in (0, 5, 10, 5)]
                             + [dict(cell="a", status="too_large", loss_percent=80),
                                dict(cell="b", status="undecided", loss_percent=None)])
        cells = experiment._statistics(frame, ["cell"], {"loss_percent": (0, 100)}).set_index("cell")
        a, b = cells.loc["a"], cells.loc["b"]
        self.assertEqual((a["count"], a.attempted, a.n_too_large, a.loss_percent_mean), (4, 5, 1, 5))
        margin = 3.182446305 * stdev([0, 5, 10, 5]) / 2
        self.assertAlmostEqual(a.loss_percent_ci_high, 5 + margin)
        self.assertEqual(a.loss_percent_ci_low, 0)
        self.assertEqual((b["count"], b.attempted, b.status), (0, 1, "undecided"))
        self.assertTrue(pd.isna(b.loss_percent_mean))

    def test_coalition_reference(self):
        # The first profile sacrifices welfare and the second sacrifices coverage.
        profiles = [Instance(([0, 1, 2, 3],) * 2 + ([4], [5]), 6, 4),
                    Instance(([0, 1],) * 4 + ([2], [3], [4], [5]), 6, 4),
                    Instance(([], []), 3, 2)]
        for instance in profiles:
            optima = _reference(instance)
            task = dict(experiment._tasks("quick")[0], n=instance.n, m=instance.m, k=instance.k)
            rows = experiment._measure(instance, task)
            for row in rows:
                name, objective = row["axiom"], row["objective"]
                score = optima[name, objective]
                expected = Fraction(optima["none", objective], score) if score else Fraction(1)
                self.assertEqual(row["status"], "ok")
                self.assertEqual((row["optimal_score"], row["constrained_score"]),
                                 (optima["none", objective], score))
                self.assertEqual(Fraction(row["price_num"], row["price_den"]), expected)
                self.assertEqual(Fraction(row["loss_percent_num"], row["loss_percent_den"]),
                                 100 * (1 - 1 / expected))
                self.assertEqual(row["price_is_one"], int(expected == 1))
        self.assertEqual(_reference(profiles[0])["jr", "sw"], 6)
        self.assertEqual(_reference(profiles[1])["ejr+", "cov"], 6)

    def test_quick(self):
        with TemporaryDirectory() as temp:
            out = experiment.run("quick", Path(temp), workers=1)
            raw = _read(out / "trials.csv")
            summary = _read(out / "summary.csv")
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(set(manifest["seeds"])), 36)
            self.assertEqual(manifest["experiment"], "e02")
            self.assertEqual(len(raw), 36 * 7 * 2)
            self.assertEqual(len(summary), (2 * 6 + 4) * 7 * 2)
            self.assertEqual({r["status"] for r in raw}, {"ok"})
            self.assertEqual({r["regime"] for r in raw}, {"small", "noise_sweep"})
            self.assertEqual({r["model"] for r in raw if r["regime"] == "small"}, set(experiment.SMALL_MODELS))
            self.assertEqual({(r["blocs"], float(r["noise"])) for r in raw if r["regime"] == "noise_sweep"},
                             {(b, e) for b in ("equal", "50/30/20") for e in (0, 0.1)})
            self.assertTrue({2_040_000, 2_044_000, 2_045_000, 2_204_000, 2_214_000} <= set(manifest["seeds"]))
            self.assertTrue({"regime", "model", "k", "objective", "axiom", "price", "price_num", "price_den",
                             "loss_percent", "loss_percent_num", "loss_percent_den", "status"} <= raw[0].keys())
            implications = (("ejr+", "ejr"), ("ejr+", "pjr+"), ("ejr", "pjr"), ("pjr+", "pjr"),
                            ("pjr", "jr"), ("fjr", "ejr"), ("fjr", "fpjr"), ("fpjr", "pjr"))
            by_seed = defaultdict(dict)
            by_cell = defaultdict(list)

            def cell(r):
                return r["regime"], r["model"], r["axiom"], r["objective"], r["blocs"], float(r["noise"] or 0)

            for r in raw:
                price = Fraction(int(r["price_num"]), int(r["price_den"]))
                loss = Fraction(int(r["loss_percent_num"]), int(r["loss_percent_den"]))
                self.assertGreaterEqual(price, 1)
                self.assertEqual(float(price), float(r["price"]))
                self.assertEqual(loss, 100 * (1 - 1 / price))
                self.assertEqual(int(r["price_is_one"]), int(price == 1))
                if r["objective"] == "cov" and r["axiom"] == "jr":
                    self.assertEqual(price, 1)
                by_seed[r["seed"], r["objective"]][r["axiom"]] = price
                by_cell[cell(r)].append(float(loss))
                self.assertNotEqual(r["within_reference_bound"], "False")
            for prices in by_seed.values():
                for strong, weak in implications:
                    self.assertGreaterEqual(prices[strong], prices[weak])
            for r in summary:
                values = by_cell[cell(r)]
                n = 3 if r["regime"] == "noise_sweep" else 4
                self.assertEqual((int(r["count"]), int(r["attempted"])), (n, n))
                self.assertEqual(r["status"], "ok")
                self.assertAlmostEqual(float(r["loss_percent_mean"]), mean(values))
                self.assertAlmostEqual(float(r["loss_percent_std"]), stdev(values))
                self.assertEqual((float(r["loss_percent_min"]), float(r["loss_percent_max"])),
                                 (min(values), max(values)))
                radius = (4.30265273 if n == 3 else 3.182446305) * stdev(values) / sqrt(n)
                self.assertAlmostEqual(float(r["loss_percent_ci_low"]), max(0, mean(values) - radius))
                self.assertAlmostEqual(float(r["loss_percent_ci_high"]), min(100, mean(values) + radius))
                self.assertAlmostEqual(float(r["price_is_one_mean"]), values.count(0) / len(values))
                self.assertAlmostEqual(float(r["binding_share"]), sum(v > 0 for v in values) / n)
            with self.assertRaises(FileExistsError):
                experiment.run("quick", out, workers=1)
            paths = experiment.plot(out)
            self.assertEqual({p.name for p in paths},
                             {f"e02_{stem}.{ext}" for stem in ("loss_by_model", "loss_vs_k", "loss_vs_noise")
                              for ext in ("pdf", "png")})
            for path in paths:
                self.assertGreater(path.stat().st_size, 1000)
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        image.load()
                        self.assertGreater(image.width, 600)


if __name__ == "__main__":
    unittest.main()
