"""Check the Warsaw price experiment against direct coalition and committee searches."""
import csv
import json
import unittest
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from dataset.experiments import r4_real_prices as r4
from dataset.selection import load_selected
from method.core import Instance, constraint


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def reference(instance, members):
    ballots = instance.approvals
    winners = set(members)
    units = [len(winners & b) for b in ballots]
    verdicts = dict.fromkeys(r4.AXIOMS, True)
    for size in range(1, instance.n + 1):
        for coalition in combinations(range(instance.n), size):
            approved = [set(ballots[i]) for i in coalition]
            common, represented = set.intersection(*approved), winners & set.union(*approved)
            top = max(units[i] for i in coalition)
            for ell in range(1, size * instance.k // instance.n + 1):
                if common - winners and top < ell:
                    verdicts["ejr+"] = False
                if len(common) >= ell:
                    if ell == 1 and top == 0:
                        verdicts["jr"] = False
                    if len(represented) < ell:
                        verdicts["pjr"] = False
                    if top < ell:
                        verdicts["ejr"] = False
    return dict(sw=sum(units), cov=sum(u > 0 for u in units)), verdicts


def reference_diagnostics(instance):
    ballots, n, k = instance.approvals, instance.n, instance.k
    candidates = range(instance.m)
    scores = [sum(c in b for b in ballots) for c in candidates]
    av = set(sorted(candidates, key=lambda c: (-scores[c], c))[:k])
    units = [len(b & av) for b in ballots]
    degrees = [max((Fraction(k * sum(c in b and u < ell for b, u in zip(ballots, units)), ell*n)
                    for c in candidates if c not in av), default=Fraction(0)) for ell in range(1, k + 1)]
    chosen = set()
    for ell in range(k, 0, -1):
        while len(chosen) < k:
            eligible = [b for b in ballots if len(b & chosen) < ell]
            counts = {c: sum(c in b for b in eligible) for c in candidates if c not in chosen}
            best = max(counts, key=lambda c: (counts[c], -c))
            if counts[best] * k < ell * n:
                break
            chosen.add(best)
    return degrees[0], max(degrees), len(chosen)


class RealPrices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = r4.run("quick", Path(cls.temp.name), workers=1)
        cls.files = r4.plot(cls.out)
        cls.rows = read_rows(cls.out / "trials.csv")

    def test_outputs_and_exact_price_order(self):
        stems = {"r4_av_degree_vs_k", "r4_price_at_half"}
        self.assertEqual({p.name for p in self.files}, {s + ext for s in stems for ext in (".pdf", ".png")})
        self.assertTrue(all(p.stat().st_size > 1000 for p in self.files))
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(len(set(manifest["seeds"])), 6)
        self.assertIn("dataset/selection.py", manifest["sources"])
        self.assertEqual({r["status"] for r in self.rows}, {"ok"})
        summary = [r for r in read_rows(self.out / "summary.csv") if r["metric"] == "loss_percent"]
        self.assertEqual(len(summary), len(self.rows))
        self.assertEqual(len(self.rows), 48)
        prices = {}
        for row, stats in zip(self.rows, summary, strict=True):
            opt, attained = int(row["optimum"]), int(row["constrained_optimum"])
            price = Fraction(int(row["price_numerator"]), int(row["price_denominator"]))
            self.assertGreaterEqual(price, 1)
            self.assertEqual(price, Fraction(opt, attained))
            self.assertAlmostEqual(float(row["loss_percent"]), float(100 * (1 - 1 / price)))
            self.assertEqual(stats["count"], "1")
            for key in ("mean", "min", "max", "ci_low", "ci_high"):
                self.assertEqual(float(stats[key]), float(row["loss_percent"]))
            if row["objective"] == "cov" and row["axiom"] == "jr":
                self.assertEqual(price, 1)
            prices.setdefault((row["instance"], row["k"], row["objective"]), {})[row["axiom"]] = price
        for results in prices.values():
            ordered = [results[name] for name in ("jr", "pjr", "ejr", "ejr+")]
            self.assertEqual(ordered, sorted(ordered))
        with self.assertRaises(FileExistsError):
            r4.run("quick", self.out)

    def test_warsaw_two_seat_optima(self):
        for name in r4.PRESETS["quick"]["instances"]:
            instance = load_selected(name, k=2)
            supporters = [{i for i, b in enumerate(instance.approvals) if c in b} for c in range(instance.m)]
            scores = []
            for a, b in combinations(range(instance.m), 2):
                covered = supporters[a] | supporters[b]
                jr = all(2 * len(group - covered) < instance.n for group in supporters)
                scores.append((len(supporters[a]) + len(supporters[b]), len(covered), jr))
            for row in self.rows:
                if row["instance"] == name and row["k"] == "2" and row["axiom"] == "jr":
                    i = ("sw", "cov").index(row["objective"])
                    self.assertEqual(int(row["optimum"]), max(s[i] for s in scores))
                    self.assertEqual(int(row["constrained_optimum"]), max(s[i] for s in scores if s[2]))

    def test_av_degrees_gjcr_and_half_table(self):
        measurements = read_rows(self.out / "diagnostics.csv")
        summary = read_rows(self.out / "summary.csv")
        self.assertEqual(len(measurements), 6)
        prices = {(r["instance"], r["k"], r["objective"], r["axiom"]): r for r in self.rows}
        for row in measurements:
            name, k = row["instance"], int(row["k"])
            election = load_selected(name, k=k)
            jr, ejr, size = reference_diagnostics(election)
            for axiom, field, expected in (("jr", "av_jr", jr), ("ejr+", "av_ejr_plus", ejr)):
                degree = Fraction(int(row[field + "_degree_numerator"]), int(row[field + "_degree_denominator"]))
                self.assertEqual(degree, expected)
                self.assertEqual(float(row[field + "_degree"]), float(expected))
                self.assertEqual(row[field + "_satisfied"] == "True", expected < 1)
                item = next(s for s in summary if (s["instance"], s["k"], s["metric"], s["axiom"])
                            == (name, row["k"], "av_degree", axiom))
                self.assertEqual((float(item["mean"]), int(item["count"])), (float(expected), 1))
            self.assertEqual(int(row["gjcr_size"]), size)
            self.assertEqual(Fraction(int(row["gjcr_share_numerator"]), int(row["gjcr_share_denominator"])),
                             Fraction(size, k))
            p = prices[name, str(k), "sw", "ejr+"]
            self.assertEqual(row["ejr_plus_sw_price_above_one"] == "True",
                             int(p["price_numerator"]) > int(p["price_denominator"]))
            if ejr < 1:
                self.assertEqual((row["seats_changed"], row["seats_changed_status"]), ("0", "ok"))
        half = read_rows(self.out / "table_half.csv")
        self.assertEqual(len(half), 2)
        for row in half:
            self.assertEqual(int(row["k"]), int(row["m"]) // 2)
            diag = next(d for d in measurements if (d["instance"], d["k"]) == (row["instance"], row["k"]))
            for field in ("av_ejr_plus_degree", "seats_changed", "n", "m"):
                self.assertEqual(row[field], diag[field])
            for obj in ("sw", "cov"):
                for axiom in ("jr", "ejr+"):
                    source = prices[row["instance"], row["k"], obj, axiom]
                    prefix = obj + "_" + axiom.replace("+", "_plus") + "_"
                    for field in ("price", "price_numerator", "price_denominator", "status"):
                        self.assertEqual(row[prefix + field], source[field])

    def test_threshold_equality_and_timeout(self):
        # All three candidates tie on welfare. The lexicographic AV committee
        # violates both axioms, but one cost-free swap suffices at degree one.
        election = Instance(((2,), (2,), (0, 1), (0, 1)), 3, 2, candidate_names=("A", "B", "C"))
        task = dict(instance="example", seed=1, enumerable=True, objectives=("sw", "cov"),
                    axioms=("jr", "ejr+"), checker_budget=2000000, time_limit=None)
        diagnostic = r4._measure(election, task)[-1]
        self.assertEqual((diagnostic["av_ejr_plus_degree"], diagnostic["av_jr_degree"]), (1, 1))
        self.assertIs(diagnostic["av_ejr_plus_satisfied"], False)
        self.assertIs(diagnostic["ejr_plus_sw_price_above_one"], False)
        self.assertEqual(diagnostic["seats_changed"], 1)
        timed = r4._measure(election, {**task, "time_limit": 0})
        self.assertTrue(all(r["status"] == "too_large" for r in timed if "objective" in r))
        self.assertEqual(timed[-1]["av_ejr_plus_degree"], 1)
        self.assertIsNone(timed[-1]["seats_changed"])
        self.assertIsNone(timed[-1]["ejr_plus_sw_price_above_one"])

    def test_coalitions_and_seat_explanations(self):
        swap = Instance(((0, 1, 2),) * 4 + ((3,),) * 2, 4, 3,
                        candidate_names=("Park", "Library", "Pool", "Bus"))
        coverage = Instance(((0, 1),) * 4 + ((2,), (3,), (4,), (5,)), 6, 4)
        for instance in (swap, coverage):
            results = [(w, *reference(instance, w)) for w in combinations(range(instance.m), instance.k)]
            for obj in ("sw", "cov"):
                w, scores, _ = max(results, key=lambda r: r[1][obj])
                baseline = SimpleNamespace(committee=w, value=scores[obj])
                for axiom in r4.AXIOMS:
                    feasible = [scores[obj] for _, scores, holds in results if holds[axiom]]
                    result = r4._constrained_price(instance, obj, constraint(axiom), baseline)
                    self.assertEqual(result["constrained_optimum"], max(feasible))
                    if obj == "cov" and not reference(instance, w)[1][axiom] and axiom == "ejr+":
                        self.assertEqual(r4._large_coverage(instance, constraint(axiom), baseline), max(feasible))
        rows = r4._explanations(swap, {})
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["added_project"], json.loads(rows[0]["forced_projects"])), ("Bus", ["Bus"]))
        self.assertEqual(rows[0]["loss"], 2)
        for records in (rows, read_rows(self.out / "explanations.csv")):
            for instance in {row.get("instance") for row in records}:
                group = [r for r in records if r.get("instance") == instance]
                self.assertTrue(all(r["status"] == "ok" for r in group))
                delta = sum(int(r["removed_score"]) - int(r["added_score"]) for r in group
                            if r["record_type"] == "swap")
                self.assertEqual(int(group[0]["loss"]), delta)
                self.assertEqual(int(group[0]["optimum"]) - int(group[0]["constrained_optimum"]), delta)

    def test_full_coverage_certificate_and_paper_grid(self):
        election = Instance(((0, 1),) * 4 + ((2,), (3,), (4,)), 5, 4)
        baseline = SimpleNamespace(committee=(0, 2, 3, 4), value=7)
        feasible = [scores["cov"] for scores, holds in
                    (reference(election, w) for w in combinations(range(5), 4)) if holds["ejr+"]]
        self.assertEqual(r4._large_coverage(election, constraint("ejr+"), baseline), max(feasible))
        self.assertEqual(max(feasible), baseline.value - 1)
        for ballots, m, k in ((((0,), (1,), (2,)), 3, 2), (((0, 1), (1, 2), (2,), ()), 3, 2),
                              (((0, 1), (0, 1), (2,), (3,)), 4, 2)):
            instance = Instance(ballots, m, k)
            target = sum(bool(b) for b in ballots)
            expected = any(scores["cov"] == target and holds["ejr+"] for scores, holds in
                           (reference(instance, w) for w in combinations(range(m), k)))
            self.assertEqual(r4._full_coverage(instance, constraint("ejr+"), target), expected)
        for m in (11, 12, 17):
            self.assertEqual(r4._grid(m, "paper"), list(range(2, m - 1)))
        for m in (21, 22, 33, 48, 90):
            grid = r4._grid(m, "paper")
            self.assertEqual(len(set(grid)), 6)
            self.assertTrue({2, m // 2, m - 2}.issubset(grid))
            self.assertEqual(grid, sorted(grid))


if __name__ == "__main__":
    unittest.main()
