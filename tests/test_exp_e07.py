"""End-to-end checks and independent committee enumeration for experiment e07."""
import csv
import json
import math
import tempfile
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from method.core import Instance, constraint, min_group_size, proportional_seats
from synthetic_exp.experiments import e07_exo_vs_endo as exp
from synthetic_exp.generators.attributes import add_voter_attribute, grouped_electorate


def _table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _exact(row):
    den = int(row["denominator"])
    return Fraction(int(row["numerator"]), den) if den else math.inf


def _group_targets(instance, attribute):
    labels = instance.voter_attributes[attribute]
    targets = []
    for label in set(labels):
        ballots = [ballot for ballot, group in zip(instance.approvals, labels) if group == label]
        scores = [sum(c in ballot for ballot in ballots) for c in range(instance.m)]
        seats = proportional_seats(len(ballots), instance.n, instance.k)
        targets.append((scores, sum(sorted(scores, reverse=True)[:seats])))
    return targets


def _degree(committee, targets):
    return min(Fraction(sum(scores[c] for c in committee), target) if target else Fraction(1)
               for scores, target in targets)


def _enumerate(instance):
    targets = _group_targets(instance, "group")
    members_needed = [min_group_size(ell, instance.n, instance.k) for ell in range(1, instance.k + 1)]
    outcomes = {}
    for committee in combinations(range(instance.m), instance.k):
        utilities = [len(ballot.intersection(committee)) for ballot in instance.approvals]
        degree = _degree(committee, targets)
        exo, jr, ejr_plus = degree >= 1, True, True
        for candidate in set(range(instance.m)).difference(committee):
            levels = [u for ballot, u in zip(instance.approvals, utilities) if candidate in ballot]
            if levels.count(0) >= members_needed[0]:
                jr = False
            if any(sum(u < ell for u in levels) >= needed for ell, needed in enumerate(members_needed, 1)):
                ejr_plus = False
        outcomes[committee] = {"degree": degree, "exo": exo, "jr": jr, "ejr+": ejr_plus,
                               "exo & ejr+": exo and ejr_plus, "sw": sum(utilities),
                               "cov": sum(u > 0 for u in utilities)}
    return outcomes


class ExogenousExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.out = exp.run("quick", Path(directory.name), workers=1)
        cls.paths = exp.plot(cls.out)
        cls.raw = _table(cls.out / "trials.csv")
        cls.summary = _table(cls.out / "summary.csv")

    def test_outputs_and_summary(self):
        stems = {"e07_exo_by_rule", "e07_prices", "e07_two_attributes"}
        self.assertEqual({p.name for p in self.paths}, {s + ext for s in stems for ext in (".pdf", ".png")})
        for path in self.paths:
            self.assertEqual(path.parent, self.out / "figures")
            self.assertTrue(path.read_bytes().startswith(b"%PDF" if path.suffix == ".pdf" else b"\x89PNG"))
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual((manifest["experiment"], manifest["preset"]), ("e07", "quick"))
        self.assertEqual(len(set(manifest["seeds"]["seed"])), 18 + 4*5*3)
        self.assertEqual(len(set(manifest["seeds"]["second_block_seed"])), 4*5*3)
        self.assertIn("synthetic_exp/experiments/e07_exo_vs_endo.py", manifest["sources"])
        self.assertLessEqual({"committee", "constraint", "objective", "value", "status", "denominator",
                              "numerator", "group_sizes", "max_approval_score", "attribute_seed"}, self.raw[0].keys())
        self.assertLessEqual({"count", "mean", "std", "min", "max", "ci_low", "ci_high", "status"},
                             self.summary[0].keys())
        self.assertEqual(Counter(r["part"] for r in self.raw),
                         {"grouped": 18*(7*6 + 4*5), "label_only": 18*5*3, "cross_cutting": 4*5*3*9})
        with self.assertRaises(FileExistsError):
            exp.run("quick", self.out)

        def selected(row):
            return (row["rule"] == "av" and row["constraint"] == "exo" and row["metric"] == "satisfied"
                    and row["size_profile"] == "equal" and float(row["homophily"]) == 1)

        values = [float(row["value"]) for row in self.raw if selected(row)]
        summary, = [row for row in self.summary if selected(row)]
        self.assertEqual(int(summary["count"]), len(values))
        for name, value in (("mean", mean(values)), ("std", stdev(values)), ("min", min(values)), ("max", max(values))):
            self.assertAlmostEqual(float(summary[name]), value)
        self.assertLessEqual(float(summary["ci_low"]), mean(values))
        self.assertGreaterEqual(float(summary["ci_high"]), mean(values))

    def test_guarantees_on_every_quick_profile(self):
        prices = {}
        grouped = [r for r in self.raw if r["part"] == "grouped"]
        seeds = {r["seed"] for r in grouped}
        for row in grouped:
            name, metric = row["constraint"], row["metric"]
            with self.subTest(seed=row["seed"], rule=row["rule"], metric=metric, constraint=name):
                self.assertIn(row["status"], {"ok", "infeasible"})
                if row["rule"] == "exo_greedy":
                    if (metric, name) == ("satisfied", "exo"):
                        self.assertEqual(_exact(row), 1)
                    if (metric, row["objective"]) == ("score_share", "sw"):
                        self.assertGreaterEqual(int(row["score"]), int(row["max_approval_score"]))
                if metric == "price":
                    prices[row["seed"], name, row["objective"], row["rho"]] = _exact(row)
        for seed in seeds:
            for obj in ("sw", "cov"):
                joint = prices[seed, "exo & ejr+", obj, ""]
                for single in ("exo", "ejr+"):
                    self.assertGreaterEqual(joint, prices[seed, single, obj, ""])
            self.assertLessEqual(prices[seed, "exo", "sw", ""], exp.PRESETS["quick"]["k"])

    def test_cross_cutting_block_assignment(self):
        options = dict(homophily=1, seed=19, attribute_seed=24, second_block_seed=29)
        instance = exp._cross_cutting(120, 7, 7, 6, rho=.25, **options)
        group, t2 = (instance.voter_attributes[name] for name in ("group", "t2"))
        self.assertEqual(Counter(group), {0: 40, 1: 40, 2: 40})
        self.assertEqual(set(t2), {0, 1, 2})
        self.assertTrue(any(v != w for v, w in zip(group, t2)))
        counts = [t2.count(v) for v in range(3)]
        first = grouped_electorate(120, 7, 6, groups=3, homophily=1, seed=19, approval_rate=.2)
        second = grouped_electorate(120, 7, 6, groups=3, group_sizes=counts,
                                    homophily=1, seed=29, approval_rate=.2)
        self.assertEqual(group, first.voter_attributes["group"])
        start = 0
        for v, count in enumerate(counts):
            voters = [i for i, label in enumerate(t2) if label == v]
            self.assertEqual(second.voter_attributes["group"][start:start+count], (v,)*count)
            for i, j in zip(voters, range(start, start+count), strict=True):
                ballot = instance.approvals[i]
                left = {c for c in ballot if c < 7}
                right = {c - 7 for c in ballot if c >= 7}
                self.assertEqual(left, first.approvals[i])
                self.assertEqual(right, second.approvals[j])
                self.assertTrue(all(first.candidate_attributes["group"][c] == group[i] for c in left))
                self.assertTrue(all(second.candidate_attributes["group"][c] == v for c in right))
            start += count
        copies = exp._cross_cutting(120, 7, 7, 6, rho=1, **options)
        self.assertEqual(copies.voter_attributes["group"], copies.voter_attributes["t2"])
        # With three voters and pure uniform labels, redraws must fill all three groups.
        tiny = exp._cross_cutting(3, 3, 3, 2, rho=0, **options)
        self.assertEqual(set(tiny.voter_attributes["t2"]), {0, 1, 2})

    def test_cross_cutting_optima_and_conditional_means(self):
        by_seed = defaultdict(dict)
        cells = defaultdict(list)
        for r in self.raw:
            if r["part"] == "cross_cutting":
                by_seed[r["seed"]][r["constraint"], r["metric"]] = r
                if r["constraint"] == exp.TWO_ATTRIBUTES and r["metric"] == "loss_pct" and r["status"] == "ok":
                    cells[r["homophily"], r["rho"]].append(_exact(r))
        for rows in by_seed.values():
            for name in ("exo(group)", "exo(t2)"):
                self.assertEqual(_exact(rows[name, "feasible"]), 1)
                self.assertGreaterEqual(_exact(rows[exp.TWO_ATTRIBUTES, "price"]), _exact(rows[name, "price"]))
            self.assertEqual(rows[exp.TWO_ATTRIBUTES, "price"]["status"],
                             "ok" if _exact(rows[exp.TWO_ATTRIBUTES, "feasible"]) else "infeasible")
        for r in self.summary:
            if (r["part"], r["constraint"], r["metric"], r["status"]) == (
                    "cross_cutting", exp.TWO_ATTRIBUTES, "loss_pct", "ok"):
                values = cells[r["homophily"], r["rho"]]
                self.assertEqual(int(r["count"]), len(values))
                self.assertAlmostEqual(float(r["mean"]), float(mean(values)))

        # Check each single and the conjunction against all 3,003 committees.
        rows = next(v for v in by_seed.values() if v[exp.TWO_ATTRIBUTES, "price"]["homophily"] == "1"
                    and v[exp.TWO_ATTRIBUTES, "price"]["rho"] == "0")
        first = rows[exp.TWO_ATTRIBUTES, "price"]
        instance = exp._cross_cutting(120, 7, 7, 6, homophily=1, rho=0, seed=int(first["seed"]),
                                      attribute_seed=int(first["attribute_seed"]),
                                      second_block_seed=int(first["second_block_seed"]))
        self.assertEqual(first["t2_sizes"], " ".join(str(instance.voter_attributes["t2"].count(v)) for v in range(3)))
        targets = {a: _group_targets(instance, a) for a in ("group", "t2")}
        scores = [sum(c in ballot for ballot in instance.approvals) for c in range(instance.m)]
        committees = list(combinations(range(instance.m), instance.k))
        unrestricted = max(sum(scores[c] for c in w) for w in committees)
        for attributes in (("group",), ("t2",), ("group", "t2")):
            name = f"exo({','.join(attributes)})"
            candidates = [w for w in committees if all(_degree(w, targets[a]) >= 1 for a in attributes)]
            self.assertEqual(_exact(rows[name, "feasible"]), bool(candidates))
            if candidates:
                winner = max(candidates, key=lambda w: sum(scores[c] for c in w))
                self.assertEqual(tuple(map(int, rows[name, "price"]["committee"].split())), winner)
                self.assertEqual(_exact(rows[name, "price"]), Fraction(unrestricted, sum(scores[c] for c in winner)))
            else:
                self.assertEqual(rows[name, "price"]["status"], "infeasible")

    def test_coincident_series_and_intervals_use_measured_x(self):
        import matplotlib.pyplot as plt
        import pandas as pd

        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        data = pd.DataFrame(dict(x=[0, .5, 1], mean=[0, 2, 5], ci_low=[0, 1, 4], ci_high=[1, 3, 6]))
        exp._line(ax, data, "x", "EXO", "exo", 0, 2)
        exp._line(ax, data, "x", "EJR+", "ejr+", 1, 2)
        lines, labels = ax.get_legend_handles_labels()
        self.assertEqual(labels, ["EXO", "EJR+"])
        for line in lines:
            self.assertEqual(list(line.get_xdata()), list(data.x))
            self.assertEqual(list(line.get_ydata()), list(data["mean"]))
            self.assertIsNone(line.get_markevery())
        for bars in ax.containers:
            segments = bars.lines[2][0].get_segments()
            self.assertEqual([segment.tolist() for segment in segments],
                             [[[x, lo], [x, hi]] for x, lo, hi in zip(data.x, data.ci_low, data.ci_high)])
        self.assertGreater(lines[0].get_linewidth(), lines[1].get_linewidth())
        self.assertGreater(lines[0].get_markersize(), lines[1].get_markersize())
        self.assertEqual(lines[0].get_markerfacecolor(), "none")
        self.assertEqual(lines[1].get_markerfacecolor(), lines[1].get_color())

    def test_measurements_against_all_committees(self):
        selected = [r for r in self.raw if r["size_profile"] == "unequal" and float(r["homophily"]) == 1
                    and r["replicate"] == "0"]
        seed = int(selected[0]["seed"])
        instance = grouped_electorate(60, 12, 4, groups=3, group_sizes=(30, 20, 10),
                                      seed=seed, homophily=1, approval_rate=.2)
        outcomes = _enumerate(instance)
        free = {obj: max(v[obj] for v in outcomes.values()) for obj in ("sw", "cov")}
        t2_targets = {}
        for row in selected:
            name, obj, metric = row["constraint"], row["objective"], row["metric"]
            committee = tuple(map(int, row["committee"].split()))
            if row["rule"]:
                ref = outcomes[committee]
                if metric == "satisfied":
                    self.assertEqual(_exact(row), int(ref[name]))
                elif metric == "degree":
                    self.assertEqual(_exact(row), ref["degree"])
                else:
                    self.assertEqual(_exact(row), Fraction(ref[obj], free[obj]))
                continue
            if name == exp.TWO_ATTRIBUTES:
                rho = float(row["rho"])
                if rho not in t2_targets:
                    augmented = add_voter_attribute(instance, "t2", groups=3, seed=int(row["attribute_seed"]),
                                                    source="group", correlation=rho)
                    if rho == 1:
                        self.assertEqual(augmented.voter_attributes["t2"], instance.voter_attributes["group"])
                    t2_targets[rho] = _group_targets(augmented, "t2")
                eligible = [c for c, v in outcomes.items() if v["exo"] and _degree(c, t2_targets[rho]) >= 1]
            else:
                eligible = [c for c, v in outcomes.items() if v[name]]
            if metric == "feasible":
                self.assertEqual(_exact(row), bool(eligible))
            elif eligible:
                best = max(outcomes[c][obj] for c in eligible)
                self.assertEqual(committee, min(c for c in eligible if outcomes[c][obj] == best))
                expected = Fraction(free[obj], best) if metric == "price" else 100*(1-Fraction(best, free[obj]))
                self.assertEqual(_exact(row), expected)
            else:
                self.assertEqual(row["status"], "infeasible")

    def test_incompatible_attributes_contribute_a_feasibility_zero(self):
        instance = Instance(({0}, {0}, {1}, {1}, {2}, {2}), 3, 2,
                            voter_attributes={"group": (0, 1, 1, 1, 0, 0), "t2": (0, 0, 1, 1, 0, 1)})
        committees = list(combinations(range(3), 2))
        targets = [_group_targets(instance, attr) for attr in ("group", "t2")]
        for groups in targets:
            self.assertTrue(any(_degree(c, groups) >= 1 for c in committees))
        self.assertFalse(any(all(_degree(c, g) >= 1 for g in targets) for c in committees))
        rows = exp._constraint_observations(instance, {"sw": exp._optimum(instance, "sw")},
                                            exp.TWO_ATTRIBUTES, (constraint("exo", attributes=("group", "t2")),))
        by_metric = {row["metric"]: row for row in rows}
        self.assertEqual((by_metric["feasible"]["status"], by_metric["feasible"]["value"]), ("ok", 0))
        self.assertEqual((by_metric["price"]["status"], by_metric["price"]["value"]), ("infeasible", math.inf))
        self.assertIsNone(by_metric["loss_pct"]["value"])
        summary = {row["metric"]: row for row in exp._summarize(rows, ())}
        self.assertEqual(summary["feasible"]["mean"], 0)
        self.assertIsNone(summary["price"]["mean"])

    def test_search_limits_do_not_count_as_feasibility_observations(self):
        instance = Instance(({0},), 2, 1)
        free = exp._optimum(instance, "cov")
        limited = exp._call(exp.best_committee, instance, "cov", method="enumeration", limit=0)
        hard = constraint("ejr", budget=0)
        undecided = exp._call(hard.holds, instance, (1,))
        self.assertEqual(exp._checked(instance, ("ok", (1,)), hard)[0], "undecided")
        for result, status in ((limited, "too_large"), (undecided, "undecided")):
            self.assertEqual(result, (status, None))
            rows = [exp._feasibility(result[0]), *exp._price_rows(free, result)]
            self.assertTrue(all(r["status"] == status and r["value"] is None for r in rows))
            self.assertTrue(all(r["mean"] is None for r in exp._summarize(rows, ())))


if __name__ == "__main__":
    unittest.main()
