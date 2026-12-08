"""End-to-end tests and exact committee references for quota tightness."""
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
from unittest.mock import patch

from method.core import Instance, min_group_size
from synthetic_exp.experiments import e08_quota_tightness as exp
from synthetic_exp.generators.attributes import add_candidate_classes
from synthetic_exp.generators.random_models import impartial_culture, party_list


def _table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _exact(row):
    den = int(row["denominator"])
    return Fraction(int(row["numerator"]), den) if den else math.inf


def _bounds(instance, basis, t, attribute="class"):
    labels = instance.candidate_attributes[attribute]
    sizes = Counter(labels)
    if basis == "pool":
        mass = sizes
    elif basis == "voters":
        mass = Counter(instance.voter_attributes[attribute])
    else:
        mass = Counter(labels[c] for ballot in instance.approvals for c in ballot)
    totals = sum(mass.values())
    bounds = {}
    for label, size in sizes.items():
        target = Fraction(instance.k * mass[label], totals)
        bounds[label] = [math.floor(t * target), min(size, math.ceil((1-t)*instance.k + t*target))]
    return bounds


def _miss(counts, quotas):
    return sum(max(0, lower-counts[label]) + max(0, counts[label]-upper)
               for label, (lower, upper) in quotas.items())


def _party_committees(instance):
    """Count unrepresented and underrepresented supporters directly from ballots."""
    needs = [min_group_size(ell, instance.n, instance.k) for ell in range(1, instance.k + 1)]
    ballots = instance.approvals
    supporters = [[i for i, ballot in enumerate(ballots) if c in ballot] for c in range(instance.m)]
    labels = instance.candidate_attributes["party"]
    outcomes = []
    for committee in combinations(range(instance.m), instance.k):
        utilities = [len(ballot.intersection(committee)) for ballot in ballots]
        jr, ejr_plus = True, True
        for c in set(range(instance.m)).difference(committee):
            histogram = Counter(utilities[i] for i in supporters[c])
            jr = jr and histogram[0] < needs[0]
            below = 0
            for level, needed in enumerate(needs):
                below += histogram[level]
                if below >= needed:
                    ejr_plus = False
        outcomes.append((committee, sum(utilities), Counter(labels[c] for c in committee), jr, ejr_plus))
    return outcomes


class QuotaExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.out = exp.run("quick", Path(directory.name), workers=1)
        with patch.object(exp.plotting, "save_figure", wraps=exp.plotting.save_figure) as saved:
            cls.paths = exp.plot(cls.out)
        cls.joint_price = next(fig for (fig, stem), _ in saved.call_args_list if stem.name == "e08_joint_price")
        cls.raw = _table(cls.out / "trials.csv")
        cls.summary = _table(cls.out / "summary.csv")
        cls.ic = [r for r in cls.raw if r["part"] == "impartial_culture"]
        cls.party = [r for r in cls.raw if r["part"] == "party_list"]

    def test_outputs_and_summary(self):
        stems = {"e08_price_vs_tightness", "e08_joint_price", "e08_quota_miss"}
        self.assertEqual({p.name for p in self.paths}, {s + ext for s in stems for ext in (".pdf", ".png")})
        self.assertEqual(set(self.paths), set((self.out / "figures").iterdir()))
        for path in self.paths:
            self.assertEqual(path.parent, self.out / "figures")
            self.assertTrue(path.read_bytes().startswith(b"%PDF" if path.suffix == ".pdf" else b"\x89PNG"))
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual((manifest["experiment"], manifest["preset"]), ("e08", "quick"))
        self.assertEqual(len(set(manifest["seeds"]["seed"])), 3 + 2*2*3)
        self.assertIn("synthetic_exp/experiments/e08_quota_tightness.py", manifest["sources"])
        self.assertLessEqual({"basis", "tightness", "skew", "rule", "constraint", "objective", "score",
                              "optimum", "numerator", "denominator", "quotas", "class_seed", "status"},
                             self.raw[0].keys())
        self.assertLessEqual({"count", "mean", "std", "min", "max", "ci_low", "ci_high", "status"},
                             self.summary[0].keys())
        self.assertEqual(len(self.ic), 3 * 2 * 3 * 18)
        self.assertEqual(len(self.party), 2 * 2 * 3 * 3 * 6 * 9)
        with self.assertRaises(FileExistsError):
            exp.run("quick", self.out)

        def selected(row):
            return (row["part"] == "impartial_culture" and row["metric"] == "loss_pct"
                    and row["objective"] == "sw" and row["constraint"] == "div"
                    and row["basis"] == "pool" and float(row["tightness"]) == 1)

        values = [float(row["value"]) for row in self.raw if selected(row)]
        aggregate, = [row for row in self.summary if selected(row)]
        self.assertEqual(len(values), int(aggregate["count"]))
        for name, value in (("mean", mean(values)), ("std", stdev(values)), ("min", min(values)), ("max", max(values))):
            self.assertAlmostEqual(float(aggregate[name]), value)
        self.assertLessEqual(float(aggregate["ci_low"]), mean(values))
        self.assertGreaterEqual(float(aggregate["ci_high"]), mean(values))

    def test_joint_price_labels_and_points_match_the_selected_cells(self):
        title = self.joint_price.legends[0].get_title().get_text().lower()
        self.assertIn("pool", title)
        self.assertIn("5% ballot noise", title)
        for ax, size in zip(self.joint_price.axes, ("balanced", "skewed")):
            self.assertIn(size, ax.get_xlabel())
            lines, labels = ax.get_legend_handles_labels()
            self.assertEqual(labels, ["DIV", "EJR+", "DIV and EJR+"])
            for line, name in zip(lines, ("div", "ejr+", "div & ejr+")):
                points = sorted((float(r["tightness"]), float(r["mean"])) for r in self.summary
                                if r["part"] == "party_list" and r["party_size"] == size and float(r["noise"]) == .05
                                and r["basis"] == "pool" and r["metric"] == "loss_pct" and r["constraint"] == name
                                and r["objective"] == "sw" and r["status"] == "ok")
                self.assertEqual(list(line.get_xdata()), [t for t, _ in points])
                for y, (_, expected) in zip(line.get_ydata(), points):
                    self.assertAlmostEqual(y, expected)

    def test_nested_prices_and_rule_guarantees(self):
        prices = defaultdict(list)
        feasible = defaultdict(dict)
        satisfied = {}
        for r in self.ic:
            self.assertIn(r["status"], {"ok", "infeasible"})
            setting = r["seed"], r["skew"], r["basis"]
            tightness = Fraction(r["tightness"])
            if r["metric"] == "price":
                prices[(*setting, r["constraint"], r["objective"])].append((tightness, _exact(r)))
            elif r["metric"] == "feasible":
                feasible[(*setting, tightness)][r["constraint"]] = bool(_exact(r))
            elif r["metric"] == "satisfied":
                satisfied[(*setting, tightness, r["rule"])] = _exact(r) if r["status"] == "ok" else None
            elif r["metric"] == "score_share" and r["status"] == "ok":
                self.assertLessEqual(_exact(r), 1)
                self.assertEqual(_exact(r), Fraction(int(r["score"]), int(r["optimum"])))
                if r["rule"] == "div_av":
                    self.assertEqual(int(r["score"]), int(r["optimum"]))
        for series in prices.values():
            points = sorted(series)
            self.assertEqual(points[0], (0, 1))
            self.assertEqual([p for _, p in points], sorted(p for _, p in points))
        for setting, verdicts in feasible.items():
            self.assertEqual(set(verdicts), set(exp.REQUIREMENTS))
            for name in ("div & jr", "div & ejr+"):
                self.assertTrue(not verdicts[name] or verdicts["div"])
            if verdicts["div"]:
                for name in ("div_av", "div_seq_cc"):
                    self.assertEqual(satisfied[(*setting, name)], 1)

    def test_scores_and_quota_misses_against_all_committees(self):
        rows = [r for r in self.ic if r["replicate"] == "0"]
        profile = impartial_culture(100, 15, 6, p=.2, seed=int(rows[0]["seed"]))
        instance = add_candidate_classes(profile, "class", classes=3, skew=1, seed=int(rows[0]["class_seed"]))
        labels = instance.candidate_attributes["class"]
        outcomes = {}
        for committee in combinations(range(instance.m), instance.k):
            utilities = [len(ballot.intersection(committee)) for ballot in instance.approvals]
            outcomes[committee] = (Counter(labels[c] for c in committee),
                                   {"sw": sum(utilities), "cov": sum(u > 0 for u in utilities)})
        for basis in exp.BASES:
            for tightness in (0, .5, 1):
                quotas = _bounds(instance, basis, Fraction(tightness))
                eligible = {c: scores for c, (counts, scores) in outcomes.items() if _miss(counts, quotas) == 0}
                best = {obj: max(scores[obj] for scores in eligible.values()) for obj in ("sw", "cov")}
                for r in rows:
                    if r["basis"] != basis or float(r["tightness"]) != tightness:
                        continue
                    self.assertEqual({int(k): v for k, v in json.loads(r["quotas"]).items()}, quotas)
                    if r["constraint"] != "div":
                        continue
                    committee = tuple(map(int, r["committee"].split()))
                    metric, obj = r["metric"], r["objective"]
                    if metric == "feasible":
                        self.assertEqual(_exact(r), bool(eligible))
                    elif metric == "missed_seats":
                        self.assertEqual(_exact(r), _miss(outcomes[committee][0], quotas))
                    elif metric == "satisfied":
                        self.assertEqual(_exact(r), committee in eligible)
                    elif metric == "score_share":
                        self.assertEqual(_exact(r), Fraction(eligible[committee][obj], best[obj]))
                    else:
                        self.assertEqual(int(r["score"]), best[obj])
                        self.assertEqual(committee, min(c for c, s in eligible.items() if s[obj] == best[obj]))
                        unrestricted = max(s[obj] for _, s in outcomes.values())
                        price = Fraction(unrestricted, best[obj])
                        expected = price if metric == "price" else 100 * (1 - 1/price)
                        self.assertEqual(_exact(r), expected)

    def test_party_feasibility_and_prices(self):
        by_profile = defaultdict(lambda: defaultdict(dict))
        cells = defaultdict(list)
        for r in self.party:
            by_profile[r["seed"], r["basis"]][Fraction(r["tightness"])][r["constraint"], r["metric"]] = r
            if r["metric"] == "feasible" or (r["metric"] == "loss_pct" and r["status"] == "ok"):
                key = tuple(r[c] for c in ("party_size", "noise", "basis", "tightness", "constraint", "metric"))
                cells[key].append(_exact(r))
        for settings in by_profile.values():
            previous = dict.fromkeys(exp.REQUIREMENTS, 1)
            for t, rows in sorted(settings.items()):
                possible = {name: _exact(rows[name, "feasible"]) for name in exp.REQUIREMENTS}
                self.assertGreaterEqual(possible["div"], max(possible["div & jr"], possible["div & ejr+"]))
                for name in possible:
                    self.assertLessEqual(possible[name], previous[name])
                previous = possible
                joint = rows["div & ejr+", "price"]
                self.assertEqual(joint["status"], "ok" if possible["div & ejr+"] else "infeasible")
                for name in ("div", "ejr+"):
                    self.assertGreaterEqual(_exact(joint), _exact(rows[name, "price"]))
                if t == 0:
                    self.assertEqual(_exact(rows["div", "price"]), 1)
                    self.assertEqual(_exact(joint), _exact(rows["ejr+", "price"]))
        for r in self.summary:
            if r["part"] != "party_list" or r["status"] != "ok" or r["metric"] not in ("loss_pct", "feasible"):
                continue
            key = tuple(r[c] for c in ("party_size", "noise", "basis", "tightness", "constraint", "metric"))
            self.assertEqual(int(r["count"]), len(cells[key]))
            self.assertAlmostEqual(float(r["mean"]), float(mean(cells[key])))

    def test_party_constraints_against_all_committees(self):
        selected = [r for r in self.party if r["party_size"] == "skewed" and r["replicate"] == "0"
                    and float(r["noise"]) == .05 and Fraction(r["tightness"]) == 1]
        instance = party_list(120, 15, 6, parties=3, weights=(.5, .3, .2), noise=.05, seed=int(selected[0]["seed"]))
        outcomes = _party_committees(instance)
        unrestricted = max(value for _, value, _, _, _ in outcomes)
        for basis in ("pool", "approvals", "voters"):
            quotas = _bounds(instance, basis, Fraction(1), "party")
            eligible = defaultdict(list)
            for w, score, counts, jr, ejr_plus in outcomes:
                if ejr_plus:
                    eligible["ejr+"].append((w, score))
                if _miss(counts, quotas) == 0:
                    eligible["div"].append((w, score))
                    if jr:
                        eligible["div & jr"].append((w, score))
                    if ejr_plus:
                        eligible["div & ejr+"].append((w, score))
            for r in selected:
                if r["basis"] != basis:
                    continue
                self.assertEqual({int(k): v for k, v in json.loads(r["quotas"]).items()}, quotas)
                choices = eligible[r["constraint"]]
                if r["metric"] == "feasible":
                    self.assertEqual(_exact(r), bool(choices))
                elif choices:
                    winner, best = max(choices, key=lambda pair: pair[1])
                    self.assertEqual(tuple(map(int, r["committee"].split())), winner)
                    price = Fraction(unrestricted, best)
                    self.assertEqual(_exact(r), price if r["metric"] == "price" else 100*(1-1/price))
                else:
                    self.assertEqual(r["status"], "infeasible")

    def test_infinite_feasible_price_and_infeasible_conjunctions(self):
        # Four identical voters approve only 0. The quotas force committee (1,).
        instance = Instance(({0},)*4, 2, 1, candidate_attributes={"class": (0, 1)})
        quotas = {"class": {0: (0, 0), 1: (1, 1)}}
        free = {obj: exp.e07._optimum(instance, obj) for obj in ("sw", "cov")}
        rows = exp._quota_observations(instance, quotas, free, {"av": ("ok", (0,))})
        for r in rows:
            if r["metric"] == "feasible":
                self.assertEqual((r["status"], r["value"]), ("ok", int(r["constraint"] == "div")))
            elif r["metric"] == "price":
                self.assertEqual(r["value"], math.inf)
                self.assertEqual(r["status"], "ok" if r["constraint"] == "div" else "infeasible")
            elif r["metric"] == "loss_pct":
                self.assertEqual(r["value"], 100 if r["constraint"] == "div" else None)
            elif r["metric"] == "score_share":
                self.assertEqual(r["value"], 1)
            elif r["metric"] == "missed_seats":
                self.assertEqual(r["value"], 2)


if __name__ == "__main__":
    unittest.main()
