"""End-to-end and independent exact checks of the three e01 constructions."""
import csv
import json
import unittest
from fractions import Fraction
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from method.core import Instance, max_justified_seats
from synthetic_exp.experiments import e01_worst_case as exp


AXIOMS = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")
RULES = {"av", "seq_cc", "seq_pav", "greedy_cc+av", "greedy_cc+cc", "gjcr+av",
         "gjcr+cc", "mes+av", "mes+cc", "mes+phragmen", "seq_phragmen"}


def _read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _fraction(row, column):
    return Fraction(int(row[f"{column}_num"]), int(row[f"{column}_den"]))


def _ballots(shared, bloc_size, private):
    return [set(range(shared)) for _ in range(bloc_size)] + [{shared + i} for i in range(private)]


def _score(ballots, committee, objective):
    hits = [len(b.intersection(committee)) for b in ballots]
    return sum(hits) if objective == "sw" else sum(u > 0 for u in hits)


def _endogenous_reference(ballots, m, k, objective):
    """Enumerate voter coalitions, weak-cohesion witnesses and size-k committees."""
    groups = []
    for size in range(1, len(ballots) + 1):
        seats = max_justified_seats(size, len(ballots), k)
        if seats == 0:
            continue
        witnesses = [set(t) for j in range(1, seats + 1) for t in combinations(range(m), j)]
        for group in combinations(ballots, size):
            common = set.intersection(*group)
            weak = max(min(len(b & t) for b in group) for t in witnesses)
            groups.append((group, common, set.union(*group), seats, min(seats, len(common)), weak))

    best = dict.fromkeys(AXIOMS, 0)
    unrestricted = 0
    for committee in combinations(range(m), k):
        w = set(committee)
        value = _score(ballots, w, objective)
        unrestricted = max(unrestricted, value)
        violated = set()
        for group, common, union, seats, cohesive, weak in groups:
            individual = max(len(w & b) for b in group)
            collective = len(w & union)
            if cohesive and individual == 0:
                violated.add("jr")
            if individual < cohesive:
                violated.add("ejr")
            if collective < cohesive:
                violated.add("pjr")
            if common - w and individual < seats:
                violated.add("ejr+")
            if common - w and collective < seats:
                violated.add("pjr+")
            if individual < weak:
                violated.add("fjr")
            if collective < weak:
                violated.add("fpjr")
        for axiom in best.keys() - violated:
            best[axiom] = max(best[axiom], value)
    return {name: Fraction(unrestricted, value) for name, value in best.items()}


def _exo_reference(k, r):
    ballots = _ballots(k, r, (k - 1) * r)
    candidates = range(k + (k - 1) * r)
    groups = [ballots[i:i + r] for i in range(0, len(ballots), r)]
    # All groups have exactly a one-seat entitlement in this construction.
    targets = [max(sum(c in b for b in group) for c in candidates) for group in groups]
    best, feasible = 0, 0
    for committee in combinations(candidates, k):
        totals = [sum(len(b.intersection(committee)) for b in group) for group in groups]
        best = max(best, sum(totals))
        if all(actual >= target for actual, target in zip(totals, targets)):
            feasible = max(feasible, sum(totals))
    return Fraction(best, feasible)


class WorstCaseExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.out = exp.run("quick", Path(temporary.name), workers=1)
        cls.figures = exp.plot(cls.out)
        cls.rows = _read(cls.out / "trials.csv")
        cls.summary = _read(cls.out / "summary.csv")

    def test_outputs_and_summary(self):
        import matplotlib.image as mpimg

        names = {f"e01_{slug}.{ext}" for slug in ("sw_jr", "cov_pjr", "sw_exo") for ext in ("pdf", "png")}
        self.assertEqual(set(self.figures), {self.out / "figures" / name for name in names})
        for path in self.figures:
            if path.suffix == ".png":
                pixels = mpimg.imread(path)
                self.assertGreater(pixels.shape[1], 500)
                self.assertGreater(pixels.max() - pixels.min(), 0.5)
            else:
                self.assertTrue(path.read_bytes().startswith(b"%PDF-"))
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual((manifest["experiment"], manifest["preset"]), ("e01", "quick"))
        self.assertEqual(set(manifest["seeds"]), {int(row["seed"]) for row in self.rows})
        for path in ("method/optimize/price.py", "synthetic_exp/common.py", "synthetic_exp/plotting.py",
                     "synthetic_exp/generators/worst_case.py", "synthetic_exp/experiments/e01_worst_case.py"):
            self.assertIn(path, manifest["sources"])
        self.assertEqual(len(self.rows), 101)
        self.assertEqual(len(self.summary), len(self.rows))
        for raw, summary in zip(self.rows, self.summary):
            for field in ("part", "family", "s", "k", "r", "measure", "entity", "objective", "status"):
                self.assertEqual(raw[field], summary[field])
            self.assertEqual(raw["status"], "ok", raw)
            self.assertEqual((int(summary["count"]), float(summary["std"])), (1, 0.0))
            for field in ("mean", "min", "max", "ci_low", "ci_high"):
                self.assertEqual(float(summary[field]), float(raw["value"]))
        with self.assertRaises(FileExistsError):
            exp.run("quick", self.out, workers=1)

    def test_price_and_rule_sanity(self):
        configs = ({("A", k, "") for k in (4, 9)} | {("B", k, "") for k in (2, 4, 6)}
                   | {("C", k, str(r)) for k in (2, 3) for r in (2, 4)})
        self.assertEqual({(z["part"], int(z["k"]), z["r"]) for z in self.rows}, configs)
        for part, k, r in configs:
            rows = [z for z in self.rows if (z["part"], int(z["k"]), z["r"]) == (part, k, r)]
            prices = {z["entity"]: _fraction(z, "price") for z in rows if z["measure"] == "price"}
            rules = {z["entity"] for z in rows if z["measure"] == "rule_ratio"}
            self.assertEqual(set(prices), {"exo"} if part == "C" else set(AXIOMS))
            self.assertEqual(rules, {"exo_greedy"} if part == "C" else RULES | ({"cc"} if part == "B" else set()))
            if part == "A":
                s = int(rows[0]["s"])
                ballots = _ballots(k, s, k - s)
            elif part == "B":
                ballots = _ballots(k // 2, k, k)
            else:
                ballots = _ballots(k, int(r), (k - 1) * int(r))
            candidates = set.union(*ballots)
            objective = "cov" if part == "B" else "sw"
            optimum = max(_score(ballots, w, objective) for w in combinations(candidates, k))
            for z in rows:
                with self.subTest(part=part, k=k, r=r, entity=z["entity"]):
                    self.assertEqual(int(z["optimum"]), optimum)
                    exact = Fraction(int(z["optimum"]), int(z["attained"]))
                    self.assertEqual(float(z["value"]), float(exact))
                    self.assertGreaterEqual(exact, 1)
                    if z["measure"] == "price":
                        if part == "A":
                            theory = Fraction(k, 2 * int(z["s"]) - 1)
                        elif part == "B":
                            theory = Fraction(1) if z["entity"] == "jr" else Fraction(2 * k - 1, 3 * k // 2)
                        else:
                            theory = Fraction(k * int(r), int(r) + k - 1)
                        self.assertEqual(prices[z["entity"]], exact)
                        self.assertEqual((_fraction(z, "closed"), exact, z["matches_closed_form"]),
                                         (theory, theory, "True"))
                    else:
                        self.assertEqual(_fraction(z, "ratio"), exact)
                        committee = json.loads(z["committee"])
                        self.assertEqual(len(committee), k)
                        self.assertEqual(committee, sorted(set(committee)))
                        self.assertEqual(int(z["attained"]), _score(ballots, committee, objective))
                        if part == "A":
                            private = set(range(k, int(z["m"])))
                            represented = private.issubset(committee)
                            self.assertEqual((z["satisfies_jr"], z["satisfies_ejr_plus"]),
                                             (str(represented), str(represented)))
                            # Only AV and sequential PAV lack a general JR guarantee on this list.
                            if z["entity"] not in {"av", "seq_pav"}:
                                self.assertTrue(represented)
                                self.assertGreaterEqual(exact, prices["jr"])
                        elif part == "C":
                            self.assertEqual(z["satisfies_exo"], "True")
                            self.assertGreaterEqual(exact, prices["exo"])

    def test_independent_small_optima(self):
        for part, k, ballots, objective in (
            ("A", 4, _ballots(4, 2, 2), "sw"), ("B", 4, _ballots(2, 4, 4), "cov"),
        ):
            reference = _endogenous_reference(ballots, 6, k, objective)
            prices = {z["entity"]: _fraction(z, "price") for z in self.rows
                      if z["part"] == part and int(z["k"]) == k and z["measure"] == "price"}
            self.assertEqual(prices, reference)
        for z in self.rows:
            if z["part"] == "C" and z["measure"] == "price":
                self.assertEqual(_fraction(z, "price"), _exo_reference(int(z["k"]), int(z["r"])))

    @unittest.skipUnless(find_spec("method.optimize.ilp"), "Optional ILP backend is unavailable")
    def test_exact_completion_breaks_coverage_ties_by_welfare(self):
        # GreedyCC elects 0. Both fillings cover five voters, but candidate 2 adds more welfare.
        instance = Instance(((0, 2), (0, 2), (0, 1), (0,), (1,), (2,)), 3, 2)
        self.assertEqual(exp._cc_completion_ilp(instance, "greedy_cc"), (0, 2))

    def test_failed_theory_comparison_preserves_measurement(self):
        wrong = Fraction(4, 3) + Fraction(1, 2**90)
        self.assertEqual(float(wrong), float(Fraction(4, 3)))
        with TemporaryDirectory() as temporary, patch.object(exp, "_closed_form", return_value=wrong):
            out = Path(temporary)
            with self.assertRaisesRegex(AssertionError, rf"lackner_skowron .*s=2.*4/3, expected {wrong}"):
                exp.run("quick", out, workers=1)
            self.assertTrue(any(z["matches_closed_form"] == "False" for z in _read(out / "trials.csv")))

    def test_unavailable_results_stay_out_of_summary_values(self):
        check, committee = exp._enumerated_constraint, exp._committee

        def limited_check(instance, spec):
            if spec.name == "fjr":
                raise exp.UndecidedError("Search budget exhausted")
            return check(instance, spec)

        def limited_rule(instance, name):
            if name == "seq_pav":
                raise exp.TooLargeError("Search limit exceeded")
            return committee(instance, name)

        with TemporaryDirectory() as temporary, patch.object(exp, "_enumerated_constraint", limited_check), \
                patch.object(exp, "_committee", limited_rule):
            out = exp.run("quick", temporary, workers=1)
            for row in _read(out / "summary.csv"):
                status = {"fjr": "undecided", "seq_pav": "too_large"}.get(row["entity"], "ok")
                self.assertEqual(row["status"], status)
                if status != "ok":
                    self.assertEqual(row["count"], "0")
                    for key in ("mean", "std", "min", "max", "ci_low", "ci_high"):
                        self.assertEqual(row[key], "")


if __name__ == "__main__":
    unittest.main()
