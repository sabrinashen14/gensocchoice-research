"""Verify rule measurements, exact axiom verdicts, guarantees and missing results."""
import random
import unittest
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import pandas as pd

from dataset.experiments import r3_rules as r3
from dataset.selection import load_selected
from method.core import Instance, min_group_size, rule_info
from synthetic_exp.common import read_table
from tests.test_exp_r1 import check_files


def brute_verdicts(instance, committee):
    """Test every voter coalition, and every affordable project set for weak cohesion."""
    winners = set(committee)
    results = dict.fromkeys(("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr"), True)
    quotas = {ell: min_group_size(ell, instance.n, instance.k) for ell in range(1, instance.k + 1)}
    candidates = range(instance.m)
    for size in range(quotas[1], instance.n + 1):
        for group in combinations(instance.approvals, size):
            common = frozenset.intersection(*group)
            collective = len(frozenset.union(*group) & winners)
            individual = max(len(ballot & winners) for ballot in group)
            for ell, quota in quotas.items():
                if size < quota:
                    continue
                if len(common) >= ell:
                    results["pjr"] &= collective >= ell
                    results["ejr"] &= individual >= ell
                    if ell == 1:
                        results["jr"] &= individual >= 1
                if common - winners:
                    results["pjr+"] &= collective >= ell
                    results["ejr+"] &= individual >= ell
                for bundle in combinations(candidates, ell):
                    minimum = min(len(ballot.intersection(bundle)) for ballot in group)
                    results["fpjr"] &= collective >= minimum
                    results["fjr"] &= individual >= minimum
    return results


def greedy_first_stage(instance):
    remaining = list(instance.approvals)
    elected = []
    quota = min_group_size(1, instance.n, instance.k)
    while len(elected) < instance.k:
        scores = [sum(c in ballot for ballot in remaining) for c in range(instance.m)]
        c = max(range(instance.m), key=scores.__getitem__)
        if scores[c] < quota:
            break
        elected.append(c)
        remaining = [ballot for ballot in remaining if c not in ballot]
    return set(elected)


def tied_completion_election():
    """All fillings cover everyone. Candidates 4 and 5 tie for highest remaining welfare."""
    return Instance(({3, 4, 5},) * 4 + ({0, 1, 2},) * 2, 6, 3,
                    candidate_attributes={"selected": (True, False, False, True, True, False)})


def brute_cc_completion(instance):
    partial = greedy_first_stage(instance)
    types = instance.ballot_types

    def rank(committee):
        coverage = sum(count for ballot, count in types if not ballot.isdisjoint(committee))
        welfare = sum(count * len(ballot.intersection(committee)) for ballot, count in types)
        return -coverage, -welfare, committee

    committees = (w for w in combinations(range(instance.m), instance.k) if partial.issubset(w))
    return min(committees, key=rank)


class TestR3(unittest.TestCase):
    def test_random_small_coalitions_and_guarantees(self):
        for seed in range(4):
            rng = random.Random(seed)
            instance = Instance(tuple(frozenset(c for c in range(5) if rng.randrange(2))
                                      for _ in range(6)), 5, 3)
            task = dict(instance="small", k_mode="half", seed=seed, checker_budget=2_000_000, cc_limit=1000)
            rows = r3._rule_rows(instance, task)
            self.assertEqual(tuple(r["rule"] for r in rows), r3.RULES)
            for row in rows:
                committee = tuple(map(int, row["committee"].split()))
                expected = brute_verdicts(instance, committee)
                for axiom, holds in expected.items():
                    self.assertIs(row[axiom], holds, (seed, row["rule"], axiom, committee))
                for axiom in rule_info(row["rule"]).guarantees:
                    self.assertTrue(expected[axiom], (seed, row["rule"], axiom, committee))

    def test_quick(self):
        with TemporaryDirectory() as tmp:
            out = r3.run("quick", Path(tmp), workers=1)
            check_files(self, out, r3.plot(out),
                        {"r3_overlap_with_av", "r3_welfare_coverage", "r3_axioms"}, "r3")
            trials, summary = read_table(out / "trials.csv"), read_table(out / "summary.csv")
            self.assertTrue({"sw_share", "coverage_fraction", "overlap_actual", "overlap_av",
                             "first_stage_size", "ejr_plus_degree", "status", "committee_status",
                             "jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr"} <= set(trials))
            self.assertEqual(len(trials), 2 * 2 * len(r3.RULES))
            for (name, mode), group in trials.groupby(["instance", "k_mode"]):
                instance = load_selected(name, k=mode)
                scores = [sum(c in ballot for ballot in instance.approvals) for c in range(instance.m)]
                av = set(sorted(range(instance.m), key=lambda c: (-scores[c], c))[:instance.k])
                optimum = sum(scores[c] for c in av)
                first_stage = greedy_first_stage(instance)
                self.assertEqual(set(group.rule), set(r3.RULES))
                for _, row in group.iterrows():
                    self.assertEqual(row.committee_status, "ok")
                    committee = set(map(int, row.committee.split()))
                    self.assertEqual(len(committee), instance.k)
                    welfare = sum(len(committee & ballot) for ballot in instance.approvals)
                    coverage = sum(bool(committee & ballot) for ballot in instance.approvals)
                    self.assertEqual((row.sw_share_num, row.sw_share_den), (welfare, optimum))
                    self.assertEqual((row.coverage_fraction_num, row.coverage_fraction_den), (coverage, instance.n))
                    self.assertEqual((row.overlap_av_num, row.overlap_av_den), (len(committee & av), instance.k))
                    self.assertEqual((row.sw_share, row.coverage_fraction, row.overlap_av),
                                     (welfare / optimum, coverage / instance.n, len(committee & av) / instance.k))
                    if mode == "selected":
                        actual = {c for c, flag in enumerate(instance.candidate_attributes["selected"]) if flag}
                        self.assertEqual(len(actual), instance.k)
                        self.assertEqual(row.overlap_actual, len(committee & actual) / instance.k)
                    else:
                        self.assertTrue(pd.isna(row.overlap_actual))
                    if row.rule == "av":
                        self.assertEqual((Fraction(row.sw_share_num, row.sw_share_den),
                                          Fraction(row.overlap_av_num, row.overlap_av_den)), (1, 1))
                    if row.rule.startswith("greedy_cc+"):
                        self.assertEqual(row.first_stage_size, len(first_stage))
                        self.assertTrue(first_stage <= committee)
                    elif "+" in row.rule:
                        self.assertTrue(0 <= row.first_stage_size <= instance.k)
                    else:
                        self.assertTrue(pd.isna(row.first_stage_size))
                    for axiom in rule_info(row.rule).guarantees:
                        if pd.notna(row[axiom]):
                            self.assertTrue(row[axiom], (name, mode, row.rule, axiom, committee))
            for _, stat in summary.iterrows():
                group = trials[(trials.k_mode == stat.k_mode) & (trials.rule == stat.rule)]
                values = group[stat.metric].dropna().tolist()
                self.assertEqual(stat["count"], len(values))
                self.assertAlmostEqual(stat["mean"], mean(values))
                self.assertAlmostEqual(stat["std"], stdev([float(v) for v in values]))
                self.assertEqual((stat["min"], stat["max"]), (min(values), max(values)))
                self.assertTrue(stat.ci_low <= stat["mean"] <= stat.ci_high)
            with self.assertRaises(FileExistsError):
                r3.run("quick", out, workers=1)

    def test_limits_preserve_decided_measurements(self):
        instance = tied_completion_election()
        params = r3.PRESETS["quick"]
        task = dict(instance="two_groups", k_mode="selected", seed=3, cc_limit=params["cc_limit"])
        rows = r3._rule_rows(instance, dict(task, checker_budget=0))
        full_budget = dict(task, checker_budget=params["checker_budget"])
        decided = {r["rule"]: r for r in r3._rule_rows(instance, full_budget)}
        for row in rows:
            reference = decided[row["rule"]]
            self.assertEqual(reference["status"], "ok")
            self.assertEqual(row["committee_status"], "ok")
            for field in ("committee", "sw_share", "coverage_fraction", "overlap_av", "overlap_actual"):
                self.assertIsNotNone(row[field])
                self.assertEqual(row[field], reference[field])
        seq_cc = next(r for r in rows if r["rule"] == "seq_cc")
        self.assertEqual(seq_cc["status"], "undecided")
        self.assertTrue(seq_cc["jr"])
        self.assertIs(seq_cc["ejr+"], False)
        self.assertIsNone(seq_cc["ejr"])
        summary = {(s["rule"], s["metric"]): s for s in r3._summaries(rows)}
        for metric in ("jr", "ejr+", "sw_share", "coverage_fraction", "overlap_av", "overlap_actual"):
            self.assertEqual(summary["seq_cc", metric]["count"], 1)
            self.assertEqual(summary["seq_cc", metric]["mean"], seq_cc[metric])
        self.assertEqual(summary["seq_cc", "ejr"]["count"], 0)
        self.assertEqual(summary["seq_cc", "ejr"]["undecided"], 1)

    def test_cc_completion_matches_brute_force_across_limit(self):
        for name, instance in (("obszar_3_2019", load_selected("obszar_3_2019", k="half")),
                               ("two_groups", tied_completion_election())):
            expected = brute_cc_completion(instance)
            for limit in (1, r3.PRESETS["quick"]["cc_limit"]):
                with self.subTest(instance=name, cc_limit=limit):
                    task = dict(instance=name, k_mode="half", seed=3,
                                checker_budget=r3.PRESETS["quick"]["checker_budget"], cc_limit=limit)
                    row = next(r for r in r3._rule_rows(instance, task) if r["rule"] == "greedy_cc+cc")
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(tuple(map(int, row["committee"].split())), expected)


if __name__ == "__main__":
    unittest.main()
