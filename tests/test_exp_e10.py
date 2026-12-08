"""Runtime output, measurement protocol and independent small-instance optima."""
import ast
import csv
import json
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from method.core import CheckResult, TooLargeError, min_group_size
from synthetic_exp.experiments import e10_runtime as experiment


POLYNOMIAL = {"av", "seq_cc", "seq_pav", "greedy_cc", "gjcr", "mes", "seq_phragmen",
              "mes+phragmen", "jr", "ejr+"}
CANDIDATE_SWEEP = {"pjr", "ejr", "pjr+", "fpjr", "fjr", "cc", "pav", "gcr"}


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = experiment.run("quick", Path(cls.tmp.name), workers=1)
        cls.figures = experiment.plot(cls.out)
        with (cls.out / "trials.csv").open() as stream:
            cls.rows = list(csv.DictReader(stream))
        with (cls.out / "summary.csv").open() as stream:
            cls.summary = list(csv.DictReader(stream))

    def test_measurements_and_outputs(self):
        stems = {"e10_rules_vs_n", "e10_checkers_vs_m"}
        self.assertEqual({p.name for p in self.figures}, {s + ext for s in stems for ext in (".png", ".pdf")})
        for path in self.figures:
            self.assertGreater(path.stat().st_size, 1000)
            if path.suffix == ".png":
                with Image.open(path) as picture:
                    picture.verify()
        with self.assertRaises(FileExistsError):
            experiment.run("quick", self.out)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["extra"]["workers_used"], 1)
        self.assertEqual(len(set(manifest["seeds"])), 6)
        self.assertIn("method/core/instance.py", manifest["sources"])
        self.assertEqual(len(self.rows), 2 * 2 * len(POLYNOMIAL) + 2 * len(CANDIDATE_SWEEP))
        config = ("sweep", "model", "n", "m", "k", "procedure")
        by_config = {tuple(r[key] for key in config): r for r in self.summary}
        self.assertEqual(len(by_config), len(self.rows))
        for row in self.rows:
            self.assertEqual(row["status"], "ok")
            seconds = float(row["seconds"])
            self.assertGreater(seconds, 0)
            self.assertEqual(seconds, min(float(row[f"time_{i}_seconds"]) for i in (1, 2, 3)))
            summary = by_config[tuple(row[key] for key in config)]
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["count"], "1")
            for key in ("min", "max", "mean", "geometric_mean"):
                self.assertEqual(float(summary[key]), seconds)
            for key in ("std", "ci_low", "ci_high"):
                self.assertEqual(summary[key], "")
            if row["model"] == "party_list":
                self.assertEqual(row["ballot_types"], "5")
            if row["kind"] == "rule":
                w = ast.literal_eval(row["committee"])
                self.assertEqual(tuple(sorted(set(w))), w)
                self.assertLessEqual(len(w), int(row["k"]))
            else:
                self.assertIn(row["satisfied"], ("True", "False"))
        for sweep, names in (("voters", POLYNOMIAL), ("candidates", CANDIDATE_SWEEP)):
            self.assertEqual({r["procedure"] for r in self.rows if r["sweep"] == sweep}, names)

    def test_timed_results_against_definitions(self):
        for row in self.rows:
            name = row["procedure"]
            if row["model"] != "impartial_culture" or name not in ("cc", "pav", "av", "jr", "ejr+"):
                continue
            n, m, k = (int(row[key]) for key in ("n", "m", "k"))
            rng = np.random.default_rng(int(row["seed"]))
            approvals = rng.random((n, m)) < float(row["p"])
            counts = approvals.sum(axis=0)
            av = tuple(sorted(sorted(range(m), key=lambda c: (-counts[c], c))[:k]))
            if name == "av":
                self.assertEqual(ast.literal_eval(row["committee"]), av)
            elif name in ("jr", "ejr+"):
                utilities = approvals[:, av].sum(axis=1)
                levels = (1,) if name == "jr" else range(1, k + 1)
                violates = any((approvals[:, c] & (utilities < ell)).sum() >= min_group_size(ell, n, k)
                               for c in set(range(m)) - set(av) for ell in levels)
                self.assertEqual(row["satisfied"], str(not violates))
            else:
                weights = [sum((Fraction(1, j) for j in range(1, u + 1)), Fraction(0)) for u in range(k + 1)]
                def score(w):
                    utilities = approvals[:, w].sum(axis=1)
                    if name == "cc":
                        return int(np.count_nonzero(utilities))
                    return sum(weights[u] * count for u, count in Counter(utilities).items())
                optimum = max(combinations(range(m), k), key=score)
                self.assertEqual(ast.literal_eval(row["committee"]), optimum)

    def test_budget_statuses_and_aggregation(self):
        task = next(t for t in experiment._tasks(experiment.PRESETS["quick"]) if t["sweep"] == "candidates")
        def fake_rule(name):
            def measure(instance):
                if name == "gcr":
                    raise TooLargeError("Test limit")
                return tuple(range(instance.k))
            return measure
        with patch.object(experiment, "get_rule", fake_rule), patch.object(experiment, "get_axiom",
                         lambda name: lambda *args: CheckResult(name, None)):
            rows = experiment.trial(task)
        for row in rows:
            if row["procedure"] in ("cc", "pav"):
                continue
            self.assertEqual(row["status"], "too_large" if row["procedure"] == "gcr" else "undecided")
            for key in ("seconds", "time_1_seconds", "time_2_seconds", "time_3_seconds"):
                self.assertIsNone(row[key])
        base = next(r for r in rows if r["procedure"] == "cc")
        group = [dict(base, seconds=x) for x in (1.0, 2.0, 3.0)] + [dict(base, status="too_large", seconds=None)]
        summary, = experiment._summary(group)
        self.assertEqual((summary["count"], summary["count_too_large"], summary["mean"], summary["std"]), (3, 1, 2, 1))
        self.assertAlmostEqual(summary["geometric_mean"], 6 ** (1 / 3))
        self.assertEqual((summary["min"], summary["max"]), (1, 3))
        self.assertAlmostEqual(summary["ci_high"] - summary["mean"], 4.3026527297 / 3**0.5, places=8)

    def test_legacy_summary_from_saved_trials(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            experiment.write_table(out / "trials.csv", self.rows)
            legacy = [{k: v for k, v in r.items() if k != "geometric_mean"} for r in self.summary]
            experiment.write_table(out / "summary.csv", legacy)
            recovered = experiment._read_summary(out)
            np.testing.assert_array_equal(recovered.geometric_mean, [float(r["seconds"]) for r in self.rows])

    def test_plot_centers_ranges_and_panels(self):
        # Instance times 1, 1, 8 have geometric mean 2, arithmetic mean 10/3 and a negative lower t limit.
        rows = [dict(r, count=3, min=1, max=8, geometric_mean=2, mean=10/3, ci_low=-1, ci_high=12)
                for r in self.summary]
        def inspect(fig, stem):
            fig.canvas.draw()
            left, right = fig.axes
            self.assertTrue(left.get_shared_y_axes().joined(left, right))
            self.assertTrue(left.get_ylabel())
            self.assertEqual(right.get_ylabel(), "")
            self.assertIn("Min–max across instances", [t.get_text() for t in fig.legends[0].get_texts()])
            if stem.name == "e10_checkers_vs_m":
                expected = ({"PJR", "EJR", "PJR+", "FPJR", "FJR"}, {"PAV", "CC", "GCR"})
                sizes = (6, 8)
            else:
                names = {experiment.plotting.display_name(n) for n in POLYNOMIAL - {"jr", "ejr+"}}
                expected = (names, names)
                sizes = (1000, 3000)
            for ax, labels in zip(fig.axes, expected):
                self.assertEqual(ax.get_yscale(), "log")
                np.testing.assert_array_equal(ax.get_xticks(), sizes)
                tick_x = ax.transData.transform([(size, 2) for size in sizes])[:, 0]
                series = [c.lines for c in ax.containers if c.lines[0] is not None]
                self.assertEqual({line.get_label() for line, _, _ in series}, labels)
                for line, caps, (whiskers,) in series:
                    np.testing.assert_equal(line.get_ydata(), np.full(len(line.get_ydata()), 2))
                    for artist in (line, *caps):
                        vertices = artist.get_path().vertices
                        np.testing.assert_array_equal(vertices[:, 0], sizes)
                        np.testing.assert_allclose(artist.get_transform().transform(vertices)[:, 0], tick_x,
                                                   rtol=0, atol=1e-8)
                    for x, segment in zip(tick_x, whiskers.get_segments(), strict=True):
                        np.testing.assert_allclose(segment[:, 1], [1, 8])
                        pixels = whiskers.get_transform().transform(segment)
                        np.testing.assert_allclose(pixels[:, 0], x, rtol=0, atol=1e-8)
                        self.assertTrue(all(ax.bbox.contains(*point) for point in pixels))
            return []
        with TemporaryDirectory() as tmp, patch.object(experiment.plotting, "save_figure", side_effect=inspect) as save:
            experiment.write_table(Path(tmp) / "summary.csv", rows)
            experiment.plot(tmp)
            self.assertEqual(save.call_count, 2)

    def test_largest_electorates_finish(self):
        tasks = [t for t in experiment._tasks(experiment.PRESETS["paper"])
                 if t["n"] == 100000 and t["replicate"] == 0]
        self.assertEqual(len(tasks), 2)
        for task in tasks:
            rows = experiment.trial(task)
            self.assertEqual({r["procedure"] for r in rows}, POLYNOMIAL)
            self.assertTrue(all(r["status"] == "ok" and r["seconds"] > 0 for r in rows))


if __name__ == "__main__":
    unittest.main()
