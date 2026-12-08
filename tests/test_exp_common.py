"""Filesystem, process, CLI, and publication-style contracts shared by all experiments."""
import csv
import hashlib
import io
import json
import math
import sys
import unittest
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from synthetic_exp import common, plotting


def square(task):
    return task * task


def trial_error(task):
    raise OSError(f"trial failed for {task}")


class InfrastructureTests(unittest.TestCase):
    def test_run_trials_order_and_workers(self):
        tasks = [8, 2, 7, 1, 0, 2, 3]
        for workers in (0, 1, 2):
            self.assertEqual(common.run_trials(square, iter(tasks), workers=workers, chunksize=2),
                             [64, 4, 49, 1, 0, 4, 9])
        self.assertEqual(common.run_trials(square, [], workers=2), [])

    def test_pool_startup_fallback_and_task_errors(self):
        def broken_worker(task):
            raise BrokenProcessPool("worker exited at startup")

        with patch.object(common, "ProcessPoolExecutor", side_effect=PermissionError("spawn denied")):
            self.assertEqual(common.run_trials(square, [2, 3], workers=2), [4, 9])
        with patch.object(common, "ProcessPoolExecutor") as executor:
            pool = executor.return_value.__enter__.return_value
            pool.map.return_value = map(broken_worker, [0])
            self.assertEqual(common.run_trials(square, [2, 3], workers=2), [4, 9])
            self.assertEqual(executor.call_args.kwargs["mp_context"].get_start_method(), "spawn")
            pool.map.return_value = map(trial_error, [0])
            with self.assertRaisesRegex(OSError, "trial failed for 0"):
                common.run_trials(square, [2, 3], workers=2)

    def test_output_paths_and_force_scope(self):
        with TemporaryDirectory() as directory, patch.object(common, "REPO_ROOT", Path(directory)):
            root = Path(directory)
            self.assertEqual(common.results_dir("r2", "paper", root="dataset"),
                             root / "dataset/results/r2/paper")
            self.assertEqual(common.figures_dir(), root / "synthetic_exp/figures")
            out = common.fresh_output_dir(common.results_dir("e01", "quick"))
            self.assertEqual(out, root / "synthetic_exp/results/e01/quick")
            for name in ("a.csv", "b.csv", "manifest.json", "figures/panel.png",
                         "notes.txt", "draft.png", "nested/trials.csv", "subdir.csv/notes.txt"):
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            with self.assertRaises(FileExistsError):
                common.fresh_output_dir(out)
            self.assertTrue((out / "a.csv").is_file())
            self.assertEqual(common.fresh_output_dir(out, force=True), out)
            self.assertEqual(sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
                             ["draft.png", "nested/trials.csv", "notes.txt", "subdir.csv/notes.txt"])
            self.assertFalse((out / "figures").exists())
            self.assertEqual(common.fresh_output_dir(out), out)

    def test_csv_round_trip_and_column_order(self):
        import numpy as np

        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested/table.csv"
            value = math.nextafter(1.0, 2.0)
            rows = [{"name": 'Commas, "quotes"\rand\nPhragmén', "score": value},
                    {"score": -0.0, "flag": None, "name": "NA"}]
            self.assertEqual(common.write_table(path, iter(rows)), path)
            with path.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)),
                                 [["name", "score", "flag"], [rows[0]["name"], repr(value), ""],
                                  ["NA", "-0.0", ""]])
            df = common.read_table(path)
            self.assertEqual(list(df.columns), ["name", "score", "flag"])
            self.assertEqual(list(df["name"]), [row["name"] for row in rows])
            self.assertEqual(df.loc[0, "score"], value)
            self.assertEqual(math.copysign(1, df.loc[1, "score"]), -1)
            self.assertTrue(df["flag"].isna().all())
            common.write_table(path, rows, columns=("flag", "score", "name"))
            self.assertEqual(list(common.read_table(path)), ["flag", "score", "name"])
            common.write_table(path, [], columns=["seed"])
            self.assertEqual(list(common.read_table(path)), ["seed"])
            common.write_table(path, [])
            self.assertTrue(common.read_table(path).empty)
            single = np.float32(0.1)
            common.write_table(path, [{"x": single}, {"x": float("nan")}])
            values = common.read_table(path)["x"]
            self.assertEqual(values.iloc[0], float(single))
            self.assertTrue(math.isnan(values.iloc[1]))

    def test_failed_csv_write_preserves_previous_table(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trials.csv"
            common.write_table(path, [{"seed": 3}])
            with self.assertRaises(ValueError):
                common.write_table(path, [{"seed": 4}, {"seed": 5, "value": 10}], columns=["seed"])
            self.assertEqual(common.read_table(path).to_dict("records"), [{"seed": 3}])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_manifest_versions_times_and_source_hashes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            source = root / "model"
            (source / "nested").mkdir(parents=True)
            external = Path(directory) / "parameters.txt"
            files = {source / "x.py": b"pass\n", source / "nested/y.py": b"# y\n", external: b"v1"}
            for path, content in files.items():
                path.write_bytes(content)
            (source / "nested/omit.txt").touch()
            git = root / ".git"
            (git / "refs/heads").mkdir(parents=True)
            (git / "HEAD").write_text("ref: refs/heads/test\n")
            (git / "refs/heads/test").write_text("a" * 40 + "\n")
            started = datetime.now(timezone.utc) - timedelta(seconds=3)
            with patch.object(common, "REPO_ROOT", root):
                path = common.write_manifest(root / "results", experiment="e01", preset="quick",
                                             params={"k": 2}, seeds=[7, 9], sources=["model", source / "x.py", external],
                                             started=started.timestamp(), extra={"trials": 2})
            self.assertEqual(path, root / "results/manifest.json")
            manifest = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((manifest["experiment"], manifest["preset"]), ("e01", "quick"))
            self.assertEqual((manifest["params"], manifest["seeds"], manifest["extra"]),
                             ({"k": 2}, [7, 9], {"trials": 2}))
            self.assertEqual(manifest["git_commit"], "a" * 40)
            expected = {str(p.relative_to(root) if p.is_relative_to(root) else p): hashlib.sha256(v).hexdigest()
                        for p, v in files.items()}
            self.assertEqual(manifest["sources"], expected)
            self.assertEqual(manifest["versions"], {p: version(p) for p in ("numpy", "scipy", "matplotlib", "pandas")})
            self.assertTrue(manifest["platform"])
            self.assertTrue(manifest["python"].startswith("3."))
            self.assertEqual(datetime.fromisoformat(manifest["started_utc"]), started)
            ended = datetime.fromisoformat(manifest["ended_utc"])
            self.assertEqual(ended.utcoffset(), timedelta(0))
            self.assertGreaterEqual(ended, started)
            self.assertAlmostEqual(manifest["wall_seconds"], (ended - started).total_seconds())

    def test_commit_from_worktree_packed_or_detached_head(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            git = root / "main.git"
            worktree = git / "worktrees/experiment"
            worktree.mkdir(parents=True)
            (root / ".git").write_text("gitdir: main.git/worktrees/experiment\n")
            (worktree / "commondir").write_text("../..\n")
            (worktree / "HEAD").write_text("ref: refs/heads/experiment\n")
            (git / "packed-refs").write_text("b" * 40 + " refs/heads/experiment\n")
            with patch.object(common, "REPO_ROOT", root):
                def commit():
                    path = common.write_manifest(root / "run", experiment="test", preset="quick", params={},
                                                 seeds=[], sources=[], started=datetime.now(timezone.utc))
                    return json.loads(path.read_text())["git_commit"]

                self.assertEqual(commit(), "b" * 40)
                (worktree / "HEAD").write_text("c" * 40 + "\n")
                self.assertEqual(commit(), "c" * 40)
                (worktree / "HEAD").write_text("ref: refs/heads/missing\n")
                self.assertIsNone(commit())

    def test_cli_presets_output_and_plot_routing(self):
        with TemporaryDirectory() as directory, patch.object(common, "REPO_ROOT", Path(directory)):
            root = Path(directory)
            calls = []

            def run(preset, out, workers, *, force=False):
                calls.append(("run", preset, out, workers, force))
                common.fresh_output_dir(out, force=force)
                common.write_table(out / "trials.csv", [{"trial": 1}])
                (out / "manifest.json").write_text("{}")
                return out

            def plot(out, fig_dir):
                calls.append(("plot", out, fig_dir))
                path = (fig_dir or out / "figures") / "panel.png"
                path.parent.mkdir(parents=True)
                path.touch()
                return [path]

            quick = root / "dataset/results/r1/quick"
            paper = root / "dataset/results/r1/paper"
            custom = root / "custom"
            cases = [
                ([], quick, ("run", "quick", quick, 8, False), None),
                (["--preset", "paper"], paper, ("run", "paper", paper, 8, False), root / "dataset/figures"),
                (["--preset", "paper", "--out", str(custom), "--workers", "3"], custom,
                 ("run", "paper", custom, 3, False), None),
                (["--out", str(custom), "--force", "--no-plot"], custom, ("run", "quick", custom, 8, True), None),
            ]
            for argv, out, expected, figures in cases:
                calls.clear()
                stdout = io.StringIO()
                with patch.object(sys, "argv", ["toy", *argv]), patch.object(common.os, "cpu_count", return_value=32):
                    with redirect_stdout(stdout):
                        result = common.experiment_cli(run, plot, experiment="r1", root="dataset")
                self.assertEqual(result, 0)
                self.assertEqual(calls[0], expected)
                paths = {out / "trials.csv", out / "manifest.json"}
                if "--no-plot" in argv:
                    self.assertEqual(len(calls), 1)
                else:
                    self.assertEqual(calls[1:], [("plot", out, figures)])
                    paths.add((figures or out / "figures") / "panel.png")
                self.assertEqual(set(stdout.getvalue().splitlines()), set(map(str, paths)))
                self.assertTrue(all(path.is_file() for path in paths))


class PlottingTests(unittest.TestCase):
    def test_palette_order_and_conjunction_color(self):
        self.assertEqual(plotting.PALETTE, ("#257de0", "#f47230", "#00b894", "#f2a600",
                                            "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"))
        self.assertEqual(plotting.NEUTRAL_DARK, "#191919")

    def test_sequential_colors(self):
        self.assertEqual(plotting.sequential_colors(0), [])
        self.assertEqual(plotting.sequential_colors(1), ["#9ec5f4"])
        self.assertEqual(plotting.sequential_colors(3), ["#9ec5f4", "#257de0", "#0b3a75"])
        self.assertEqual(plotting.sequential_colors(4), ["#9ec5f4", "#4d95e7", "#1c67bc", "#0b3a75"])
        self.assertEqual(len(set(plotting.sequential_colors(12))), 12)

    def test_fixed_palette_and_completion_styles(self):
        families = {
            "#257de0": "av exo sw impartial_culture",
            "#f47230": "cc seq_cc exo_first_stage exo_greedy fpjr cov euclidean_1d",
            "#00b894": "pav seq_pav thiele seq_thiele pjr+ euclidean_2d",
            "#f2a600": "greedy_cc jr resampling", "#ee7fac": "gjcr ejr+ party_list",
            "#008a17": "mes ejr grouped", "#6a4ce2": "seq_phragmen div_av div_seq_cc pjr",
            "#ec4647": "gcr fjr", "#666666": "random optimum unconstrained div unknown",
        }
        for color, names in families.items():
            for name in names.split():
                self.assertEqual(plotting.color_for(name), color, name)
        for suffix, style, marker in (("", "-", "o"), ("+av", "-", "o"), ("+cc", "--", "s"),
                                      ("+seq_cc", "--", "s"), ("+phragmen", ":", "^"),
                                      ("+seq_phragmen", ":", "^"), ("+seq_pav", "-.", "D"), ("+random", ":", "x")):
            key = "mes" + suffix
            self.assertEqual(plotting.color_for(key), "#008a17")
            self.assertEqual((plotting.linestyle_for(key), plotting.marker_for(key)), (style, marker))
        self.assertNotEqual(plotting.marker_for("div"), plotting.marker_for("jr"))
        for key, label in (("greedy_cc+av", "GreedyCC + AV"), ("mes+phragmen", "MES + seq-Phragmén"),
                           ("ejr+", "EJR+"), ("sw", "social welfare"), ("cov", "coverage")):
            self.assertEqual(plotting.display_name(key), label)

    def test_style_and_save_figure(self):
        import matplotlib as mpl
        from matplotlib.figure import Figure

        with mpl.rc_context(), TemporaryDirectory() as directory:
            plotting.apply_style()
            self.assertEqual(plotting.SINGLE_COLUMN, (3.4, 2.6))
            self.assertEqual(plotting.DOUBLE_COLUMN, (7.0, 2.8))
            self.assertEqual(plotting.THEORY_STYLE, dict(color="#666666", linestyle="--", linewidth=1.0))
            for key, value in {"font.size": 9, "axes.axisbelow": True, "axes.spines.top": False,
                               "axes.spines.right": False, "grid.color": "#e6e6e6", "pdf.fonttype": 42,
                               "legend.frameon": False, "figure.constrained_layout.use": True}.items():
                self.assertEqual(mpl.rcParams[key], value)
            fig = Figure(figsize=plotting.SINGLE_COLUMN)
            ax = fig.subplots()
            ax.plot([0, 1], [1, 2], color=plotting.color_for("av"))
            lines = []
            for name in ("mes+random", "mes+phragmen"):
                line, = ax.plot([0, 1], [2, 3], linestyle=plotting.linestyle_for(name),
                                marker=plotting.marker_for(name), color=plotting.color_for(name),
                                label=plotting.display_name(name))
                lines.append(line)
            ax.legend()
            ax.set(xlabel="Committee size (seats)", ylabel="Coverage (voters)")
            stem = Path(directory) / "figures/figure.1"
            with patch.object(lines[0], "set_dashes", wraps=lines[0].set_dashes) as random_dots:
                with patch.object(lines[1], "set_dashes", wraps=lines[1].set_dashes) as phragmen_dots:
                    pdf, png = plotting.save_figure(fig, stem)
            random_dots.assert_called_once_with((1, 6))
            phragmen_dots.assert_not_called()
            self.assertEqual((pdf.name, png.name), ("figure.1.pdf", "figure.1.png"))
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF-"))
            self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
