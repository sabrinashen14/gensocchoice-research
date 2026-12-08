"""How do voting rules and representation checkers scale (paper section 5)?

At 1,000, 3,000, 10,000, 30,000 and 100,000 voters we fix m=50, k=10.
Impartial culture includes each approval independently with p=0.1. Five
noiseless parties give just five ballot types. A second sweep uses 100
impartial-culture voters, p=0.3, m=6,8,...,16 and k=m/2. This sweep includes
PJR+, whose current implementation searches winner subsets. Every checker
receives the AV committee. Generation, type counting, registry lookup and
preparation of the checker input precede the stopwatch.

For each procedure and instance, seconds is the minimum of three successive
perf_counter durations in the parent process. A refusal or undecided verdict
has a status and no time. Paper uses three independently seeded instances per
configuration. Quick uses one each at the two smallest sizes of each sweep.
Seeds start at 100000 and increase by task in the order recorded in the
manifest. Trials include the three durations, number of distinct ballots,
and committee or verdict. Summary reports the count, geometric and arithmetic
means, sample standard deviation, minimum and maximum of the instance minima.
It also retains the two-sided Student t 95% interval for the arithmetic mean
when at least two instances completed.

Both figures plot the geometric mean of the per-instance best-of-three times.
Whiskers span the fastest to the slowest completed instance at each size.
e10_rules_vs_n uses common log-log axes for the two electorates.
e10_checkers_vs_m puts the five axiom checkers on the left and the three
exact rules on the right, with a shared log time axis. Lines, markers and
whiskers use the measured voter or candidate count on the horizontal axis.
Times on this shared machine are indicative. The manifest records source hashes and elapsed time.
Both CSV files include polynomial checker times.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, mean, stdev

from method.core import InfeasibleError, TooLargeError, UndecidedError, get_axiom, get_rule
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.generators.random_models import impartial_culture, party_list

EXPERIMENT = "e10"
PRESETS = {
    "quick": {"voters": [1000, 3000], "candidates": [6, 8], "instances": 1},
    "paper": {"voters": [1000, 3000, 10000, 30000, 100000],
              "candidates": [6, 8, 10, 12, 14, 16], "instances": 3},
}
RULES = ("av", "seq_cc", "seq_pav", "greedy_cc", "gjcr", "mes", "seq_phragmen", "mes+phragmen")
POLY_CHECKERS = ("jr", "ejr+")
EXACT_CHECKERS = ("pjr", "ejr", "pjr+", "fpjr", "fjr")
EXACT_RULES = ("cc", "pav", "gcr")
_CONFIG = ("sweep", "model", "n", "m", "k", "p", "parties", "noise", "procedure", "kind")
SOURCES = (__file__, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
           "synthetic_exp/plotting.py")


def _tasks(params):
    designs = [("voters", model, n, 50, 10) for n in params["voters"]
               for model in ("impartial_culture", "party_list")]
    designs += [("candidates", "impartial_culture", 100, m, m // 2) for m in params["candidates"]]
    tasks = []
    for sweep, model, n, m, k in designs:
        for replicate in range(params["instances"]):
            tasks.append(dict(sweep=sweep, model=model, n=n, m=m, k=k, replicate=replicate,
                              seed=100000 + len(tasks), repeats=3,
                              p=(0.1 if sweep == "voters" else 0.3) if model == "impartial_culture" else None,
                              parties=5 if model == "party_list" else None,
                              noise=0.0 if model == "party_list" else None))
    return tasks


def trial(task):
    """Measure every procedure for a single seeded instance, always inline."""
    args = (task["n"], task["m"], task["k"])
    if task["model"] == "party_list":
        instance = party_list(*args, parties=task["parties"], noise=task["noise"], seed=task["seed"])
    else:
        instance = impartial_culture(*args, p=task["p"], seed=task["seed"])
    types = len(instance.ballot_types)
    av_committee = get_rule("av")(instance)
    if task["sweep"] == "voters":
        rules, checkers = RULES, POLY_CHECKERS
    else:
        rules, checkers = EXACT_RULES, EXACT_CHECKERS
    rows = []
    for name in (*rules, *checkers):
        checker = name in checkers
        fn = get_axiom(name) if checker else get_rule(name)
        inputs = (instance, av_committee) if checker else (instance,)
        row = dict(task, procedure=name, kind="checker" if checker else "rule",
                   ballot_types=types, status="ok", seconds=None, committee=None, satisfied=None)
        durations = []
        try:
            for _ in range(task["repeats"]):
                start = time.perf_counter()
                result = fn(*inputs)
                durations.append(time.perf_counter() - start)
                if checker and result.satisfied is None:
                    raise UndecidedError(name)
            row["seconds"] = min(durations)
            if checker:
                row["satisfied"] = result.satisfied
            else:
                row["committee"] = repr(result)
        except TooLargeError:
            row["status"] = "too_large"
        except UndecidedError:
            row["status"] = "undecided"
        except InfeasibleError:
            row["status"] = "infeasible"
        for i in range(task["repeats"]):
            row[f"time_{i + 1}_seconds"] = durations[i] if row["status"] == "ok" else None
        rows.append(row)
    return rows


def _geometric_mean(values):
    lo, hi = min(values), max(values)
    # Preserve singleton times exactly and keep floating-point roundoff inside the observed range.
    return lo if lo == hi or lo == 0 else min(hi, max(lo, geometric_mean(values)))


def _summary(rows):
    from scipy.stats import t

    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in _CONFIG)].append(row)
    result = []
    for config, group in groups.items():
        statuses = Counter(r["status"] for r in group)
        values = [r["seconds"] for r in group if r["status"] == "ok"]
        count = len(values)
        avg = mean(values) if values else None
        sd = stdev(values) if count > 1 else None
        margin = t.ppf(0.975, count - 1) * sd / math.sqrt(count) if count > 1 else None
        result.append(dict(zip(_CONFIG, config), status="ok" if count else statuses.most_common(1)[0][0],
                           count=count, attempts=len(group), mean=avg, std=sd, min=min(values, default=None),
                           max=max(values, default=None), ci_low=avg - margin if count > 1 else None,
                           ci_high=avg + margin if count > 1 else None,
                           mean_ballot_types=mean(r["ballot_types"] for r in group),
                           **{f"count_{s}": statuses[s] for s in ("too_large", "undecided", "infeasible")},
                           geometric_mean=_geometric_mean(values) if count else None))
    return result


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started, cpu = time.time(), time.process_time()
    params = PRESETS[preset]
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset), force=force)
    tasks = _tasks(params)
    rows = [row for batch in run_trials(trial, tasks, workers=1) for row in batch]
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", _summary(rows))
    write_manifest(out, experiment=EXPERIMENT, preset=preset,
                   params=dict(params, tasks=tasks, polynomial_rules=RULES, polynomial_checkers=POLY_CHECKERS,
                               exact_rules=EXACT_RULES, candidate_sweep_checkers=EXACT_CHECKERS),
                   seeds=[task["seed"] for task in tasks], sources=SOURCES, started=started,
                   extra=dict(workers_used=1, workers_requested=workers,
                              cpu_seconds=time.process_time() - cpu))
    return out


def _series(ax, data, names, x):
    ax.margins(x=0.11, y=0.09)
    # A visible rim distinguishes coincident markers at their measured coordinates.
    marker_sizes = {"seq_cc": 4.7, "gjcr": 2.5, "pjr": 6.2, "ejr": 4.8, "fjr": 1.9}
    handles = []
    for name in names:
        series = data[data.procedure == name].sort_values(x)
        center = series.geometric_mean
        line = ax.errorbar(series[x], center, yerr=[center - series["min"], series["max"] - center],
                           color=plotting.color_for(name), marker=plotting.marker_for(name),
                           markersize=marker_sizes.get(name, 3.4), linestyle=plotting.linestyle_for(name), linewidth=1.2,
                           elinewidth=0.6, capsize=1.5, capthick=0.6).lines[0]
        line.set_markeredgecolor(ax.get_facecolor())
        line.set_markeredgewidth(0.4)
        line.set_label(plotting.display_name(name))
        handles.append(line)
    return handles


def _range_key(ax):
    return ax.errorbar([math.nan], [math.nan], yerr=1, fmt="none", ecolor=plotting.NEUTRAL_DARK,
                       elinewidth=0.9, capsize=2, label="Min–max across instances")


def _read_summary(out):
    data = read_table(out / "summary.csv")
    if "geometric_mean" not in data:
        # Earlier summaries have the bounds. Recover the center from the saved instance times.
        trials = read_table(out / "trials.csv")
        completed = trials[trials.status == "ok"]
        centers = completed.groupby(list(_CONFIG), sort=False, dropna=False)["seconds"].agg(_geometric_mean)
        data = data.merge(centers.reset_index(name="geometric_mean"), on=list(_CONFIG),
                          how="left", validate="one_to_one")
    return data


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullLocator

    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = _read_summary(out)
    plotting.apply_style()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.6, 3.95))
    for ax, model in zip(axes, ("impartial_culture", "party_list")):
        panel = data[(data.sweep == "voters") & (data.model == model)]
        handles = _series(ax, panel, RULES, "n")
        ax.set_xscale("log")
        ns = sorted(panel.n.unique())
        ax.set_xticks(ns, [f"{n // 1000}k" for n in ns])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(f"{plotting.display_name(model)} voters ($n$)")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Geometric mean time per call (s)")
    fig.legend(handles=[*handles, _range_key(axes[0])], loc="outside lower center", ncols=3, fontsize=8)
    paths = plotting.save_figure(fig, dest / "e10_rules_vs_n")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.6, 3.85))
    panel = data[data.sweep == "candidates"]
    roles = (("Axiom checkers", EXACT_CHECKERS), ("Exact rules", ("pav", "cc", "gcr")))
    for ax, (role, names) in zip(axes, roles):
        handles = _series(ax, panel, names, "m")
        ax.set_xticks(sorted(panel.m.unique()))
        ax.set_xlabel("Number of candidates ($m$)")
        ax.legend(handles=handles, title=role, loc="lower left", bbox_to_anchor=(0, 1.01),
                  borderaxespad=0, alignment="left", ncols=len(names), fontsize=8,
                  handlelength=1.4, handletextpad=0.45, columnspacing=1.0)
    axes[0].set_yscale("log")
    if panel["max"].max() < 25 * panel["min"].min():
        ax = axes[0]
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(math.inf, math.inf)))
    axes[0].set_ylabel("Geometric mean time per call (s)")
    fig.legend(handles=[_range_key(axes[0])], loc="outside lower center", fontsize=8)
    paths += plotting.save_figure(fig, dest / "e10_checkers_vs_m")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
