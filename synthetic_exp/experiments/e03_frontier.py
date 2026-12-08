"""What do JR and EJR+ remove from the welfare–coverage frontier?

For Sections 4.2.1 and 4.3.1, draw n=60, m=14, k=5 elections from impartial
culture (p=.2), 2D Euclidean (radius .3), four equally likely parties (flip
probability .1), resampling (p=.2, phi=.5), and Party list, cohesive (three
parties, weights .5/.3/.2, flip probability .02). Quick uses three and
paper uses 100 replicates per model. Seed
3,000,000 + 1,000j + r identifies model j in this order and replicate r (both
zero-based). Each instance is shared by every rule and constraint.

Let S and C be the unconstrained maximum welfare and coverage. At each exact
floor a=0, 1/20, ..., 1, a curve reports max sw(W)/S over size-k committees
with cov(W) >= aC satisfying the specified constraint. An unattainable floor
has status infeasible. Frontier size counts distinct nondominated (sw,cov)
pairs. A rule's shares are sw(W)/S and cov(W)/C. Its welfare gap is
(max{sw(V): cov(V) >= cov(W)} - sw(W))/S. A zero optimum has share one
and zero gap. Exact Pareto membership is also stored: a zero-gap committee
can be dominated by a higher-coverage committee with equal welfare. JR and
EJR+ indicators report the respective checker's verdict.

trials.csv contains curve, frontier and rule observations. summary.csv gives
counts, means, sample standard deviations, extrema and pointwise 95% Student t
intervals across successful instances at each configuration, clipped to the
metric's range. example_points.csv and example_frontiers.csv give all committees
and all three exact frontiers for the first impartial-culture election. The
manifest records the model parameters, seeds, versions and source hashes.

tradeoff_curves shows mean attainable welfare as the coverage requirement rises.
rules places each rule's mean shares and marginal 95% intervals against the
mean unconstrained curve, whose horizontal coordinate is a coverage requirement.
frontier_example uses raw voter and approval counts. The steps show maximum
attainable welfare up to each frontier point's coverage. Concentric markers
identify tied means. In the raw example, spokes join tied rules to their
common outcome. Curves use different line
widths and staggered marks to show where constraints give identical results.
"""
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
from time import time

import numpy as np
import pandas as pd

from method.axioms.endogenous import check_all
from method.core import UndecidedError, constraint, get_rule
from method.objectives.basic import cov, sw
from method.optimize.brute import best_committee
from method.optimize.frontier import pareto_frontier, tradeoff_curve
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from .e02_average_price import PARTY_MODELS, _ERRORS, _draw_instance, _model_name, _records, _statistics


EXPERIMENT = "e03"
MODELS = {
    "impartial_culture": {"p": 0.2}, "euclidean_2d": {"dim": 2, "radius": 0.3},
    "party_list": {"parties": 4, "noise": 0.1}, "resampling": {"p": 0.2, "phi": 0.5},
    "party_list_cohesive": PARTY_MODELS["party_list_cohesive"],
}
PRESETS = {"quick": {"repetitions": 3}, "paper": {"repetitions": 100}}
CONSTRAINTS = ("none", "jr", "ejr+")
ALPHAS = tuple(Fraction(i, 20) for i in range(21))
RULES = ("av", "cc", "pav", "seq_pav", "seq_cc", "greedy_cc+av", "greedy_cc+cc",
         "gjcr+av", "gjcr+cc", "mes+av", "mes+cc", "mes+phragmen", "seq_phragmen")
_KEYS = ("model", "replicate", "seed", "n", "m", "k")
_UNIT = (0, 1)


def _tasks(preset):
    return [dict(model=model, model_params=params, n=60, m=14, k=5, replicate=r,
                 seed=3_000_000 + 1_000 * j + r, alphas=ALPHAS, constraints=CONSTRAINTS,
                 rules=RULES, example=(j == r == 0))
            for j, (model, params) in enumerate(MODELS.items())
            for r in range(PRESETS[preset]["repetitions"])]


def _share(value, optimum):
    return Fraction(value, optimum) if optimum else Fraction(1)


def _fraction_fields(name, value):
    return {name: float(value), name + "_num": value.numerator, name + "_den": value.denominator}


def _committee_text(committee):
    return json.dumps(committee, separators=(",", ":"))


def _curve_rows(instance, base, specs, frontier, alphas):
    template = dict(base, kind="curve")
    try:
        curve = tradeoff_curve(instance, specs, alphas=alphas, maximize="sw")
    except tuple(_ERRORS) as exc:
        return [dict(template, **_fraction_fields("alpha", a), status=_ERRORS[type(exc)],
                     detail=str(exc)) for a in alphas]
    rows = []
    for a, (_, value) in zip(alphas, curve, strict=True):
        # Recover the exact numerator from the integer frontier at the rational floor.
        reached = max((s for s, c, _ in frontier if c * a.denominator >= base["optimal_cov"] * a.numerator),
                      default=None)
        if math.isnan(value) != (reached is None):
            raise ValueError(f"Curve and frontier disagree about feasibility at {a} for {base}")
        row = dict(template, **_fraction_fields("alpha", a), status="infeasible" if reached is None else "ok")
        if reached is not None:
            row.update(_fraction_fields("sw_share", _share(reached, base["optimal_sw"])))
            row.update(sw_share=value, best_sw_at_floor=reached)
        rows.append(row)
    return rows


def _rule_row(instance, base, name, frontier, pairs):
    committee = instance.committee(get_rule(name)(instance), size=instance.k)
    s, c = sw(instance, committee), cov(instance, committee)
    best = max(w for w, coverage, _ in frontier if coverage >= c)
    gap = Fraction(best - s, base["optimal_sw"]) if base["optimal_sw"] else Fraction(0)
    checks = check_all(instance, committee, axioms=("jr", "ejr+"))
    if any(verdict.satisfied is None for verdict in checks.values()):
        raise UndecidedError(f"JR or EJR+ undecided for {committee}")
    return dict(base, kind="rule", rule=name, committee=_committee_text(committee), sw=s, cov=c,
                best_sw_at_cov=best, on_frontier=int((s, c) in pairs),
                satisfies_jr=int(checks["jr"].satisfied), satisfies_ejr_plus=int(checks["ejr+"].satisfied),
                **_fraction_fields("sw_share", _share(s, base["optimal_sw"])),
                **_fraction_fields("cov_share", _share(c, base["optimal_cov"])),
                **_fraction_fields("sw_gap", gap), status="ok")


def _failed_frontier(base, name, alphas, exc):
    fields = dict(base, constraint=name, status=_ERRORS[type(exc)], detail=str(exc))
    return [dict(fields, kind="frontier"),
            *(dict(fields, kind="curve", **_fraction_fields("alpha", a)) for a in alphas)]


def _measure(instance, task):
    base = {key: task[key] for key in _KEYS}
    alphas = task["alphas"]
    try:
        for obj in ("sw", "cov"):
            base["optimal_" + obj] = best_committee(instance, obj, lexicographic=False).value
    except tuple(_ERRORS) as exc:
        rows = [row for name in task["constraints"] for row in _failed_frontier(base, name, alphas, exc)]
        return rows + [dict(base, kind="rule", rule=name, status=_ERRORS[type(exc)], detail=str(exc))
                       for name in task["rules"]]

    rows = []
    frontiers = {}
    errors = {}
    for name in task["constraints"]:
        specs = () if name == "none" else (constraint(name),)
        try:
            frontier = pareto_frontier(instance, specs)
        except tuple(_ERRORS) as exc:
            errors[name] = exc
            rows.extend(_failed_frontier(base, name, alphas, exc))
            continue
        frontiers[name] = frontier
        fields = dict(base, constraint=name)
        rows.append(dict(fields, kind="frontier", frontier_size=len(frontier),
                         status="ok" if frontier else "infeasible"))
        rows.extend(_curve_rows(instance, fields, specs, frontier, alphas))
        if task["example"]:
            rows.extend(dict(fields, kind="example_frontier", sw=s, cov=c, committee=_committee_text(w),
                             status="ok") for s, c, w in frontier)
    full = frontiers.get("none", [])
    pairs = {(s, c) for s, c, _ in full}
    for name in task["rules"]:
        try:
            if "none" in errors:
                raise errors["none"]
            row = _rule_row(instance, base, name, full, pairs)
        except tuple(_ERRORS) as exc:
            row = dict(base, kind="rule", rule=name, status=_ERRORS[type(exc)], detail=str(exc))
        rows.append(row)
    if task["example"]:
        rows.extend(dict(base, kind="example_point", committee=_committee_text(w), sw=sw(instance, w),
                         cov=cov(instance, w), status="ok") for w in combinations(range(instance.m), instance.k))
    return rows


def trial(task) -> list[dict]:
    """Evaluate all constraints and rules on one seeded profile."""
    return _measure(_draw_instance(task), task)


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    """Write trial measurements, confidence intervals, the example and its provenance."""
    started = time()
    tasks = _tasks(preset)
    out = fresh_output_dir(results_dir(EXPERIMENT, preset) if out_dir is None else out_dir, force=force)
    rows = [row for result in run_trials(trial, tasks, workers=workers) for row in result]
    trials = [r for r in rows if r["kind"] in ("curve", "frontier", "rule")]
    write_table(out / "trials.csv", trials)
    for kind, filename in [("example_point", "example_points"), ("example_frontier", "example_frontiers")]:
        columns = [*_KEYS, "kind", *(["constraint"] if kind == "example_frontier" else []),
                   "committee", "sw", "cov", "optimal_sw", "optimal_cov", "status"]
        write_table(out / (filename + ".csv"), (r for r in rows if r["kind"] == kind), columns=columns)
    frame = pd.DataFrame(trials)
    summaries = []
    for kind, keys, metrics in [
        ("curve", ["constraint", "alpha"], {"sw_share": _UNIT}),
        ("frontier", ["constraint"], {"frontier_size": (0, None)}),
        ("rule", ["rule"], {m: _UNIT for m in ("sw_share", "cov_share", "sw_gap", "on_frontier",
                                                "satisfies_jr", "satisfies_ejr_plus")}),
    ]:
        summaries.append(_statistics(frame[frame.kind == kind], ["kind", "model", *keys], metrics))
    write_table(out / "summary.csv", _records(pd.concat(summaries, ignore_index=True)))
    params = dict(PRESETS[preset], n=60, m=14, k=5, models=MODELS, alphas=ALPHAS, constraints=CONSTRAINTS,
                  rules=RULES, example_seed=tasks[0]["seed"], workers=workers)
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params=params, seeds=[t["seed"] for t in tasks],
                   sources=[__file__, Path(__file__).with_name("e02_average_price.py"), "method",
                            "synthetic_exp/generators", "synthetic_exp/common.py", "synthetic_exp/plotting.py"],
                   started=started)
    return out


def _constraint_style(name):
    key = "unconstrained" if name == "none" else name
    return dict(color=plotting.color_for(key), linestyle=plotting.linestyle_for(key),
                label=plotting.display_name(key))


def _curve(ax, series, name, index, *, reference=False):
    style = _constraint_style(name)
    ax.fill_between(series.alpha, series.sw_share_ci_low, series.sw_share_ci_high, color=style["color"],
                    alpha=0.12, linewidth=0)
    line, = ax.plot(series.alpha, series.sw_share_mean, **style, linewidth=1.3 if reference else 3.5 - 1.15 * index,
                    marker=None if reference else plotting.marker_for(name), markevery=(index, 3), markersize=2.8)
    return line


def _rule_markers(ax, data, x, y, *, intervals):
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy

    handles = {}
    for (cx, cy), tied in data.groupby([x, y], sort=False):
        count = len(tied)
        if count > 1 and not intervals:
            ax.plot(cx, cy, color=plotting.color_for("unconstrained"), marker=plotting.marker_for("unconstrained"),
                    markersize=2.4, zorder=4)
        for j, (_, row) in enumerate(tied.iterrows()):
            name = row.rule
            color = plotting.color_for(name)
            style = dict(color=color, marker=plotting.marker_for(name), linestyle="none", markersize=5.3,
                         markeredgewidth=1.15, markerfacecolor="none" if name.startswith("seq_") else color,
                         label=plotting.display_name(name))
            handles[name] = Line2D([], [], **style)
            transform = ax.transData
            if intervals:
                dx = [[cx - row.cov_share_ci_low], [row.cov_share_ci_high - cx]]
                dy = [[cy - row.sw_share_ci_low], [row.sw_share_ci_high - cy]]
                ax.errorbar(cx, cy, xerr=dx, yerr=dy, fmt="none", ecolor=color, alpha=0.65,
                            elinewidth=0.75, capsize=1.5)
                if j < count - 1:
                    style.update(markersize=5.3 + 2.1 * (count - 1 - j), markerfacecolor="none")
            elif count > 1:
                angle = 2 * math.pi * j / count
                radius = 4 + count
                offset = (radius * math.cos(angle), radius * math.sin(angle))
                ax.annotate("", xy=(cx, cy), xytext=offset, textcoords="offset points",
                            arrowprops=dict(arrowstyle="-", color=color, lw=0.65, shrinkA=0, shrinkB=0))
                transform = offset_copy(transform, fig=ax.figure, x=offset[0], y=offset[1], units="points")
            ax.plot(cx, cy, transform=transform, **style, zorder=5, clip_on=False)
    return handles


def _mean_figure(summary, dest, *, rules):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(9.15, 5.65 if rules else 5.15))
    handles = {}
    rule_rows = summary[(summary.kind == "rule") & (summary.status == "ok")]
    panel_order = ("impartial_culture", "euclidean_2d", "resampling", "party_list", "party_list_cohesive")
    for ax, model in zip(axes.flat, panel_order):
        rows = summary[(summary.kind == "curve") & (summary.model == model)]
        for i, name in enumerate(("none",) if rules else CONSTRAINTS):
            series = rows[rows.constraint == name].sort_values("alpha")
            if series["count"].any():
                handles[name] = _curve(ax, series, name, i, reference=rules)
        if rules:
            markers = rule_rows[rule_rows.model == model]
            handles.update(_rule_markers(ax, markers, "cov_share_mean", "sw_share_mean", intervals=True))
        ax.set_xlabel(_model_name(model) + "\n" +
                      ("Mean coverage (% of optimum)" if rules else "Required coverage (% of optimum)"))
        ax.tick_params(axis="x", labelbottom=True)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean welfare (% of optimum)")
    if rules and not rule_rows.empty:
        low = rule_rows[["cov_share_mean", "cov_share_ci_low"]].min().min()
        left = max(0, low - 0.025)
        ticks = MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]).tick_values(left, 1)
        axes[0, 0].set_xticks([x for x in ticks if left <= x < 1 - 1e-9] + [1])
        axes[0, 0].set_xlim(left, 1.015)
    else:
        axes[0, 0].set_xlim(-0.015, 1.015)
        axes[0, 0].set_xticks(np.linspace(0, 1, 5))
    order = [name for name in (("none", *RULES) if rules else CONSTRAINTS) if name in handles]
    key = axes[1, 2]
    key.set_axis_off()
    key.legend([handles[name] for name in order], [handles[name].get_label() for name in order],
               loc="center", ncol=2 if rules else 1, fontsize=8, columnspacing=0.85, handlelength=1.65)
    paths = plotting.save_figure(fig, dest / ("e03_rules" if rules else "e03_tradeoff_curves"))
    plt.close(fig)
    return paths


def _example_figure(out, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    points = read_table(out / "example_points.csv")
    points = points[points.status == "ok"]
    if points.empty:
        return []
    fronts = read_table(out / "example_frontiers.csv")
    trials = read_table(out / "trials.csv")
    rules = trials[(trials.seed == points.seed.iloc[0]) & (trials.kind == "rule") & (trials.status == "ok")]
    fig, ax = plt.subplots(figsize=(7.35, 4.4))
    cloud = ax.scatter(points["cov"], points.sw, c=plotting.color_for("unconstrained"),
                       marker=plotting.marker_for("unconstrained"), s=9, alpha=0.16, linewidths=0,
                       label="All committees")
    lines = [cloud]
    for i, name in enumerate(CONSTRAINTS):
        f = fronts[(fronts.constraint == name) & (fronts.status == "ok")].sort_values("cov")
        if not f.empty:
            line, = ax.step(f["cov"], f.sw, where="pre", linewidth=4.3 - 1.6 * i, **_constraint_style(name),
                            marker=plotting.marker_for(name), markersize=4.5 - i, markevery=(i % len(f), 3))
            lines.append(line)
    handles = _rule_markers(ax, rules, "cov", "sw", intervals=False)
    lines.extend(handles[name] for name in RULES if name in handles)
    ax.set_xlabel("Coverage (voters approving a committee member)")
    ax.set_ylabel("Social welfare (approvals)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.margins(0.065, 0.09)
    fig.legend(lines, [line.get_label() for line in lines], loc="outside lower center",
               ncol=4, fontsize=8, columnspacing=1.2)
    paths = plotting.save_figure(fig, dest / "e03_frontier_example")
    plt.close(fig)
    return paths


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Plot mean tradeoffs, rule outcomes, and the stored election from CSV files."""
    out = Path(out_dir)
    dest = out / "figures" if fig_dir is None else Path(fig_dir)
    summary = read_table(out / "summary.csv")
    plotting.apply_style()
    return [*_mean_figure(summary, dest, rules=False), *_mean_figure(summary, dest, rules=True),
            *_example_figure(out, dest)]


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
