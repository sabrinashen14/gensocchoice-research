"""Which completion preserves welfare or coverage, and where does the loss arise?

Sections 4.1.1 and 4.3.1 and the discussion of two-stage algorithms. Draw 60
independent elections per cell with 100 voters, 16 candidates and six seats.
The unstructured group pools impartial culture (p=.1, .2 and .4), a balanced
three-party list (flip rate .1), and two-dimensional Euclidean (radius .3).
The polarized model party_list_skewed draws voter blocs with probabilities
.50/.30/.20 and flips each approval independently, at rates .05 and .15 in
separate cells. Quick uses three draws per cell, 40 voters, 12 candidates and
four seats, with only the .05 polarized cell.
Seed = 500000 + 1000 * cell index + replicate (both zero-based). Compare every
rule on the same election. Random completion uses seed + 1000000 for all bases.

Each completion row in trials.csv records a partial committee W0 from GreedyCC,
GJCR or MES, its promised axiom verdict, j=|W0|, x=j/k, its size-k extension W,
and JR and EJR+ for W as 0/1 verdicts. sw counts all approvals of winners and
cov counts represented voters.
Each share is the score of W divided by its exact unconstrained optimum O.
CC extensions maximize coverage and use welfare to break ties. AV extensions
maximize welfare. Sequential CC breaks ties in new coverage by approval score.
Seq-PAV, seq-Phragmén and random provide the other extensions.

Each loss row is one election, first stage and objective. Let Q be the best
size-k score subject to JR for GreedyCC or EJR+ for GJCR and MES, H the best
score of a size-k extension of W0, and V the score of its default extension
(AV for welfare, seq-CC for coverage). The price, first-stage and completion
losses are (O-Q)/O, (Q-H)/O and (H-V)/O. Their total is 1-V/O. If O=0 all
scores are optimal, shares are one and losses zero. Fractions and scores are
retained. For CC we test cov*k² >= O*(k²-j*k+j²). For GJCR+AV and MES+AV
we test (k*sw+d*O)² >= 4*k*O², exactly equivalent to sw/O >= 2/sqrt(k)-d/k,
where d is one and two, respectively.

summary.csv gives successful-instance counts, means, sample SDs, extrema and
95% intervals (Student t for continuous values, Wilson for binary verdicts).
Each model_group loss summary averages each component and x once per election,
first stage and objective. Cells carry equal weight within each model group.
With one observation, a sample SD and a t interval are undefined. The manifest
records the seeds, source hashes, timing and bound checks. In the stacked bars,
the columns compare the two groups on separate scales. Rows show welfare and
coverage, and the whisker is the 95% interval of the paired total. Small bars
are labeled with their mean total. In the CC scatter each point is an election
at its actual first-stage share. Marked means have 95% intervals, and the
curves give the Brill–Peters and uniform lower
bounds. The completion figure shows paired welfare and coverage means, with
marginal 95% intervals. Both figures use a row per model group and a column
per first stage. Marker shape identifies the completion. An open square
distinguishes sequential from exact CC.
"""

from fractions import Fraction
from functools import cache
from pathlib import Path
from time import time

import numpy as np
import pandas as pd

from method.core import constraint, get_rule
from method.objectives.basic import cov, sw
from method.rules.completion import complete
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.experiments import e04_thiele_interpolation
from synthetic_exp.experiments.e04_thiele_interpolation import (
    _SOURCES, _audit, _checks, _cpu_seconds, _fraction_fields, _instance, _json,
    _keep_counterexample, _optimum, _record_status, _share, _summarize, _write_summary,
)

EXPERIMENT = "e05"
PRESETS = {
    "quick": dict(n=40, m=12, k=4, repetitions=3, polarized_noise=(.05,)),
    "paper": dict(n=100, m=16, k=6, repetitions=60, polarized_noise=(.05, .15)),
}
CELLS = (
    ("impartial_culture", {"p": .1}), ("impartial_culture", {"p": .2}),
    ("impartial_culture", {"p": .4}), ("party_list", {"parties": 3, "noise": .1}),
    ("euclidean_2d", {"dim": 2, "radius": .3}),
)
MODEL_GROUPS = {"unstructured": "Unstructured profiles", "polarized": "Polarized party lists"}
BASES = {"greedy_cc": "jr", "gjcr": "ejr+", "mes": "ejr+"}
COMPLETIONS = ("av", "seq_cc", "cc", "seq_pav", "seq_phragmen", "random")
DEFAULTS = {"sw": "av", "cov": "seq_cc"}
LOSSES = ("price_loss", "first_stage_loss", "completion_loss")
CHECKS = ("axiom_preserved", "coverage_bound_met", "welfare_bound_met", "loss_identity_met")
_RATIOS = ("x", "sw_share", "cov_share", "coverage_bound", *LOSSES, "total_loss")
_TRIAL_COLUMNS = (
    "kind", "model", "model_group", "p", "noise", "replicate", "seed", "completion_seed", "n", "m", "k", "base",
    "axiom", "completion", "objective", "status", "first_stage", "first_stage_size",
    "first_stage_satisfies", "committee",
    "sw", "opt_sw", "cov", "opt_cov", "jr", "ejr+", "opt", "opt_x", "best_completion", "achieved",
    *(column for name in _RATIOS for column in (name, f"{name}_num", f"{name}_den")),
    *CHECKS, "counterexample",
)


def trial(task) -> list[dict]:
    """Compare every completion and decompose each default's loss once per objective."""
    polarized = task["model"] == "party_list_skewed"
    instance = _instance({**task, "model": "party_list"} if polarized else task)
    k = instance.k
    common = {key: task[key] for key in ("model", "replicate", "seed", "n", "m", "k")}
    common.update(model_group="polarized" if polarized else "unstructured",
                  p=task["model_params"].get("p"), noise=task["model_params"].get("noise"),
                  completion_seed=task["seed"] + 1000000)
    checks = cache(lambda committee: _checks(instance, committee))

    @cache
    def partial(base):
        return get_rule(base)(instance)

    @cache
    def extension(base, method):
        return complete(instance, partial(base), method=method, seed=common["completion_seed"])

    @cache
    def stage_data(base):
        committee = partial(base)
        return {"first_stage": _json(committee), "first_stage_size": len(committee),
                "first_stage_satisfies": int(checks(committee)[task["bases"][base]].satisfied),
                **_fraction_fields("x", Fraction(len(committee), k))}

    @cache
    def optimum(objective, axiom=None):
        constraints = (constraint(axiom),) if axiom else ()
        return _optimum(instance, objective, constraints).value

    @cache
    def scores(committee):
        return {"sw": sw(instance, committee), "cov": cov(instance, committee)}

    rows = []
    for base, axiom in task["bases"].items():
        for method in task["completions"]:
            row = {**common, "base": base, "axiom": axiom, "kind": "completion", "completion": method}
            with _record_status(row):
                row.update(stage_data(base))
                committee = extension(base, method)
                row["committee"] = _json(committee)
                for name, value in scores(committee).items():
                    best = optimum(name)
                    row.update({name: value, f"opt_{name}": best})
                    row.update(_fraction_fields(f"{name}_share", _share(value, best)))
                row.update({name: int(result.satisfied) for name, result in checks(committee).items()})
                row["axiom_preserved"] = bool(row["first_stage_satisfies"] and row[axiom])
                if method == "cc":
                    j = row["first_stage_size"]
                    numerator = k**2 - j*k + j**2
                    row.update(_fraction_fields("coverage_bound", Fraction(numerator, k**2)))
                    row["coverage_bound_met"] = row["cov"] * k**2 >= row["opt_cov"] * numerator
                if method == "av" and base in ("gjcr", "mes"):
                    d = 1 if base == "gjcr" else 2
                    row["welfare_bound_met"] = (k*row["sw"] + d*row["opt_sw"])**2 >= 4*k*row["opt_sw"]**2
                _keep_counterexample(instance, row, CHECKS)
            rows.append(row)

        for objective, default in task["defaults"].items():
            row = {**common, "base": base, "axiom": axiom, "kind": "loss",
                   "objective": objective, "completion": default}
            with _record_status(row):
                row.update(stage_data(base))
                committee = extension(base, default)
                row["committee"] = _json(committee)
                achieved = scores(committee)[objective]
                opt, opt_x = optimum(objective), optimum(objective, axiom)
                exact_method = "av" if objective == "sw" else "cc"
                best = scores(extension(base, exact_method))[objective]
                row.update(opt=opt, opt_x=opt_x, best_completion=best, achieved=achieved)
                gaps = (opt - opt_x, opt_x - best, best - achieved)
                losses = [Fraction(gap, opt) if opt else Fraction(0) for gap in gaps]
                total = 1 - _share(achieved, opt)
                for name, loss in zip(LOSSES, losses):
                    row.update(_fraction_fields(name, loss))
                row.update(_fraction_fields("total_loss", total))
                row["loss_identity_met"] = min(losses) >= 0 and sum(losses) == total
                _keep_counterexample(instance, row, CHECKS)
            rows.append(row)
    return rows


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    """Write completion and loss observations, their summaries, and provenance."""
    config = PRESETS[preset]
    started, cpu = time(), _cpu_seconds()
    out = fresh_output_dir(out_dir if out_dir is not None else results_dir(EXPERIMENT, preset), force=force)
    design = {**config, "bases": BASES, "completions": COMPLETIONS, "defaults": DEFAULTS}
    polarized_cells = [("party_list_skewed", {"parties": 3, "weights": (.5, .3, .2), "noise": noise})
                       for noise in config["polarized_noise"]]
    cells = [*CELLS, *polarized_cells]
    tasks = [{**design, "model": model, "model_params": params, "replicate": rep,
              "seed": 500000 + 1000 * i + rep} for i, (model, params) in enumerate(cells)
             for rep in range(config["repetitions"])]
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows, columns=_TRIAL_COLUMNS)
    frame = pd.DataFrame(rows, columns=_TRIAL_COLUMNS)
    grouped = frame.assign(model="pooled", p=None, noise=None)
    summaries = []
    for scope, observations in (("cell", frame), ("model_group", grouped),
                                ("pooled", grouped.assign(model_group="all"))):
        keys = ["kind", "model", "model_group", "p", "noise", "k", "base", "completion"]
        outcomes = observations.loc[observations.kind.eq("completion")]
        losses = observations.loc[observations.kind.eq("loss")]
        for part, metrics, groups in (
            (outcomes, ("first_stage_size", "x", "sw_share", "cov_share", "jr", "ejr+"), keys),
            (losses, (*LOSSES, "total_loss", "x"), [*keys, "objective"]),
        ):
            stats = _summarize(part, groups, metrics, binary=("jr", "ejr+"),
                               unit=("x", "sw_share", "cov_share", *LOSSES, "total_loss"))
            summaries.append(stats.assign(aggregation=scope))
        if scope != "cell":
            cc = outcomes.loc[outcomes.completion.eq("cc")]
            stats = _summarize(cc, ["kind", "model", "model_group", "base", "completion", "first_stage_size", "k"],
                               ["cov_share"], unit=("cov_share",))
            summaries.append(stats.assign(aggregation="by_size" if scope == "pooled" else "model_group_by_size"))
    _write_summary(out, summaries)
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params={**design, "cells": cells},
                   seeds=[t["seed"] for t in tasks], started=started,
                   sources=[__file__, e04_thiele_interpolation.__file__, *_SOURCES],
                   extra={"workers": workers, "core_seconds": _cpu_seconds() - cpu,
                          "checks": _audit(rows, CHECKS)})
    return out


def _whiskers(points):
    return np.maximum(0, [points["mean"] - points["ci_low"], points["ci_high"] - points["mean"]])


def _plot_losses(losses, groups):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(2, len(groups), figsize=(3.55 * len(groups) + .4, 4.7),
                             sharex=True, sharey="col", squeeze=False)
    positions = np.arange(len(BASES))
    details = {"unstructured": "five original cells pooled", "polarized": "50/30/20 blocs"}
    for column, group in enumerate(groups):
        column_data = losses.loc[losses.model_group.eq(group)]
        top = axes[0, column]
        top.xaxis.set_label_position("top")
        top.set_xlabel(f"{MODEL_GROUPS[group]} ({details[group]})", labelpad=6)
        total_intervals = []
        for row, objective in enumerate(DEFAULTS):
            ax = axes[row, column]
            values = column_data.loc[column_data.objective.eq(objective)].set_index(["metric", "base"])
            bottom = np.zeros(len(BASES))
            for name, color in zip(LOSSES, plotting.PALETTE):
                means = values.reindex([(name, base) for base in BASES])["mean"].to_numpy()
                ax.bar(positions, means, width=.64, bottom=bottom, color=color,
                       label=plotting.display_name(name).capitalize())
                bottom += means
            totals = values.reindex([("total_loss", base) for base in BASES])
            total_intervals.append(totals)
            ax.errorbar(positions, totals["mean"], yerr=_whiskers(totals), fmt="none", capsize=3,
                        elinewidth=1.3, color=plotting.NEUTRAL_DARK, label="95% CI for total")
            ax.set_xticks(positions, [plotting.display_name(base) for base in BASES])
            if column == 0:
                ax.set_ylabel(f"{plotting.display_name(objective).capitalize()} loss\n(% of optimum)")
        # Include both objectives and their intervals before setting this column's scale.
        top.set_ylim(bottom=0)
        top.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        top.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        for ax, totals in zip(axes[:, column], total_intervals):
            upper = totals["ci_high"].fillna(totals["mean"])
            for pos, mean, high in zip(positions, totals["mean"], upper):
                if high < .15 * top.get_ylim()[1]:
                    ax.annotate(f"{100 * mean:.2g}%", (pos, high), xytext=(0, 3),
                                textcoords="offset points", ha="center", va="bottom",
                                color=plotting.NEUTRAL_DARK, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=8)
    return fig


def _stage_grid(groups, ylabel):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(groups), len(BASES), figsize=(8.2, .9 + 2.15 * len(groups)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, base in zip(axes[0], BASES):
        key = Patch(color=plotting.color_for(base), label=plotting.display_name(base))
        ax.legend(handles=[key], loc="lower center", bbox_to_anchor=(.5, 1), borderaxespad=0,
                  handlelength=1.1, fontsize=8)
    for ax, group in zip(axes[:, 0], groups):
        ax.set_ylabel(MODEL_GROUPS[group])
    fig.supylabel(ylabel, fontsize=9)
    return fig, axes


def _plot_coverage(trials, stats, groups):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    fig, axes = _stage_grid(groups, "Coverage share of optimum")
    cc = trials.loc[trials.status.eq("ok") & trials.kind.eq("completion") & trials.completion.eq("cc")]
    x = np.linspace(0, 1, 201)
    ticks = sorted({Fraction(j, int(k)) for k in trials.k.unique() for j in range(k + 1)})
    for group, row in zip(groups, axes):
        for ax, base in zip(row, BASES):
            points = cc.loc[cc.model_group.eq(group) & cc.base.eq(base)]
            color, marker = plotting.color_for(base), plotting.marker_for(base)
            curve, = ax.plot(x, x*x - x + 1, **plotting.THEORY_STYLE)
            uniform = ax.axhline(.75, **plotting.THEORY_STYLE)
            ax.scatter(points.x, points.cov_share, color=color, marker=marker, s=15, linewidths=0, alpha=.4)
            means = stats.loc[stats.model_group.eq(group) & stats.base.eq(base)].sort_values("first_stage_size")
            ax.errorbar(means.first_stage_size / means.k, means["mean"], yerr=_whiskers(means),
                        fmt=marker, markersize=4.5, markerfacecolor="none", markeredgewidth=1.3,
                        capsize=3, elinewidth=1.3, color=color)
    first = axes[0, 0]
    first.set_xlim(-.05, 1.05)
    first.set_ylim(min(.735, first.get_ylim()[0]), 1.025)
    first.set_xticks([float(v) for v in ticks], [str(v) for v in ticks])
    first.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.supxlabel("First-stage seats / committee size", fontsize=9)
    neutral = plotting.NEUTRAL_DARK
    point = Line2D([], [], marker=marker, linestyle="none", color=neutral, alpha=.5)
    mean = Line2D([], [], marker=marker, linestyle="none", color=neutral, markerfacecolor="none")
    fig.legend([point, mean, curve, uniform], ["Election", "Mean with 95% CI",
               "Brill–Peters $1-x+x^2$", "Uniform bound $3/4$"], loc="outside upper center", ncol=4, fontsize=8)
    return fig


def _plot_completions(outcomes, groups):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = _stage_grid(groups, "Welfare share of optimum")
    for group, row in zip(groups, axes):
        for ax, base in zip(row, BASES):
            values = outcomes.loc[outcomes.model_group.eq(group) & outcomes.base.eq(base)]
            values = values.set_index(["completion", "metric"])
            color = plotting.color_for(base)
            for method in COMPLETIONS:
                pair = values.reindex([(method, "cov_share"), (method, "sw_share")])
                x, y = pair["mean"]
                errors = _whiskers(pair)
                ax.errorbar(x, y, xerr=errors[:, :1], yerr=errors[:, 1:], fmt="none",
                            color=color, alpha=.5, elinewidth=.9, capsize=2)
                face = "none" if method == "seq_cc" else color
                ax.plot(x, y, marker=plotting.marker_for(f"{base}+{method}"), linestyle="none",
                        color=color, markerfacecolor=face, markersize={"seq_cc": 8, "cc": 4.5}.get(method, 6),
                        markeredgewidth=1.3, zorder=3)
    neutral = plotting.NEUTRAL_DARK
    legend = [Line2D([], [], marker=plotting.marker_for(f"greedy_cc+{method}"), linestyle="none", color=neutral,
                     markerfacecolor="none" if method == "seq_cc" else neutral, label=plotting.display_name(method))
              for method in COMPLETIONS]
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    axes[0, 0].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.supxlabel("Coverage share of optimum", fontsize=9)
    fig.legend(handles=legend, loc="outside upper center", ncol=len(legend), fontsize=8)
    return fig


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Render the three figures from CSVs, including each successful CC extension."""
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    target = Path(fig_dir) if fig_dir is not None else out / "figures"
    trials, data = read_table(out / "trials.csv"), read_table(out / "summary.csv")
    data = data.loc[data.status.eq("ok")]
    if "model_group" in trials:
        groups = [group for group in MODEL_GROUPS if trials.model_group.eq(group).any()]
        pooled = data.loc[data.aggregation.eq("model_group")]
        by_size = data.loc[data.aggregation.eq("model_group_by_size")]
    else:
        # Earlier runs contain only the five original cells.
        groups = ["unstructured"]
        trials = trials.assign(model_group="unstructured")
        pooled = data.loc[data.aggregation.eq("pooled")].assign(model_group="unstructured")
        by_size = data.loc[data.aggregation.eq("by_size")].assign(model_group="unstructured")
    plotting.apply_style()
    figures = (
        ("loss_decomposition", _plot_losses(pooled.loc[pooled.kind.eq("loss")], groups)),
        ("coverage_vs_first_stage", _plot_coverage(trials, by_size, groups)),
        ("completions", _plot_completions(pooled.loc[pooled.kind.eq("completion")], groups)),
    )
    paths = []
    for slug, fig in figures:
        paths.extend(plotting.save_figure(fig, target / f"{EXPERIMENT}_{slug}"))
        plt.close(fig)
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
