"""How robust are approval rules to ballot errors? Evidence for the conclusion.

A rule sees one perturbed profile and its elected committee W is evaluated on
the original ballots. Party list uses four parties with intrinsic flip rate
0.05, Euclidean uses radius 0.25 in the unit square, and impartial culture
uses approval probability 0.15. Seed = 90000 + 1000 * model index + replicate,
in that order. Paper uses 40 independent profiles per model, (n,m,k)=(400,30,8).
It flips each approval entry with probability 0, .01, .02, .05, .1, .2 or .3,
or uniformly truncates each ballot at 1, 2, 3, 5 or 8 approvals or leaves it
uncapped. Quick uses three profiles per model, (100,14,4), flips 0 and .1,
and cap 2 or none. Levels and rules share the same random draws within a
profile and perturbation family. The flip and truncation seeds are recorded.

For each of the eight rules, welfare share is sw(W) / max sw (1 if both are
zero), coverage fraction is cov(W) / n, and overlap is |W intersect W_clean| / k.
JR and EJR+ are zero-one verdicts on the true profile. Their degrees maximize
respectively unrepresented supporters times k/n, and supporters of an unelected
candidate with utility below ell times k/(ell*n), over candidates and ell.
A degree of one or larger violates its axiom. W_clean uses the same rule and
tie breaking on the original ballots.

trials.csv stores each elected and clean committee, verdicts and exact ratios.
summary.csv gives each configuration's count, mean, sample SD, extrema and
pointwise 95% intervals (Wilson for verdicts, Student t for continuous means).
The manifest records seeds, versions and source hashes. noise_ejr_plus shows
the fraction satisfying EJR+ as flip probability rises in each model.
noise_degree shows the mean degree against its individual violation threshold.
noise_objectives pools all profiles to show welfare share and coverage fraction.
truncation plots pooled EJR+ satisfaction and welfare share with no cap last.
"""
from collections import Counter
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
from statistics import NormalDist
from time import time

from method.axioms.endogenous import check_ejr_plus, check_jr
from method.core import InfeasibleError, TooLargeError, UndecidedError, get_rule
from method.objectives.basic import cov, sw
from method.optimize.brute import best_committee
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table,
                                  results_dir, run_trials, write_manifest, write_table)
from synthetic_exp.generators.perturb import flip_noise, truncate_ballots
from synthetic_exp.generators.random_models import euclidean, impartial_culture, party_list

EXPERIMENT = "e09"
MODELS = {
    "party_list": (party_list, {"parties": 4, "noise": 0.05}),
    "euclidean_2d": (euclidean, {"dim": 2, "radius": 0.25}),
    "impartial_culture": (impartial_culture, {"p": 0.15}),
}
RULES = ("av", "seq_cc", "seq_pav", "greedy_cc+av", "gjcr+av", "mes+av",
         "mes+phragmen", "seq_phragmen")
METRICS = ("sw_share", "coverage_fraction", "jr", "ejr_plus", "jr_degree", "ejr_plus_degree", "overlap")
GROUP_KEYS = ("model", "rule", "perturbation", "eps", "max_length")
SUMMARY_COLUMNS = (*GROUP_KEYS, "metric", "count", "mean", "std", "min", "max", "ci_low", "ci_high", "status")
PRESETS = {
    "quick": dict(n=100, m=14, k=4, repetitions=3, eps=(0, 0.1), caps=(2, None)),
    "paper": dict(n=400, m=30, k=8, repetitions=40, eps=(0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3),
                  caps=(1, 2, 3, 5, 8, None)),
}
ERRORS = {TooLargeError: "too_large", UndecidedError: "undecided", InfeasibleError: "infeasible"}


def _number(name, ratio):
    return {name: float(ratio), name + "_num": ratio.numerator, name + "_den": ratio.denominator}


def _observations(true, task):
    for eps in task["eps"]:
        seed = task["flip_seed"]
        yield (dict(perturbation="flip", eps=eps, max_length=None, perturbation_seed=seed),
               flip_noise(true, eps=eps, seed=seed))
    for cap in task["caps"]:
        seed = task["truncation_seed"]
        yield (dict(perturbation="truncate", eps=None, max_length="none" if cap is None else cap,
                    perturbation_seed=seed),
               truncate_ballots(true, max_length=true.m if cap is None else cap, seed=seed))


def trial(task) -> list[dict]:
    """Pair every noisy outcome with its own rule's clean outcome on one profile."""
    model = task["model"]
    true = MODELS[model][0](task["n"], task["m"], task["k"], seed=task["seed"], **task["model_params"])
    base = dict(model=model, replicate=task["replicate"], seed=task["seed"], n=true.n, m=true.m, k=true.k)

    @cache
    def clean_committee(rule):
        return true.committee(get_rule(rule)(true), size=true.k)

    @cache
    def optimal_sw():
        result = best_committee(true, "sw", lexicographic=False)
        if not result.feasible:
            raise InfeasibleError("Unconstrained welfare")
        return result.value

    @cache
    def evaluate(committee):
        welfare, covered, best = sw(true, committee), cov(true, committee), optimal_sw()
        scores = dict(sw=welfare, optimal_sw=best, cov=covered)
        scores.update(_number("sw_share", Fraction(welfare, best) if best else Fraction(1)),
                      **_number("coverage_fraction", Fraction(covered, true.n)))
        for name, check in (("jr", check_jr), ("ejr_plus", check_ejr_plus)):
            result = check(true, committee)
            if result.satisfied is None:
                raise UndecidedError(name)
            scores[name] = int(result.satisfied)
            # Removing k/n leaves count/ell with ell <= k, uniquely recoverable here.
            scale = Fraction(true.k, true.n)
            degree = (Fraction(result.degree) / scale).limit_denominator(true.k) * scale
            scores.update(_number(name + "_degree", degree))
        return scores

    rows = []
    for perturbation, observed in _observations(true, task):
        for rule in task["rules"]:
            row = dict(base, **perturbation, rule=rule, status="ok")
            try:
                clean = clean_committee(rule)
                committee = true.committee(get_rule(rule)(observed), size=true.k)
                common = len(set(committee).intersection(clean))
                row.update(committee=json.dumps(committee), clean_committee=json.dumps(clean),
                           **_number("overlap", Fraction(common, true.k)), **evaluate(committee))
            except tuple(ERRORS) as exc:
                row["status"] = ERRORS[type(exc)]
            rows.append(row)
    return rows


def _tasks(preset):
    params = PRESETS[preset]
    tasks = []
    for j, (model, (_, options)) in enumerate(MODELS.items()):
        for i in range(params["repetitions"]):
            seed = 90000 + 1000 * j + i
            tasks.append(dict(model=model, model_params=options, rules=RULES, replicate=i, seed=seed,
                              flip_seed=100 * seed + 1, truncation_seed=100 * seed + 2,
                              **{k: params[k] for k in ("n", "m", "k", "eps", "caps")}))
    return tasks


def _summarize(rows):
    import numpy as np
    import pandas as pd
    from scipy.stats import t

    raw = pd.DataFrame(rows)
    valid = raw.loc[raw.status.eq("ok")]
    if valid.empty:
        return []
    data = pd.concat([valid, valid.assign(model="pooled")])
    keys = list(GROUP_KEYS)
    data = data.melt(id_vars=keys, value_vars=METRICS, var_name="metric")
    groups = data.groupby(keys + ["metric"], sort=False, dropna=False).value
    result = groups.agg(["count", "mean", "std", "min", "max"]).reset_index()
    n, p = result["count"], result["mean"]
    half = t.ppf(0.975, n - 1) * result["std"] / np.sqrt(n)
    result["ci_low"], result["ci_high"] = (p - half).clip(lower=0), p + half
    shares = result.metric.isin(("coverage_fraction", "sw_share", "overlap"))
    result.loc[shares, "ci_high"] = result.loc[shares, "ci_high"].clip(upper=1)
    binary = result.metric.isin(("jr", "ejr_plus"))
    z = NormalDist().inv_cdf(0.975)
    center = p[binary] + z**2 / (2 * n[binary])
    half = z * np.sqrt(p[binary] * (1 - p[binary]) / n[binary] + z**2 / (4 * n[binary]**2))
    scale = 1 + z**2 / n[binary]
    result.loc[binary, "ci_low"] = np.minimum(p[binary], ((center - half) / scale).clip(lower=0))
    result.loc[binary, "ci_high"] = np.maximum(p[binary], ((center + half) / scale).clip(upper=1))
    result["status"] = "ok"
    return result.astype(object).where(result.notna(), None).to_dict("records")


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started = time()
    out = fresh_output_dir(out_dir if out_dir is not None else results_dir(EXPERIMENT, preset), force=force)
    tasks = _tasks(preset)
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", _summarize(rows), columns=SUMMARY_COLUMNS)
    params = dict(PRESETS[preset], models={m: p for m, (_, p) in MODELS.items()}, rules=RULES)
    seeds = [{k: task[k] for k in ("model", "replicate", "seed", "flip_seed", "truncation_seed")}
             for task in tasks]
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params=params, seeds=seeds, started=started,
                   sources=[__file__, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
                            "synthetic_exp/plotting.py"],
                   extra=dict(workers=workers, statuses=dict(Counter(row["status"] for row in rows))))
    return out


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt
    from synthetic_exp import plotting as style

    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    data = data.loc[data.status.eq("ok")]
    style.apply_style()
    paths = []

    def draw(ax, frame, xcol):
        if frame.empty:
            ax.text(0.5, 0.5, "No decided trials", transform=ax.transAxes, ha="center")
            return
        grid = frame.pivot(index=xcol, columns="rule", values=["mean", "ci_low", "ci_high"])
        coincident = len(grid["mean"].columns) == len(RULES) and all(
            grid[key].nunique(axis=1, dropna=False).eq(1).all() for key in ("mean", "ci_low", "ci_high"))
        for i, rule in enumerate(RULES):
            rows = frame.loc[frame.rule.eq(rule)].sort_values(xcol)
            if rows.empty:
                continue
            x, y = rows[xcol].to_numpy(), rows["mean"].to_numpy()
            color = style.color_for(rule)
            # Different marker positions keep coincident curves visible at their measured x values.
            ax.plot(x, y, color=color, linestyle=style.linestyle_for(rule), label=style.display_name(rule),
                    marker=style.marker_for(rule), markersize=3.8, linewidth=1.35,
                    markevery=(i % len(x), len(x)))
            if not coincident or i == 0:
                ax.fill_between(x, rows.ci_low, rows.ci_high, color=style.color_for("pooled") if coincident else color,
                                alpha=0.12 if coincident else 0.085, linewidth=0)
        if coincident:
            ax.text(0.5, 0.14, "All eight rules coincide", transform=ax.transAxes, ha="center", fontsize=8)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)

    def finish(fig, ax, slug):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4 if len(handles) <= 8 else 3,
                   columnspacing=1.1, handlelength=2.3, fontsize=8)
        paths.extend(style.save_figure(fig, dest / (EXPERIMENT + "_" + slug)))
        plt.close(fig)

    flips = data.loc[data.perturbation.eq("flip")]
    ticks = sorted(flips.eps.unique())
    if len(ticks) > 4:
        ticks = [x for x in ticks if x == 0 or x >= 0.1]
    for metric, slug, ylabel in (("ejr_plus", "noise_ejr_plus", "Share satisfying EJR+"),
                                 ("ejr_plus_degree", "noise_degree", "Mean EJR+ degree")):
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(style.DOUBLE_COLUMN[0], 3.45))
        for ax, model in zip(axes, MODELS):
            frame = flips.loc[flips.model.eq(model) & flips.metric.eq(metric)]
            draw(ax, frame, "eps")
            ax.set_xticks(ticks)
            ax.set_xlabel(f"Flip probability $\\varepsilon$\n{style.display_name(model)}")
            if metric == "ejr_plus":
                ax.set_ylim(-0.035, 1.055)
            else:
                ax.axhline(1, label="Violation threshold", **style.THEORY_STYLE)
        axes[0].set_ylabel(ylabel)
        finish(fig, axes[0], slug)

    objectives = (("sw_share", "Welfare / optimal welfare"), ("coverage_fraction", "Covered voters / voters"))
    pooled = flips.loc[flips.model.eq("pooled")]
    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE_COLUMN[0], 3.1))
    for ax, (metric, ylabel) in zip(axes, objectives):
        draw(ax, pooled.loc[pooled.metric.eq(metric)], "eps")
        ax.set(xlabel="Flip probability $\\varepsilon$", ylabel=ylabel)
    finish(fig, axes[0], "noise_objectives")

    trunc = data.loc[data.perturbation.eq("truncate") & data.model.eq("pooled")].copy()
    caps = sorted(trunc.max_length.unique(), key=lambda cap: float("inf") if str(cap) == "none" else int(cap))
    trunc["cap_position"] = trunc.max_length.map({cap: i for i, cap in enumerate(caps)})
    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE_COLUMN[0], 3.1))
    for ax, (metric, ylabel) in zip(axes, (("ejr_plus", "Share satisfying EJR+"), objectives[0])):
        draw(ax, trunc.loc[trunc.metric.eq(metric)], "cap_position")
        ax.set(xlabel="Ballot length cap (approvals)", ylabel=ylabel, xticks=range(len(caps)), xticklabels=caps)
        if metric == "ejr_plus":
            ax.set_ylim(-0.035, 1.055)
    finish(fig, axes[0], "truncation")
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
