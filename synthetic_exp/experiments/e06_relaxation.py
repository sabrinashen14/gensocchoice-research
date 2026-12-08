"""How much does tightening endogenous proportionality cost? Section 4 and conclusion.

Parts A, C and D use the same 60 voters, 14 candidates and five seats per profile.
Impartial culture has approval probability 0.2, party list has four parties and
flip probability 0.1, and Euclidean approvals use radius 0.3 in the unit square.
Polarized party lists draw voter blocs with probabilities 0.5, 0.3 and 0.2,
then independently flip ballot entries with probability 0.05 or 0.15.
The three original models use replicate seeds starting at 60000, 61000 and
62000. The two polarized noise levels use independent seeds starting at 63000
and 64000. Quick uses three profiles per configuration at strengths 0, 1/2 and
1 and uses only 0.05 polarized noise. Paper uses 60 per configuration at every
tenth. At strength s a group qualifies for ell seats when its size times k
times s reaches ell times n. Zero gives no entitlement.

Part A measures the exact unrestricted optimum divided by the exact optimum
under JR, EJR or EJR+, for welfare and coverage. Part B repeats this at every
twentieth for JR and EJR+ on Lackner–Skowron(3) and Elkind(8), checking each
price against its family formula. Part C measures the fraction of seats filled
by GreedyCC or GJCR before AV completion and the completed committee's welfare
and coverage divided by their respective unrestricted optima (0/0 gives 1).
Both the partial and completed committees are checked at their own strength.
Part D measures the supremum s* = 1/degree for AV and lexicographically first
exact CC. A finite cutoff is excluded. A zero degree gives infinity. The CSV
stores min(s*, 4), along with separate capping and infinity indicators.

trials.csv contains one row per observation. summary.csv gives means, sample
SDs, extrema and pointwise 95% intervals (Student t for means, Wilson for
proportions). Each price row also gives the count and share of exact unit prices.
The "pooled" group contains the three original models. For party_list_skewed,
a numeric noise value identifies a single level and a blank pools its levels.
The manifest identifies inputs and seeds. price_vs_strength compares mean
welfare and coverage prices in the original pool and the polarized profiles,
using separate column scales. worst_case_steps shows exact, right-continuous
family prices. rules_vs_strength compares first-stage seat and completed
welfare shares for the original pool (top) and polarized lists (bottom).
accidental_strength retains the original pool's empirical CDF of the capped
cutoff. Its last jump includes infinity. The polarized CDFs are in summary.csv.
"""
from collections import Counter
from fractions import Fraction
from functools import cache
import json
import math
from pathlib import Path
from statistics import NormalDist
from time import time

from method.core import (InfeasibleError, TooLargeError, UndecidedError, as_fraction,
                         constraint, get_axiom, get_objective, get_rule,
                         max_justified_seats, meets_quota)
from method.optimize.brute import best_committee
from method.optimize.price import price_exact
from method.rules.completion import complete
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table,
                                  results_dir, run_trials, write_manifest, write_table)
from synthetic_exp.generators.random_models import euclidean, impartial_culture, party_list
from synthetic_exp.generators.worst_case import elkind_coverage, lackner_skowron

EXPERIMENT = "e06"
SKEWED = "party_list_skewed"
MODELS = {
    "impartial_culture": (impartial_culture, {"p": 0.2}),
    "party_list": (party_list, {"parties": 4, "noise": 0.1}),
    "euclidean_2d": (euclidean, {"dim": 2, "radius": 0.3}),
    SKEWED: (party_list, {"parties": 3, "weights": (0.5, 0.3, 0.2)}),
}
AXIOMS = ("jr", "ejr", "ejr+")
STAGES = {"greedy_cc": "jr", "gjcr": "ejr+"}
FAMILIES = {"lackner_skowron": (3, "sw"), "elkind_coverage": (8, "cov")}
FAMILY_GRID = tuple(Fraction(i, 20) for i in range(21))
PRESETS = {
    "quick": dict(n=60, m=14, k=5, repetitions=3, skewed_noise_levels=(0.05,),
                  strengths=(0, Fraction(1, 2), 1)),
    "paper": dict(n=60, m=14, k=5, repetitions=60, skewed_noise_levels=(0.05, 0.15),
                  strengths=tuple(Fraction(i, 10) for i in range(11))),
}
ERRORS = {TooLargeError: "too_large", UndecidedError: "undecided", InfeasibleError: "infeasible"}
SUMMARY_COLUMNS = ("part", "model", "noise", "axiom", "objective", "rule", "strength", "strength_num",
                   "strength_den", "metric", "count", "mean", "std", "min", "max", "ci_low",
                   "ci_high", "price_one_count", "price_one_share", "status")


def _number(name, value):
    if value == math.inf:
        return {name: math.inf, name + "_num": 1, name + "_den": 0}
    value = as_fraction(value)
    return {name: float(value), name + "_num": value.numerator, name + "_den": value.denominator}


def _record(rows, key, measurement, *args):
    row = dict(key, status="ok")
    try:
        row.update(measurement(*args))
    except tuple(ERRORS) as exc:
        row["status"] = ERRORS[type(exc)]
    rows.append(row)


def _price(instance, objective, axiom, strength, expected=None):
    conditions = (constraint(axiom, strength=strength),)
    value = price_exact(instance, objective, conditions)
    result = _number("price", value)
    result["price_is_one"] = int(result["price_num"] == result["price_den"])
    if value == math.inf and not best_committee(instance, objective, conditions).feasible:
        result["status"] = "infeasible"
    if expected is not None:
        result.update(_number("expected_price", expected), matches_theory=int(value == expected))
    return result


def _family_price(instance, model, parameter, axiom, strength):
    k, n = instance.k, instance.n
    if model == "lackner_skowron":
        # Private candidates enter exactly when a singleton earns one seat.
        if meets_quota(1, 1, n, k, strength):
            return Fraction(k * parameter, k - parameter + parameter ** 2)
        return Fraction(1)
    # Coverage needs one common candidate. EJR+ can force more on the shared bloc.
    shared = max(1, max_justified_seats(k, n, k, strength)) if axiom == "ejr+" else 1
    return Fraction(2 * k - 1, 2 * k - shared)


def _accidental(instance, committee, axiom):
    result = get_axiom(axiom)(instance, committee)
    if result.satisfied is None:
        raise UndecidedError(axiom)
    # Removing k/n leaves count/ell with ell <= k, uniquely recoverable here.
    scale = Fraction(instance.k, instance.n)
    degree = (Fraction(result.degree) / scale).limit_denominator(instance.k) * scale
    cutoff = 1 / degree if degree else math.inf
    return dict(_number("degree", degree), **_number("critical_strength", min(cutoff, 4)),
                capped=int(cutoff > 4), infinite=int(not degree), satisfied=int(result.satisfied),
                committee=json.dumps(committee))


def _rule_result(instance, stage, axiom, strength, optimum):
    partial = get_rule(stage)(instance, strength=strength)
    full = complete(instance, partial, method="av")
    spec = constraint(axiom, strength=strength)
    result = dict(partial_committee=json.dumps(partial), committee=json.dumps(full),
                  partial_satisfied=int(spec.holds(instance, partial)),
                  satisfied=int(spec.holds(instance, full)), partial_seats=len(partial))
    result.update(_number("first_stage_share", Fraction(len(partial), instance.k)))
    for objective, metric in (("sw", "welfare_share"), ("cov", "coverage_share")):
        best = optimum(objective)
        score = get_objective(objective)(instance, full)
        result.update(_number(metric, Fraction(score, best) if best else 1))
    return result


def trial(task) -> list[dict]:
    """Measure all strengths on one profile, preserving the pairing between parts."""
    model = task["model"]
    if model in FAMILIES:
        generator = lackner_skowron if model == "lackner_skowron" else elkind_coverage
        instance = generator(task["parameter"])
    else:
        instance = MODELS[model][0](task["n"], task["m"], task["k"],
                                    **task["model_params"], seed=task["seed"])
    key = dict(model=model, noise=task.get("model_params", {}).get("noise"),
               replicate=task["replicate"], seed=task["seed"],
               n=instance.n, m=instance.m, k=instance.k)
    rows = []
    if model in FAMILIES:
        objective = task["objective"]
        for strength in task["strengths"]:
            for axiom in ("jr", "ejr+"):
                expected = _family_price(instance, model, task["parameter"], axiom, strength)
                _record(rows, dict(key, part="B", axiom=axiom, objective=objective,
                                   **_number("strength", strength)),
                        _price, instance, objective, axiom, strength, expected)
        return rows

    @cache
    def optimum(objective):
        result = best_committee(instance, objective, lexicographic=False)
        if not result.feasible:
            raise InfeasibleError(objective)
        return result.value

    for strength in task["strengths"]:
        config = dict(key, **_number("strength", strength))
        for objective in ("sw", "cov"):
            for axiom in AXIOMS:
                _record(rows, dict(config, part="A", objective=objective, axiom=axiom),
                        _price, instance, objective, axiom, strength)
        for stage, axiom in STAGES.items():
            _record(rows, dict(config, part="C", rule=stage + "+av", axiom=axiom),
                    _rule_result, instance, stage, axiom, strength, optimum)

    @cache
    def elected(rule):
        return get_rule(rule)(instance)

    def accidental(rule, axiom):
        return _accidental(instance, elected(rule), axiom)

    for rule in ("av", "cc"):
        for axiom in ("jr", "ejr+"):
            _record(rows, dict(key, part="D", rule=rule, axiom=axiom), accidental, rule, axiom)
    return rows


def _tasks(preset):
    params = PRESETS[preset]
    configurations = [(name, opts) for name, (_, opts) in MODELS.items() if name != SKEWED]
    configurations.extend((SKEWED, dict(MODELS[SKEWED][1], noise=e)) for e in params["skewed_noise_levels"])
    tasks = [dict(model=model, model_params=options, replicate=i, seed=60000 + 1000 * j + i,
                  **{k: params[k] for k in ("n", "m", "k", "strengths")})
             for j, (model, options) in enumerate(configurations)
             for i in range(params["repetitions"])]
    tasks.extend(dict(model=model, parameter=parameter, objective=objective, replicate=0,
                      seed=69000 + j, strengths=FAMILY_GRID)
                 for j, (model, (parameter, objective)) in enumerate(FAMILIES.items()))
    return tasks


def _summarize(rows):
    import numpy as np
    import pandas as pd
    from scipy.stats import t

    raw = pd.DataFrame(rows)
    valid = raw.loc[raw.status.eq("ok")]
    skewed = valid.model.eq(SKEWED)
    original_pool = valid.loc[valid.part.ne("B") & ~skewed].assign(model="pooled", noise=np.nan)
    data = pd.concat([valid, original_pool, valid.loc[skewed].assign(noise=np.nan)])
    metrics = {"A": ("price",), "B": ("price", "matches_theory"),
               "C": ("first_stage_share", "welfare_share", "coverage_share", "partial_satisfied", "satisfied"),
               "D": ("critical_strength", "degree", "satisfied", "capped", "infinite")}
    binary = {"matches_theory", "partial_satisfied", "satisfied", "capped", "infinite", "cutoff_cdf"}
    output = []
    keys = ["part", "model", "noise", "axiom", "objective", "rule", "strength"]
    z = NormalDist().inv_cdf(0.975)

    def add(key, metric, values):
        values = np.asarray(values, dtype=float)
        count, mean = len(values), float(values.mean())
        std = float(values.std(ddof=1)) if count > 1 else None
        if key["part"] == "B":
            std = 0.0
            lo = hi = mean  # A fixed construction has no sampling uncertainty.
        elif metric in binary:
            center = mean + z**2 / (2 * count)
            half = z * math.sqrt(mean * (1 - mean) / count + z**2 / (4 * count**2))
            scale = 1 + z**2 / count
            lo = min(mean, max(0, (center - half) / scale))
            hi = max(mean, min(1, (center + half) / scale))
        elif count == 1:
            lo = hi = None  # One random observation cannot estimate the standard error.
        else:
            half = t.ppf(0.975, count - 1) * std / math.sqrt(count)
            lo, hi = mean - half, mean + half
            lo = max(1 if metric == "price" else 0, lo)
            if metric.endswith("_share"):
                hi = min(1, hi)
            if metric == "critical_strength":
                hi = min(4, hi)
        output.append(dict(key, metric=metric, count=count, mean=mean, std=std,
                           min=values.min(), max=values.max(), ci_low=lo, ci_high=hi, status="ok"))

    for group, frame in data.groupby(keys, dropna=False, sort=False):
        key = {k: None if pd.isna(v) else v for k, v in zip(keys, group)}
        if key["strength"] is not None:
            key.update(strength_num=int(frame.strength_num.iloc[0]), strength_den=int(frame.strength_den.iloc[0]))
        for metric in metrics[key["part"]]:
            if metric == "price":
                ones = int(frame.price_is_one.sum())
                add(dict(key, price_one_count=ones, price_one_share=ones / len(frame)), metric, frame[metric])
            else:
                add(key, metric, frame[metric])
        if key["part"] == "D":
            cutoffs = [Fraction(int(a), int(b)) for a, b in
                       zip(frame.critical_strength_num, frame.critical_strength_den)]
            for x in sorted({Fraction(0), Fraction(4), *cutoffs}):
                add(dict(key, **_number("strength", x)), "cutoff_cdf", [v <= x for v in cutoffs])
    return output


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started = time()
    out = fresh_output_dir(out_dir if out_dir is not None else results_dir(EXPERIMENT, preset), force=force)
    tasks = _tasks(preset)
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", _summarize(rows), columns=SUMMARY_COLUMNS)
    params = dict(PRESETS[preset], models={m: p for m, (_, p) in MODELS.items()},
                  axioms=AXIOMS, stages=STAGES, families=FAMILIES, family_strengths=FAMILY_GRID,
                  critical_strength_cap=4)
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params=params,
                   seeds=[task["seed"] for task in tasks], started=started,
                   sources=[__file__, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
                            "synthetic_exp/plotting.py"],
                   extra=dict(workers=workers, statuses=dict(Counter(row["status"] for row in rows))))
    return out


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from synthetic_exp import plotting as style

    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    data = data.loc[data.status.eq("ok")]
    pooled = data.loc[data.model.eq("pooled")]
    polarized = data.loc[data.model.eq(SKEWED)]
    levels = sorted(polarized.noise.dropna().unique()) if "noise" in polarized else []
    cohorts = [("Unstructured profiles (pooled)", [(None, pooled)])]
    if levels:
        cohorts.append(("Polarized party lists (blocs 50/30/20)",
                        [(e, polarized.loc[polarized.noise.eq(e)]) for e in levels]))
    style.apply_style()
    paths = []
    glyph = {"jr": "av", "ejr": "mes+phragmen", "ejr+": "greedy_cc+cc"}
    noise_lines = {None: style.linestyle_for("av"), 0.05: style.linestyle_for("av"),
                   0.15: style.linestyle_for("greedy_cc+cc")}

    def draw(ax, rows, color_key, glyph_key, label, *, steps=False, band=True, index=0, stride=1, line=None):
        rows = rows.sort_values("strength")
        x, y = rows.strength.to_numpy(), rows["mean"].to_numpy()
        if not len(x):
            return
        color = style.color_for(color_key)
        marks = list(range(index % min(stride, len(x)), len(x), stride))
        if steps and not band:
            marks = sorted({*marks, len(x) - 1, *(i for i in range(1, len(x)) if y[i] != y[i - 1])})
        ax.plot(x, y, label=label, color=color, linestyle=line or style.linestyle_for(glyph_key),
                marker=style.marker_for(glyph_key), markersize=3.6, linewidth=1.45,
                markevery=marks, drawstyle="steps-post" if steps else "default")
        if band:
            ax.fill_between(x, rows.ci_low, rows.ci_high, color=color, alpha=0.13,
                            step="post" if steps else None, linewidth=0)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")

    def finish(fig, slug, columns, legend_title=None, *, show_noise=False):
        handles = {}
        for panel in fig.axes:
            artists, labels = panel.get_legend_handles_labels()
            for label, artist in zip(labels, artists):
                handles.setdefault(label, artist)
            if not artists:
                panel.text(0.5, 0.5, "No decided trials", transform=panel.transAxes, ha="center")
        if show_noise:
            for e in levels:
                name = "solid" if e == 0.05 else "dashed"
                handles[f"Noise {e:.2f} ({name})"] = Line2D([], [], color=style.NEUTRAL_DARK,
                                                             linestyle=noise_lines[e])
        if handles:
            fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=columns,
                       title=legend_title, columnspacing=1.2, fontsize=8)
        paths.extend(style.save_figure(fig, dest / (EXPERIMENT + "_" + slug)))
        plt.close(fig)

    if levels:
        fig, axes = plt.subplots(2, 2, sharex=True, sharey="col", figsize=(style.DOUBLE_COLUMN[0], 4.65))
    else:
        # Older CSVs have only the original three-model pool.
        fig, pair = plt.subplots(1, 2, figsize=style.DOUBLE_COLUMN)
        axes = pair.reshape(2, 1)
    for col, (cohort_label, groups) in enumerate(cohorts):
        prices = [(e, frame.loc[frame.part.eq("A") & frame.metric.eq("price")]) for e, frame in groups]
        span = max((frame.ci_high.max() - 1 for _, frame in prices), default=0)
        span = span if span > 0 else 0.001
        for row, obj in enumerate(("sw", "cov")):
            ax = axes[row, col]
            all_unit = True
            for j, (e, frame) in enumerate(prices):
                rows = frame.loc[frame.objective.eq(obj)]
                all_unit &= (not rows.empty and "price_one_count" in rows
                             and rows.price_one_count.eq(rows["count"]).all())
                for i, axiom in enumerate(AXIOMS):
                    draw(ax, rows.loc[rows.axiom.eq(axiom)], axiom, glyph[axiom], style.display_name(axiom),
                         line=noise_lines[e], index=i + j, stride=3)
            if all_unit:
                ax.text(0.5, 0.43, "Price = 1 on every profile", transform=ax.transAxes, ha="center",
                        color=style.NEUTRAL_DARK, fontsize=8)
            ax.set_ylim(1 - 0.07 * span, 1 + 1.07 * span)
            if col == 0:
                ax.set_ylabel(f"Mean {style.display_name(obj)} price")
            if row == 1 or not levels:
                ax.set_xlabel(f"Entitlement strength $s$\n{cohort_label}" if levels else "Entitlement strength $s$")
    finish(fig, "price_vs_strength", len(AXIOMS) + len(levels), show_noise=True)

    fig, axes = plt.subplots(1, 2, figsize=style.DOUBLE_COLUMN)
    family_labels = ("Lackner–Skowron, $k=9$", "Elkind, $k=8$")
    for (model, (_, obj)), label, ax in zip(FAMILIES.items(), family_labels, axes):
        for i, axiom in enumerate(("jr", "ejr+")):
            rows = data.loc[(data.model == model) & (data.metric == "price") & (data.axiom == axiom)]
            draw(ax, rows, axiom, glyph[axiom], style.display_name(axiom),
                 steps=True, band=False, index=i, stride=2)
        ax.set(xlabel=f"Entitlement strength $s$ ({label})", ylabel=f"{style.display_name(obj).capitalize()} price")
    finish(fig, "worst_case_steps", 2)

    fig, axes = plt.subplots(len(cohorts), 2, sharex=True, squeeze=False,
                             figsize=(style.DOUBLE_COLUMN[0], 4.55) if levels else style.DOUBLE_COLUMN)
    for row, (_, groups) in enumerate(cohorts):
        for ax, metric, ylabel in zip(axes[row], ("first_stage_share", "welfare_share"),
                                      ("First-stage share of seats", "Welfare / optimal welfare")):
            for j, (e, frame) in enumerate(groups):
                for i, base in enumerate(STAGES):
                    rule = base + "+av"
                    rows = frame.loc[frame.metric.eq(metric) & frame.rule.eq(rule)]
                    draw(ax, rows, rule, rule, style.display_name(rule), line=noise_lines[e], index=i + j, stride=2)
            ax.set_ylabel(ylabel)
            if row == len(cohorts) - 1:
                ax.set_xlabel("Entitlement strength $s$")
        if levels:
            label = "Unstructured profiles" if row == 0 else "Polarized (50/30/20)"
            axes[row, 0].set_ylabel(f"{label}\nFirst-stage share of seats")
    finish(fig, "rules_vs_strength", len(STAGES) + len(levels), show_noise=True)

    fig, ax = plt.subplots(figsize=(4.8, 3.35))
    for rule in ("av", "cc"):
        for axiom in ("jr", "ejr+"):
            rows = pooled.loc[(pooled.metric == "cutoff_cdf") & (pooled.rule == rule) & (pooled.axiom == axiom)]
            label = f"{style.display_name(rule)} · {style.display_name(axiom)}"
            draw(ax, rows, rule, glyph[axiom], label, steps=True, stride=5)
    ax.set(xlabel="Critical strength $s^*$", ylabel="Cumulative share of instances",
           xticks=range(5), xticklabels=["0", "1", "2", "3", "4+"], ylim=(-0.025, 1.045))
    finish(fig, "accidental_strength", 4, legend_title="Rule color and axiom line style")
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
