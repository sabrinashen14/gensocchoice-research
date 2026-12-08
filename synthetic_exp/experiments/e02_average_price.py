"""How much welfare or coverage does endogenous proportionality cost on average?

For Sections 4.1.1 and 4.3.1, enumerate committees of 3–6 seats for 40 voters
and 12 candidates. The six models are impartial culture (p=.25), 1D and 2D
Euclidean (r=.12 and .30), resampling (p=.25, phi=.5), and two three-party
models. Party list has equal expected blocs and flip noise .10. Party list,
cohesive has expected blocs 50/30/20 and flip noise .02. Each voter initially
approves their party's candidates, then each approval entry flips independently.
Quick uses four instances per model at k=4. Paper uses 100 per model and k.
The large regime solves JR and EJR+ by ILP on 30 instances per model, n=m=100,
k=10, using impartial culture (p=.1), 1D and 2D Euclidean (r=.054 and .195)
and the two party models. In each regime seed = 2,000,000 + 10,000k + 1,000j + r,
where j is the model index in the order above and r is the zero-based replicate.

The noise sweep independently varies bloc sizes (equal or 50/30/20) and flip
probability (0, .01, .02, .05, .10, .15, .20). Enumerate all seven axioms on
n=60, m=14, k=5 with 100 elections per cell. Quick takes three per cell at
0 and .10. Seed = 2,200,000 + 10,000b + 1,000h + r, where b indexes bloc sizes
and h indexes the full seven-level grid, both zero-based in the listed order.

For each axiom and objective, price is the unrestricted optimum divided by the
constrained optimum. An unrestricted maximizing committee passing the checker
certifies equality. Both scores, the reduced price, and 100(1-1/price) are
recorded. The price-one indicator uses exact integers. Welfare bounds apply to
JR through EJR+ (including PJR+). The coverage reference is 25% loss. The SW
bound is checked by squaring positive integers to eliminate its square root.

trials.csv records each paired observation. summary.csv reports means, sample
standard deviations, extrema, and pointwise two-sided 95% Student t intervals
over instances, intersected with the possible range. The mean of the price-one
indicator is its share. binding_share is the fraction with an exact price
greater than one. The noise_sweep rows have additional noise and blocs fields.
Counts include the number of attempts and each status.
The manifest records the design, seeds and source hashes.

loss_vs_noise shows mean welfare loss and binding frequency by noise and bloc
size. loss_by_model pools k and gives the cohesive model its own scale.
loss_vs_k compares models for JR and EJR+ against the welfare bound. Horizontal
offsets distinguish models at the same k. large compares the two axioms at
k=10. Grouped legend labels indicate identical exact prices on every paired
election. Small-regime and sweep coverage panels appear when a mean reaches
0.25%, one hundredth of the 25% reference bound. The largest small-regime
mean coverage loss in the paper run was 0.125%. Every sweep and large-regime
coverage price was one. The large figure includes coverage for any positive
loss. All coverage observations and estimates are retained in the CSV files.
"""
from fractions import Fraction
import math
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
from scipy.special import stdtrit

from method.core import InfeasibleError, TooLargeError, UndecidedError, constraint
from method.optimize.brute import best_committee
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.generators.random_models import MODELS


EXPERIMENT = "e02"
AXIOMS = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")
OBJECTIVES = ("sw", "cov")
PARTY_MODELS = {
    "party_list": {"parties": 3, "noise": 0.1},
    "party_list_cohesive": {"parties": 3, "noise": 0.02, "weights": (0.5, 0.3, 0.2)},
}
NOISE_LEVELS = (0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2)
BLOCS = {"equal": None, "50/30/20": (0.5, 0.3, 0.2)}
SMALL_MODELS = {
    "impartial_culture": {"p": 0.25}, "euclidean_1d": {"dim": 1, "radius": 0.12},
    "euclidean_2d": {"dim": 2, "radius": 0.3}, "resampling": {"p": 0.25, "phi": 0.5},
    **PARTY_MODELS,
}
LARGE_MODELS = {
    "impartial_culture": {"p": 0.1}, "euclidean_1d": {"dim": 1, "radius": 0.054},
    "euclidean_2d": {"dim": 2, "radius": 0.195}, **PARTY_MODELS,
}
PRESETS = {
    "quick": {"ks": (4,), "small_repetitions": 4, "large_repetitions": 0,
              "noise_levels": (0, 0.1), "sweep_repetitions": 3},
    "paper": {"ks": (3, 4, 5, 6), "small_repetitions": 100, "large_repetitions": 30,
              "noise_levels": NOISE_LEVELS, "sweep_repetitions": 100},
}
_ERRORS = {TooLargeError: "too_large", UndecidedError: "undecided", InfeasibleError: "infeasible"}
_METRICS = {"price": (1, None), "loss_percent": (0, 100), "price_is_one": (0, 1)}
_COVERAGE_PANEL_MIN = 0.25  # Percentage points, one hundredth of the coverage bound.


def _tasks(preset):
    params = PRESETS[preset]
    tasks = []
    for regime, n, m, ks, models, axioms, method in (
        ("small", 40, 12, params["ks"], SMALL_MODELS, AXIOMS, "enumeration"),
        ("large", 100, 100, (10,), LARGE_MODELS, ("jr", "ejr+"), "ilp"),
    ):
        for k in ks:
            for j, (model, model_params) in enumerate(models.items()):
                for rep in range(params[f"{regime}_repetitions"]):
                    tasks.append(dict(regime=regime, n=n, m=m, k=k, model=model,
                                      model_params=model_params, axioms=axioms, objectives=OBJECTIVES,
                                      method=method, replicate=rep, seed=2_000_000 + 10_000 * k + 1_000 * j + rep))
    for b, (blocs, weights) in enumerate(BLOCS.items()):
        for noise in params["noise_levels"]:
            model_params = dict(parties=3, weights=weights, noise=noise)
            start = 2_200_000 + 10_000 * b + 1_000 * NOISE_LEVELS.index(noise)
            for rep in range(params["sweep_repetitions"]):
                tasks.append(dict(regime="noise_sweep", n=60, m=14, k=5, model="party_list",
                                  model_params=model_params, blocs=blocs, noise=noise, axioms=AXIOMS,
                                  objectives=OBJECTIVES, method="enumeration", replicate=rep, seed=start + rep))
    return tasks


def _draw_instance(task):
    model = task["model"]
    generator = {"euclidean_1d": "euclidean", "euclidean_2d": "euclidean",
                 "party_list_cohesive": "party_list"}.get(model, model)
    generate = MODELS[generator]
    return generate(task["n"], task["m"], task["k"], seed=task["seed"], **task["model_params"])


def _bound_holds(price, k, axiom, objective):
    if objective == "cov":
        return price <= Fraction(4, 3)
    if axiom not in ("jr", "pjr", "ejr", "pjr+", "ejr+"):
        return None
    if price == math.inf:
        return False
    p, q = price.numerator, price.denominator
    return 4 * k * p * p <= (p + k * q) ** 2


def _optimum(instance, objective, specs, method):
    try:
        return best_committee(instance, objective, specs, method=method, lexicographic=False)
    except NotImplementedError as exc:
        if method != "ilp":
            raise
        raise TooLargeError(f"The ILP cannot solve this {objective} request: {exc}") from exc


def _measure(instance, task):
    base = {key: task[key] for key in ("regime", "model", "n", "m", "k", "replicate", "seed", "method")}
    if task["regime"] == "noise_sweep":
        base.update(blocs=task["blocs"], noise=task["noise"])
    rows = []
    for objective in task["objectives"]:
        # Reuse the expensive unrestricted coverage ILP for both large-regime axioms.
        try:
            opt = _optimum(instance, objective, (), task["method"])
        except tuple(_ERRORS) as exc:
            rows.extend(dict(base, objective=objective, axiom=a, status=_ERRORS[type(exc)],
                             detail=str(exc)) for a in task["axioms"])
            continue
        for axiom in task["axioms"]:
            row = dict(base, objective=objective, axiom=axiom, optimal_score=opt.value, status="ok")
            spec = constraint(axiom)
            try:
                attained = opt
                if not spec.holds(instance, opt.committee):
                    attained = _optimum(instance, objective, (spec,), task["method"])
                if not attained.feasible:
                    row["status"] = "infeasible"
                    price = math.inf
                elif attained.value == 0:
                    price = Fraction(1) if opt.value == 0 else math.inf
                else:
                    price = Fraction(opt.value, attained.value)
                infinite = price == math.inf
                loss = Fraction(100) if infinite else 100 * (1 - 1 / price)
                row.update(constrained_score=attained.value, price=float(price),
                           price_num=1 if infinite else price.numerator,
                           price_den=0 if infinite else price.denominator, price_is_one=int(price == 1),
                           loss_percent=float(loss), loss_percent_num=loss.numerator,
                           loss_percent_den=loss.denominator,
                           within_reference_bound=_bound_holds(price, instance.k, axiom, objective))
            except tuple(_ERRORS) as exc:
                row.update(status=_ERRORS[type(exc)], detail=str(exc))
            rows.append(row)
    return rows


def trial(task) -> list[dict]:
    """Measure exact prices for one independently seeded election."""
    return _measure(_draw_instance(task), task)


def _statistics(frame, keys, metrics):
    """Summarize successful replicates while retaining the denominator of every cell."""
    groups = frame.groupby(keys, sort=False, dropna=False)
    statuses = ("ok", "too_large", "undecided", "infeasible")
    counts = groups["status"].value_counts().unstack(fill_value=0).reindex(columns=statuses, fill_value=0)
    result = counts.add_prefix("n_")
    result["attempted"] = counts.sum(axis=1)
    result["count"] = counts["ok"]
    result["status"] = counts.idxmax(axis=1).where(counts["ok"] == 0, "ok")
    # Keep cells with zero successful observations in the table with empty estimates.
    values = frame.reindex(columns=[*keys, *metrics]).copy()
    values.loc[frame["status"] != "ok", list(metrics)] = np.nan
    by_cell = values.groupby(keys, sort=False, dropna=False)
    n = result["count"]
    factor = stdtrit(n - 1, 0.975) / np.sqrt(n.where(n > 1))
    for metric, (lower, upper) in metrics.items():
        stats = by_cell[metric].agg(["mean", "std", "min", "max"]).reindex(result.index)
        radius = stats["std"] * factor
        stats["ci_low"] = (stats["mean"] - radius).clip(lower=lower, upper=upper)
        stats["ci_high"] = (stats["mean"] + radius).clip(lower=lower, upper=upper)
        result = result.join(stats.add_prefix(f"{metric}_"))
    return result.reset_index()


def _records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    """Write the paired price observations, configuration summaries and provenance."""
    started = time()
    tasks = _tasks(preset)
    out = fresh_output_dir(results_dir(EXPERIMENT, preset) if out_dir is None else out_dir, force=force)
    rows = [row for result in run_trials(trial, tasks, workers=workers) for row in result]
    write_table(out / "trials.csv", rows)
    frame = pd.DataFrame(rows)
    keys = ["regime", "model", "k", "axiom", "objective"]
    sweep = frame.regime == "noise_sweep"
    cells = _statistics(frame[~sweep], keys, _METRICS).assign(scope="by_k")
    pooled = _statistics(frame[frame.regime == "small"], [k for k in keys if k != "k"], _METRICS)
    by_noise = _statistics(frame[sweep], [*keys, "blocs", "noise"], _METRICS).assign(scope="by_noise")
    summary = pd.concat([cells, pooled.assign(scope="pooled_k"), by_noise], ignore_index=True)
    summary["binding_share"] = 1 - summary.price_is_one_mean
    summary["binding_share_ci_low"] = 1 - summary.price_is_one_ci_high
    summary["binding_share_ci_high"] = 1 - summary.price_is_one_ci_low
    write_table(out / "summary.csv", _records(summary))
    params = dict(PRESETS[preset], small={"n": 40, "m": 12, "models": SMALL_MODELS, "axioms": AXIOMS},
                  large={"n": 100, "m": 100, "k": 10, "models": LARGE_MODELS, "axioms": ("jr", "ejr+")},
                  noise_sweep={"n": 60, "m": 14, "k": 5, "parties": 3, "blocs": BLOCS, "axioms": AXIOMS},
                  objectives=OBJECTIVES, workers=workers)
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params=params, seeds=[t["seed"] for t in tasks],
                   sources=[__file__, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
                            "synthetic_exp/plotting.py"], started=started)
    return out


def _model_name(model):
    if model == "party_list_cohesive":
        return "Party list, cohesive"
    return plotting.display_name(model)


def _tick_label(model):
    return _model_name(model).replace(" (", "\n(").replace(", ", ",\n").replace("Impartial culture", "Impartial\nculture")


def _equal_prices(trials, axioms):
    """Group axioms only when every seed has the same exact, decided price."""
    groups = {}
    for name in axioms:
        rows = trials[trials.axiom == name].sort_values("seed")
        if rows.empty:
            continue
        signature = (name,)
        if rows.status.eq("ok").all():
            signature = tuple(rows[["seed", "price_num", "price_den"]].itertuples(index=False, name=None))
        groups.setdefault(signature, []).append(name)
    return list(groups.values())


def _estimate(ax, x, rows, *, binding=False, **style):
    prefix = "binding_share" if binding else "loss_percent"
    mean = rows[prefix if binding else "loss_percent_mean"].to_numpy()
    errors = np.array([mean - rows[prefix + "_ci_low"], rows[prefix + "_ci_high"] - mean])
    return ax.errorbar(x, mean, yerr=errors, markersize=4, elinewidth=0.85, capsize=2, **style)


def _group_label(group, axioms):
    if len(group) == len(axioms):
        return "All seven axioms coincide" if len(axioms) == 7 else "JR and EJR+ coincide"
    if len(group) > 2 and len(group) == len(axioms) - 1:
        other = next(name for name in axioms if name not in group)
        return f"All except {plotting.display_name(other)}"
    return " = ".join(plotting.display_name(name) for name in group)


def _grouped_losses(ax, summary, trials, models, axioms, objective, handles):
    from matplotlib.ticker import MaxNLocator

    data = summary[(summary.objective == objective) & summary.model.isin(models)]
    observed = trials[trials.objective == objective]
    for x, model in enumerate(models):
        groups = _equal_prices(observed[observed.model == model], axioms)
        offsets = np.linspace(-0.19, 0.19, len(groups)) if len(groups) > 1 else [0]
        for offset, group in zip(offsets, groups):
            name = group[0]
            row = data[(data.model == model) & (data.axiom == name)]
            if row.empty:
                continue
            label = _group_label(group, axioms)
            color = plotting.NEUTRAL_DARK if len(group) == len(axioms) else plotting.color_for(name)
            handles[label] = _estimate(ax, [x + offset], row, label=label, color=color,
                                       marker=plotting.marker_for(name), linestyle="none")
    ax.set_xticks(range(len(models)), [_tick_label(m) for m in models], fontsize=8)
    ax.set_xlim(-0.55, len(models) - 0.45)
    ax.set_xlabel("Ballot model")
    ax.set_ylabel(f"Mean {plotting.display_name(objective)} loss (%)")
    high = data[["loss_percent_mean", "loss_percent_ci_high"]].max().max()
    high = high if pd.notna(high) and high > 0 else 1
    ax.set_ylim(-0.055 * high, 1.1 * high)
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))


def _model_figure(summary, trials, *, large, dest):
    import matplotlib.pyplot as plt

    names = ("jr", "ejr+") if large else AXIOMS
    models = [m for m in (LARGE_MODELS if large else SMALL_MODELS) if m in set(summary.model)]
    coverage = summary[summary.objective == "cov"]
    show_cov = ((coverage.loss_percent_max > 0).any() if large
                else (coverage.loss_percent_mean >= _COVERAGE_PANEL_MIN).any())
    fig = plt.figure(figsize=(7.15, 4.95 if show_cov else 3.05))
    grid = fig.add_gridspec(1 + int(show_cov), 2, width_ratios=[3.6, 1.4])
    handles = {}
    if not large and "party_list_cohesive" in models and len(models) > 1:
        others = [m for m in models if m != "party_list_cohesive"]
        _grouped_losses(fig.add_subplot(grid[0, 0]), summary, trials, others, names, "sw", handles)
        _grouped_losses(fig.add_subplot(grid[0, 1]), summary, trials, ["party_list_cohesive"], names, "sw", handles)
    else:
        _grouped_losses(fig.add_subplot(grid[0, :]), summary, trials, models, names, "sw", handles)
    if show_cov:
        _grouped_losses(fig.add_subplot(grid[1, :]), summary, trials, models, names, "cov", handles)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=min(3, len(handles)), fontsize=8)
    paths = plotting.save_figure(fig, dest / ("e02_large" if large else "e02_loss_by_model"))
    plt.close(fig)
    return paths


def _k_figure(data, dest):
    import matplotlib.pyplot as plt

    comparisons = ("jr", "ejr+")
    data = data[data.axiom.isin(comparisons)]
    coverage = data[data.objective == "cov"]
    objectives = OBJECTIVES if (coverage.loss_percent_mean >= _COVERAGE_PANEL_MIN).any() else ("sw",)
    ks = sorted(data.k.unique())
    models = [name for name in SMALL_MODELS if name in set(data.model)]
    fig, axes = plt.subplots(len(objectives), 2, squeeze=False, sharex=True, sharey="row",
                             figsize=(7.4, 2.25 * len(objectives) + 1.3))
    handles = {}
    for i, objective in enumerate(objectives):
        for ax, name in zip(axes[i], comparisons):
            cell = data[(data.axiom == name) & (data.objective == objective)]
            for offset, model in zip(np.linspace(-0.12, 0.12, len(models)), models):
                rows = cell[cell.model == model].sort_values("k")
                if rows.empty:
                    continue
                label = _model_name(model)
                color = plotting.PALETTE[5] if model == "party_list_cohesive" else plotting.color_for(model)
                handles[label] = _estimate(ax, rows.k + offset, rows, color=color, marker=plotting.marker_for(model),
                                           linestyle=plotting.linestyle_for(model), linewidth=1.4, label=label)
            grid = np.linspace(min(ks), max(ks), 80) if len(ks) > 1 else np.array([ks[0] - 0.2, ks[0] + 0.2])
            seats = grid if len(ks) > 1 else np.full(2, ks[0])
            theory = 100 * (1 - (2 * np.sqrt(seats) - 1) / seats) if objective == "sw" else np.full(len(grid), 25)
            label = "Worst-case welfare bound" if objective == "sw" else "25% coverage bound"
            handles[label], = ax.plot(grid, theory, label=label, **plotting.THEORY_STYLE)
            ax.set_xticks(ks)
            ax.set_xlim(min(ks) - 0.25, max(ks) + 0.25)
            if i == len(objectives) - 1:
                ax.set_xlabel(f"{plotting.display_name(name)}\nCommittee size $k$ (seats)")
        axes[i, 0].set_ylabel(f"Mean {plotting.display_name(objective)} loss (%)")
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=3, fontsize=8)
    paths = plotting.save_figure(fig, dest / "e02_loss_vs_k")
    plt.close(fig)
    return paths


def _noise_figure(summary, trials, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    comparisons = ("jr", "ejr+")
    cov = summary[(summary.objective == "cov") & summary.axiom.isin(comparisons)]
    panels = [("sw", False), ("sw", True)]
    if (cov.loss_percent_mean >= _COVERAGE_PANEL_MIN).any():
        panels.append(("cov", False))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.65 * len(panels), 3.2))
    handles = {}
    for ax, (objective, binding) in zip(axes, panels):
        for color, blocs in zip(plotting.PALETTE, BLOCS):
            rows = summary[(summary.blocs == blocs) & (summary.objective == objective)]
            raw = trials[(trials.blocs == blocs) & (trials.objective == objective)]
            groups = _equal_prices(raw, comparisons)
            for group in groups:
                name = group[0]
                points = rows[rows.axiom == name].sort_values("noise")
                if points.empty:
                    continue
                axiom = "JR = EJR+" if len(group) == 2 else plotting.display_name(name)
                label = ("Equal blocs" if blocs == "equal" else "50/30/20 blocs") + " · " + axiom
                handles[label] = _estimate(ax, points.noise * 100, points, binding=binding, color=color,
                                           marker=plotting.marker_for(name), linestyle="--" if name == "ejr+" else "-",
                                           markerfacecolor="none" if name == "ejr+" else color,
                                           linewidth=1.35 if name == "ejr+" else 2.0,
                                           alpha=0.52 if name == "jr" and len(groups) > 1 else 1, label=label)
        ax.set_xlabel("Approval flip probability (%)")
        if binding:
            ax.set_ylabel("Elections with welfare loss (%)")
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(-0.035, 1.04)
        else:
            ax.set_ylabel(f"Mean {plotting.display_name(objective)} loss (%)")
        if summary.noise.nunique() > 2:
            ax.set_xticks(sorted(100 * summary.noise.unique()))
        else:
            ax.set_xticks(sorted(100 * summary.noise.unique()))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=min(2, len(handles)), fontsize=8)
    paths = plotting.save_figure(fig, dest / "e02_loss_vs_noise")
    plt.close(fig)
    return paths


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Plot the estimates and use the raw CSV to identify exact per-instance ties."""
    out = Path(out_dir)
    dest = out / "figures" if fig_dir is None else Path(fig_dir)
    summary = read_table(out / "summary.csv")
    ok = summary[summary.status == "ok"]
    columns = {"regime", "model", "blocs", "objective", "axiom", "seed", "price_num", "price_den", "status"}
    trials = pd.read_csv(out / "trials.csv", usecols=lambda name: name in columns,
                         dtype={"blocs": "string", "price_num": "Int64", "price_den": "Int64"})
    plotting.apply_style()
    paths = []
    for regime in ("noise_sweep", "small", "large"):
        cells = ok[ok.regime == regime]
        if cells.empty:
            continue
        raw = trials[trials.regime == regime]
        if regime == "noise_sweep":
            paths.extend(_noise_figure(cells, raw, dest))
        elif regime == "small":
            paths.extend(_model_figure(cells[cells.scope == "pooled_k"], raw, large=False, dest=dest))
            paths.extend(_k_figure(cells[cells.scope == "by_k"], dest))
        else:
            paths.extend(_model_figure(cells, raw, large=True, dest=dest))
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
