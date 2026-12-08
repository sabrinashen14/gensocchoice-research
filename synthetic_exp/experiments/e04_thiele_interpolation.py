"""How do welfare, coverage, and proportionality change from AV through PAV to CC?

Section 4.2.1. Draw 50 independent elections per model with 200 voters, 24
candidates and six seats. The four models, in seed order, are impartial culture
(p=.15), two-dimensional Euclidean (radius .25), party list (four parties with
weights .50/.25/.15/.10 and flip rate .05), and resampling (p=.15, phi=.5).
Seed = 400000 + 1000 * model index + replicate, with both indices starting at
zero. Each election is shared across exponents and variants. Quick uses three
elections per model, 60 voters, 14 candidates, four seats, and a=0, 1, inf.

The paper exponents are 0, .25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 6, 8 and inf.
At each finite exponent a, the j-th approved winner is worth j**(-a), using
the rational vector returned by power_weights (noninteger powers are
approximated there). At infinity only the first approval counts. Exact Thiele
maximizes the sum of those marginal values over all voters, using the
lexicographically smallest optimal committee. Sequential Thiele adds the
candidate with the greatest marginal gain at each seat, breaking ties by index.

trials.csv records the committee and its total approvals (sw) and number of
represented voters (cov), each divided by its own exact size-k optimum (share
one for an all-zero objective). JR and EJR+ are 0/1 verdicts. Their degrees
are the maximum unrepresented support times k/n, and the maximum support for
an unelected candidate among voters with utility below ell times k/(ell*n),
respectively. Utility is the number of approved winners. zero_share is the
fraction with utility zero, bottom10_mean averages the lowest ceil(n/10)
utilities, and gini is the sum of all ordered pairwise utility gaps in absolute
value divided by twice n times total utility (zero if all utilities are zero).

summary.csv reports count, mean, sample SD, extrema and 95% intervals for
the mean over successful instances. Binary verdicts use Wilson intervals.
Other means use Student t intervals intersected with known bounds. The
manifest records parameters, seeds, timing, sources and empirical checks.
The interpolation figure follows the exact rule separately for each model.
The second figure pools equally replicated models and compares exact and
sequential selection. Shading shows 95% intervals. Each step on the categorical
axis is one tested exponent, including the separate CC limit.
"""

from contextlib import contextmanager
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
from resource import RUSAGE_CHILDREN, RUSAGE_SELF, getrusage
from time import time

import numpy as np
import pandas as pd

from method.axioms.endogenous import check_all
from method.core import InfeasibleError, TooLargeError, UndecidedError
from method.objectives.basic import cov, sw
from method.objectives.metrics import utility_profile
from method.objectives.thiele import cc_weights, power_weights
from method.optimize.brute import best_committee
from method.rules.thiele import seq_thiele
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.generators.random_models import euclidean, impartial_culture, party_list, resampling

EXPERIMENT = "e04"
MODELS = {
    "impartial_culture": {"p": .15},
    "euclidean_2d": {"dim": 2, "radius": .25},
    "party_list": {"parties": 4, "weights": (.5, .25, .15, .1), "noise": .05},
    "resampling": {"p": .15, "phi": .5},
}
PRESETS = {
    "quick": dict(n=60, m=14, k=4, repetitions=3, exponents=("0", "1", "inf")),
    "paper": dict(n=200, m=24, k=6, repetitions=50, exponents=(
        "0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2", "3", "4", "6", "8", "inf")),
}
VARIANTS = ("exact", "sequential")
METRICS = ("sw_share", "cov_share", "jr", "ejr+", "jr_degree", "ejr+_degree",
           "zero_share", "bottom10_mean", "gini")
CHECKS = ("av_welfare_optimal", "cc_coverage_optimal", "pav_ejr_plus")
_PALETTE = getattr(plotting, "PALETTE", [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"])
_SOURCES = ("method", "synthetic_exp/generators", "synthetic_exp/common.py", "synthetic_exp/plotting.py")
_TRIAL_COLUMNS = (
    "model", "replicate", "seed", "n", "m", "k", "a", "variant", "status", "committee",
    "sw", "opt_sw", "cov", "opt_cov", "sw_share_num", "sw_share_den", "cov_share_num",
    "cov_share_den", *METRICS, *CHECKS, "counterexample",
)


def _instance(task):
    generators = {"impartial_culture": impartial_culture, "euclidean_2d": euclidean,
                  "party_list": party_list, "resampling": resampling}
    return generators[task["model"]](task["n"], task["m"], task["k"], seed=task["seed"],
                                     **task["model_params"])


def _optimum(instance, objective, constraints=()):
    result = best_committee(instance, objective, constraints)
    if not result.feasible:
        raise InfeasibleError("No feasible size-k committee")
    return result


def _checks(instance, committee):
    checks = check_all(instance, committee, axioms=("jr", "ejr+"))
    if any(result.satisfied is None for result in checks.values()):
        raise UndecidedError("An axiom verdict is undecided")
    return checks


@contextmanager
def _record_status(row):
    row["status"] = "ok"
    try:
        yield
    except TooLargeError:
        row["status"] = "too_large"
    except UndecidedError:
        row["status"] = "undecided"
    except InfeasibleError:
        row["status"] = "infeasible"


def _fraction_fields(name, value):
    return {name: float(value), f"{name}_num": value.numerator, f"{name}_den": value.denominator}


def _share(value, optimum):
    return Fraction(value, optimum) if optimum else Fraction(1)


def _json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _keep_counterexample(instance, row, names):
    if any(row.get(name) is False for name in names):
        row["counterexample"] = _json(instance.to_dict())


def _audit(rows, names):
    return {name: {"checked": sum(row.get(name) is not None for row in rows),
                   "failed": sum(row.get(name) is False for row in rows)} for name in names}


def _cpu_seconds():
    """Include finished worker processes in the computation budget."""
    usage = [getrusage(who) for who in (RUSAGE_SELF, RUSAGE_CHILDREN)]
    return sum(r.ru_utime + r.ru_stime for r in usage)


def _summarize(frame, keys, metrics, *, binary=(), unit=()):
    """Summarize successful observations, using one observation per sampling unit."""
    from scipy.stats import norm, t

    good = frame.loc[frame.status.eq("ok"), [*keys, *metrics]]
    long = good.melt(id_vars=keys, var_name="metric", value_name="value").dropna(subset=["value"])
    long["value"] = long.value.astype(float)
    stats = long.groupby([*keys, "metric"], sort=False, dropna=False).value.agg(
        ["count", "mean", "std", "min", "max"]).reset_index()
    n, mean = stats["count"], stats["mean"]
    half = t.ppf(.975, (n - 1).clip(lower=1)) * stats["std"] / np.sqrt(n)
    stats["ci_low"], stats["ci_high"] = mean - half, mean + half
    bounded = stats.metric.isin(unit)
    stats.loc[bounded, ["ci_low", "ci_high"]] = stats.loc[bounded, ["ci_low", "ci_high"]].clip(0, 1)
    binary_rows = stats.metric.isin(binary)
    n, p = n[binary_rows], mean[binary_rows]
    z = norm.ppf(.975)
    center = p + z**2 / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    stats.loc[binary_rows, "ci_low"] = ((center - half) / (1 + z**2 / n)).where(p.ne(0), 0)
    stats.loc[binary_rows, "ci_high"] = ((center + half) / (1 + z**2 / n)).where(p.ne(1), 1)
    return stats.assign(status="ok")


def _write_summary(out, summaries):
    summary = pd.concat(summaries, ignore_index=True)
    records = summary.astype(object).where(summary.notna(), None).to_dict("records")
    write_table(out / "summary.csv", records, columns=summary.columns)


def trial(task) -> list[dict]:
    """Evaluate both committee rules on the same draws at every requested exponent."""
    instance = _instance(task)
    common = {key: task[key] for key in ("model", "replicate", "seed", "n", "m", "k")}
    optimum = cache(lambda objective: _optimum(instance, objective))

    @cache
    def measure(committee):
        checks = _checks(instance, committee)
        profile = utility_profile(instance, committee)
        row = {"committee": _json(committee)}
        for name, score in (("sw", sw), ("cov", cov)):
            value, best = score(instance, committee), optimum(name).value
            row.update({name: value, f"opt_{name}": best})
            row.update(_fraction_fields(f"{name}_share", _share(value, best)))
        for name, result in checks.items():
            row[name], row[f"{name}_degree"] = int(result.satisfied), result.degree
        row.update({key: profile[key] for key in ("zero_share", "bottom10_mean", "gini")})
        return row

    rows = []
    for a in task["exponents"]:
        weights = cc_weights(instance.k) if a == "inf" else power_weights(a, instance.k)
        for variant in task["variants"]:
            row = {**common, "a": a, "variant": variant}
            with _record_status(row):
                committee = (optimum(weights).committee if variant == "exact"
                             else seq_thiele(instance, weights=weights))
                row.update(measure(committee))
                if a == "0":
                    row["av_welfare_optimal"] = row["sw"] == row["opt_sw"]
                if a == "inf" and variant == "exact":
                    row["cc_coverage_optimal"] = row["cov"] == row["opt_cov"]
                if a == "1" and variant == "exact":
                    row["pav_ejr_plus"] = bool(row["ejr+"])
                _keep_counterexample(instance, row, CHECKS)
            rows.append(row)
    return rows


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    """Write trial-level data, model and pooled summaries, and provenance."""
    config = PRESETS[preset]
    started, cpu = time(), _cpu_seconds()
    out = fresh_output_dir(out_dir if out_dir is not None else results_dir(EXPERIMENT, preset), force=force)
    tasks = [{**config, "variants": VARIANTS, "model": model, "model_params": params,
              "replicate": rep, "seed": 400000 + 1000 * i + rep}
             for i, (model, params) in enumerate(MODELS.items()) for rep in range(config["repetitions"])]
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows, columns=_TRIAL_COLUMNS)
    frame = pd.DataFrame(rows, columns=_TRIAL_COLUMNS)
    summaries = [_summarize(part, ["model", "a", "variant"], METRICS, binary=("jr", "ejr+"),
                            unit=("sw_share", "cov_share", "zero_share", "gini"))
                 for part in (frame, frame.assign(model="pooled"))]
    _write_summary(out, summaries)
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params={**config, "models": MODELS,
                   "variants": VARIANTS}, seeds=[task["seed"] for task in tasks], sources=[__file__, *_SOURCES],
                   started=started, extra={"workers": workers, "core_seconds": _cpu_seconds() - cpu,
                                          "checks": _audit(rows, CHECKS)})
    return out


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Draw the model-specific and pooled curves using the saved observations."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    out = Path(out_dir)
    target = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    data = data.loc[data.status.eq("ok")].copy()
    data["a"] = pd.to_numeric(data.a)
    levels = np.sort(pd.to_numeric(read_table(out / "trials.csv").a).unique())
    positions = np.arange(len(levels))
    anchors = {0: "0 (AV)", 1: "1 (PAV)", np.inf: "inf (CC)"}
    labels = [anchors.get(a, f"{a:g}") for a in levels]
    metrics = ("sw_share", "cov_share", "ejr+")
    ylabels = ("Welfare share of optimum", "Coverage share of optimum", "Instances satisfying EJR+")
    plotting.apply_style()
    paths = []
    for pooled, slug in ((False, "thiele_interpolation"), (True, "exact_vs_sequential")):
        fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.0), sharex=True)
        for i, name in enumerate(VARIANTS if pooled else MODELS):
            select = (data.model.eq("pooled") & data.variant.eq(name) if pooled
                      else data.model.eq(name) & data.variant.eq("exact"))
            group = data.loc[select]
            color = _PALETTE[i] if pooled else plotting.color_for(name)
            style = (plotting.THEORY_STYLE["linestyle"] if name == "sequential"
                     else plotting.linestyle_for(name))
            label = plotting.display_name(name)
            for ax, metric in zip(axes, metrics):
                points = group.loc[group.metric.eq(metric)].set_index("a").reindex(levels)
                ax.plot(positions, points["mean"], color=color, marker=plotting.marker_for(name),
                        linestyle=style, markersize=3.5, label=label.capitalize() if pooled else label)
                ax.fill_between(positions, points.ci_low, points.ci_high, color=color, alpha=.14, linewidth=0)
        for ax, ylabel in zip(axes, ylabels):
            ax.set_ylabel(ylabel)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks(positions, labels, rotation=60 if len(levels) > 6 else 35,
                          ha="right", fontsize=7.5 if len(levels) > 6 else 8)
            ax.set_ylim(max(0, min(.95, ax.get_ylim()[0])), 1.025)
        fig.supxlabel("Thiele exponent $a$ (equally spaced settings)", fontsize=9)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncol=len(names))
        paths.extend(plotting.save_figure(fig, target / f"{EXPERIMENT}_{slug}"))
        plt.close(fig)
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
