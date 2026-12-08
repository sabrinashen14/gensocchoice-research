"""How do nine approval rules trade welfare, coverage and representation in Warsaw?

Paper compares all ten bundled elections. Quick uses Wysokie Okecie and Obszar 3.
In each case the two committee sizes are floor(m/2) and the actual winner count.
Projects have unit cost. All rules are deterministic. Task seeds are 330000 plus
twice the selection index plus the mode index (half = 0, selected = 1).

trials.csv records one committee per election, mode and rule. Welfare share
is total winner approvals divided by their exact AV optimum (one for 0/0).
Coverage is the share of voters approving a winner. AV overlap and official
overlap are intersection sizes divided by k, the latter only in selected mode.
First-stage size counts winners before completion. For GreedyCC + CC, cc_limit
selects the exact algorithm. The rule enumerates the fillings when their count
is at most cc_limit and uses integer programming above it. Both methods maximize
coverage, then welfare, and select the lexicographically smallest optimum.
JR, PJR, EJR, PJR+, EJR+, FPJR and FJR use exact quota checks. EJR+ degree is
the largest deficient support of an outside candidate times k/(ell*n), over
candidates and levels.
Blank verdicts have no decision within the checker budget. Each available
measurement retains its own denominator.

summary.csv groups results by size mode, rule and measure, weighting elections
equally. It includes status counts, sample standard deviations and pointwise
95% intervals (Student t for means, Wilson for verdict proportions). Intervals
for shares are bounded to [0,1]. These describe the selected cases. The
manifest records sources, parameters and seeds.

r3_overlap_with_av offsets the rules horizontally within each election so equal
overlaps remain visible. r3_welfare_coverage plots individual elections faintly
and the rule means with horizontal and vertical intervals. In all twenty paper
cases, seq-CC and GreedyCC + CC elect the same committee. Both figures label
this coincidence when every plotted case agrees. r3_axioms prints
satisfied / decided counts and shades the numerator. Both committee-size modes
are shown separately in all three figures.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from statistics import mean, stdev

from dataset.selection import SELECTED, load_selected
from method.axioms.endogenous import ALL_AXIOMS, check_all
from method.core import InfeasibleError, get_rule, rule_info
from method.objectives.basic import cov, sw
from method.optimize.brute import best_committee
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)

from .r1_axiom_likelihood import _FAILURES, _binary_summary, _instance_label, _sources

EXPERIMENT = "r3"
RULES = ("av", "seq_cc", "seq_pav", "greedy_cc+av", "greedy_cc+cc", "gjcr+av",
         "mes+av", "mes+phragmen", "seq_phragmen")
PRESETS = {
    "quick": dict(instances=("wysokie_okecie_2017", "obszar_3_2019"), checker_budget=2_000_000,
                  cc_limit=2_000_000),
    "paper": dict(instances=tuple(SELECTED), checker_budget=2_000_000, cc_limit=2_000_000),
}
_MODES = {"half": "Half the projects", "selected": "Official winner count"}
_SHARES = ("sw_share", "coverage_fraction", "overlap_av", "overlap_actual")
_METRICS = (*_SHARES, "ejr_plus_degree", "first_stage_size", *ALL_AXIOMS)


def _rule_rows(instance, task):
    columns = ["committee", "guarantee_failures", *_METRICS,
               *(f"{metric}_{end}" for metric in _SHARES for end in ("num", "den"))]
    rows = [dict.fromkeys(columns) | dict(**task, m=instance.m, n=instance.n, k=instance.k, rule=rule,
                                         status="ok", committee_status="ok", detail=None)
            for rule in RULES]
    try:
        av = instance.committee(get_rule("av")(instance), size=instance.k)
        optimum = best_committee(instance, "sw")
        if not optimum.feasible:
            raise InfeasibleError("No unconstrained size-k welfare optimum")
    except tuple(_FAILURES) as exc:
        for row in rows:
            row.update(status=_FAILURES[type(exc)], committee_status=_FAILURES[type(exc)], detail=str(exc))
        return rows

    stages, checks = {}, {}
    for row in rows:
        rule = row["rule"]
        try:
            if "+" in rule:
                base = rule.partition("+")[0]
                if base not in stages:
                    stages[base] = len(get_rule(base)(instance))
                row["first_stage_size"] = stages[base]
            kwargs = {"limit": task["cc_limit"]} if rule == "greedy_cc+cc" else {}
            committee = av if rule == "av" else instance.committee(get_rule(rule)(instance, **kwargs),
                                                                  size=instance.k)
            row["committee"] = " ".join(map(str, committee))
            ratios = dict(sw_share=(sw(instance, committee), optimum.value),
                          coverage_fraction=(cov(instance, committee), instance.n),
                          overlap_av=(len(set(committee).intersection(av)), instance.k))
            if task["k_mode"] == "selected":
                actual = instance.candidate_attributes["selected"]
                ratios["overlap_actual"] = sum(actual[c] for c in committee), instance.k
            for metric, (numerator, denominator) in ratios.items():
                row[metric] = numerator / denominator if denominator else 1.0
                row[f"{metric}_num"], row[f"{metric}_den"] = numerator, denominator

            if committee not in checks:
                checks[committee] = check_all(instance, committee, budget=task["checker_budget"])
            results = checks[committee]
            row.update({name: result.satisfied for name, result in results.items()})
            row["ejr_plus_degree"] = results["ejr+"].degree
            row["guarantee_failures"] = " ".join(name for name in rule_info(rule).guarantees
                                                if name in results and results[name].satisfied is False)
            if any(result.satisfied is None for result in results.values()):
                row["status"] = "undecided"
        except tuple(_FAILURES) as exc:
            row.update(status=_FAILURES[type(exc)], detail=str(exc))
            if row["committee"] is None:
                row["committee_status"] = row["status"]
    return rows


def trial(task) -> list[dict]:
    return _rule_rows(load_selected(task["instance"], k=task["k_mode"]), task)


def _summaries(rows):
    from scipy.stats import t

    groups = {}
    for row in rows:
        groups.setdefault((row["k_mode"], row["rule"]), []).append(row)
    summary = []
    for (mode, rule), group in groups.items():
        for metric in _METRICS:
            if ((metric == "overlap_actual" and mode != "selected")
                    or (metric == "first_stage_size" and "+" not in rule)):
                continue
            values = [r[metric] for r in group if r[metric] is not None]
            missing = [r["status"] for r in group if r[metric] is None]
            count = len(values)
            if metric in ALL_AXIOMS:
                stats = _binary_summary(sum(values), count)
            else:
                avg = mean(values) if count else None
                sd = stdev(values) if count > 1 else None
                lo, hi = None, None
                if sd is not None:
                    margin = float(t.ppf(0.975, count - 1)) * sd / math.sqrt(count)
                    lo, hi = avg - margin, avg + margin
                    if metric in _SHARES:
                        lo, hi = max(0.0, lo), min(1.0, hi)
                stats = dict(count=count, mean=avg, std=sd, min=min(values, default=None),
                             max=max(values, default=None), ci_low=lo, ci_high=hi, successes=None)
            summary.append(dict(k_mode=mode, rule=rule, metric=metric, total_instances=len(group),
                                status="ok" if count else missing[0], undecided=missing.count("undecided"),
                                too_large=missing.count("too_large"), infeasible=missing.count("infeasible"),
                                **stats))
    return summary


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started = time.time()
    params = PRESETS[preset]
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset, root="dataset"), force=force)
    tasks = [dict(instance=name, k_mode=mode, seed=330000 + 2 * tuple(SELECTED).index(name) + index,
                  checker_budget=params["checker_budget"], cc_limit=params["cc_limit"])
             for name in params["instances"] for index, mode in enumerate(_MODES)]
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", _summaries(rows))
    write_manifest(out, experiment=EXPERIMENT, preset=preset,
                   params={**params, "rules": RULES, "k_modes": list(_MODES), "workers": workers},
                   seeds=[t["seed"] for t in tasks], sources=_sources(__file__, params["instances"]),
                   started=started)
    return out


def _rule_legend(fig, raw):
    from matplotlib.lines import Line2D

    committees = raw.pivot(index=["instance", "k_mode"], columns="rule", values="committee")
    pair = committees.reindex(columns=["seq_cc", "greedy_cc+cc"])
    same_committees = pair.notna().all().all() and pair["seq_cc"].eq(pair["greedy_cc+cc"]).all()
    handles = []
    for rule in RULES:
        label = plotting.display_name(rule)
        if rule == "greedy_cc+cc" and same_committees:
            label += f" (same seats as {plotting.display_name('seq_cc')})"
        group = raw[raw.rule == rule]
        if (group.committee_status != "ok").any():
            counts = [f"{sum(part.committee_status == 'ok')}/{len(part)}"
                      for _, part in group.groupby("k_mode", sort=False)]
            label += " (" + ", ".join(dict.fromkeys(counts)) + ")"
        handles.append(Line2D([], [], color=plotting.color_for(rule), marker=plotting.marker_for(rule),
                              linestyle="none", label=label))
    fig.legend(handles=handles, loc="outside upper center", ncols=3, columnspacing=1.15, fontsize=8)


def _overlap_figure(raw):
    import matplotlib.pyplot as plt

    names = list(raw["instance"].unique())
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(max(6, 0.94 * len(names)), 5.2))
    for ax, (mode, label) in zip(axes, _MODES.items()):
        good = raw[(raw.k_mode == mode) & (raw.committee_status == "ok")]
        for i, rule in enumerate(RULES):
            data = good[good.rule == rule]
            offset = 0.76 * (i / (len(RULES) - 1) - 0.5)
            x = [names.index(name) + offset for name in data["instance"]]
            ax.scatter(x, data.overlap_av, marker=plotting.marker_for(rule), color=plotting.color_for(rule),
                       s=21, clip_on=False)
        ax.set_ylabel(label, fontsize=9)
        ax.set(xlim=(-0.52, len(names) - 0.48), ylim=(-0.035, 1.06), yticks=(0, 0.5, 1))
        ax.grid(axis="x", visible=False)
    labels = ["\n".join(_instance_label(name).rsplit(" ", 1)) for name in names]
    axes[-1].set_xticks(range(len(names)), labels=labels, fontsize=8)
    fig.supylabel("Share of committee also elected by AV", fontsize=10)
    _rule_legend(fig, raw)
    return fig


def _welfare_figure(raw, summary):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.5, 4.5))
    for ax, (mode, label) in zip(axes, _MODES.items()):
        means = []
        for rule in RULES:
            good = raw[(raw.k_mode == mode) & (raw.rule == rule) & (raw.committee_status == "ok")]
            if good.empty:
                continue
            color, marker = plotting.color_for(rule), plotting.marker_for(rule)
            point_style = dict(facecolor=color, alpha=0.28, s=16, linewidths=0)
            if rule == "greedy_cc+cc":
                point_style = dict(facecolor="none", edgecolor=color, alpha=0.55, s=40, linewidths=0.8)
            ax.scatter(good.coverage_fraction, good.sw_share, marker=marker, **point_style)
            group = summary[(summary.k_mode == mode) & (summary.rule == rule)].set_index("metric")
            x, y = group.loc["coverage_fraction"], group.loc["sw_share"]
            if x["count"] > 1:
                ax.hlines(y["mean"], x.ci_low, x.ci_high, color=color, linewidth=1.05)
                ax.vlines(x["mean"], y.ci_low, y.ci_high, color=color, linewidth=1.05)
            means.append((x["mean"], y["mean"], rule))
        # Show every mean at its true coordinate, including exact ties.
        for i, (x, y, rule) in enumerate(means):
            ties = sum((a, b) == (x, y) for a, b, _ in means[i + 1:])
            ax.scatter(x, y, marker=plotting.marker_for(rule), facecolor=plotting.color_for(rule),
                       s=(6.8 + 2.6 * ties) ** 2, edgecolor=fig.get_facecolor(), linewidth=0.6, zorder=3)
        ax.set_xlabel(label)
        ax.margins(x=0.07, y=0.07)
    fig.supxlabel("Coverage (share of voters)", fontsize=10)
    fig.supylabel("Welfare (share of AV optimum)", fontsize=10)
    _rule_legend(fig, raw)
    return fig


def _axiom_figure(summary):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb

    try:
        from synthetic_exp.plotting import sequential_colors
    except ImportError:
        def sequential_colors(n):
            from matplotlib.colors import LinearSegmentedColormap, to_hex
            ramp = LinearSegmentedColormap.from_list("seq_blue", ["#9ec5f4", "#257de0", "#0b3a75"])
            return [to_hex(ramp(i / max(1, n - 1))) for i in range(n)]

    cases = int(summary.total_instances.max())
    cmap = ListedColormap(sequential_colors(cases + 1))
    norm = BoundaryNorm(np.arange(cases + 2) - 0.5, cmap.N)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.7, 4.4))
    for ax, (mode, label) in zip(axes, _MODES.items()):
        metrics = summary[(summary.k_mode == mode) & summary.metric.isin(ALL_AXIOMS)]
        cells = metrics.set_index(["rule", "metric"])
        successes = np.array([[cells.loc[(rule, axiom), "successes"] for axiom in ALL_AXIOMS] for rule in RULES])
        decided = np.array([[cells.loc[(rule, axiom), "count"] for axiom in ALL_AXIOMS] for rule in RULES])
        image = ax.imshow(np.ma.masked_where(decided == 0, successes), cmap=cmap, norm=norm, aspect="auto")
        for i, j in np.ndindex(successes.shape):
            yes, total = int(successes[i, j]), int(decided[i, j])
            red, green, blue = to_rgb(cmap(norm(yes)))
            dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
            color = fig.get_facecolor() if dark and total else plt.rcParams["text.color"]
            ax.text(j, i, f"{yes}/{total}" if total else "—", ha="center", va="center", color=color, fontsize=8)
        ax.set_xticks(range(len(ALL_AXIOMS)), [plotting.display_name(a) for a in ALL_AXIOMS])
        ax.set_yticks(range(len(RULES)), [plotting.display_name(r) for r in RULES])
        ax.tick_params(length=0, labelsize=8)
        ax.grid(False)
        ax.set_xlabel(f"{label}\nSatisfied / decided elections", fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.65, aspect=45,
                       ticks=range(cases + 1), pad=0.09)
    bar.set_label("Elections satisfying the axiom (count)")
    return fig


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    raw, summary = read_table(out / "trials.csv"), read_table(out / "summary.csv")
    plotting.apply_style()
    paths = []
    for slug, fig in (("overlap_with_av", _overlap_figure(raw)),
                      ("welfare_coverage", _welfare_figure(raw, summary)), ("axioms", _axiom_figure(summary))):
        paths.extend(plotting.save_figure(fig, Path(fig_dir or out / "figures") / f"r3_{slug}"))
        plt.close(fig)
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, root="dataset", description=__doc__))
