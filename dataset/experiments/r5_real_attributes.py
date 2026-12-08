"""Do Warsaw voter groups and project categories receive their proportional shares?

The paper preset uses all ten selected elections at floor(m/2) unit-cost seats.
Quick uses Wola 2018 and Śródmieście 2019. Each election has a deterministic
seed identifier and one observation per rule/configuration. For sex, age group
and neighborhood where observed, each group's entitlement is q=floor(k*size/n).
Its threshold tau sums its q largest within-group project scores. Its ratio is
total committee approvals from its voters divided by tau, or one if tau is
zero. The EXO degree is the smallest group ratio. The verdict requires every
group to reach one. The denominator n includes voters with missing attributes,
who belong to no group for that attribute.
We check AV, seq-PAV, MES+AV, GJCR+AV, seq-Phragmén and attribute-specific EXO
greedy. Separate and joint EXO welfare prices use exact optima.

Pool, approval and AV seat shares use the full candidate, approval and seat
totals respectively. An empty approval total uses the pool shares. Uncategorized
projects appear in these shares. Named categories receive bounds from proportional_quotas. Its pool and
approval bases are evaluated at tightness 0.5, 0.75 and 1. We record quota
feasibility, both welfare and coverage prices, and total seats outside bounds
for AV and MES+AV. Price is the unrestricted optimum divided by the feasible
optimum. Infeasibility has infinite price and no defined percentage loss.

trials.csv contains the group counts, exact ratios and optima, committees
(zero-based project indices), quota bounds and statuses. summary.csv gives
per-configuration statistics and equal-election means of feasible DIV losses.
Exact single observations have point intervals. Across-election intervals use
the sample standard deviation and a two-sided 95% Student t interval
intersected with the possible loss range, [0,100] percent.
exo_ratio_by_group compares six rules with the EXO threshold in neighborhoods.
The tables retain welfare losses under individual and joint EXO. category_shares
compares three shares in the four elections with most named categories (ties by
instance key). div_price plots mean percentage welfare loss and its interval by
quota basis and tightness. These intervals describe the selected elections.
"""
from __future__ import annotations

import json
import textwrap
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import time

from dataset.experiments import r4_real_prices as r4
from dataset.selection import SELECTED, load_selected
from method.axioms.diversity import check_div, div_feasible, proportional_quotas
from method.axioms.exogenous import check_exo, exo_seats, exo_thresholds
from method.core import InfeasibleError, TooLargeError, UndecidedError, constraint, get_rule
from method.objectives.metrics import group_utilities
from method.optimize.brute import best_committee
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)

EXPERIMENT = "r5"
ATTRIBUTES = ("sex", "age_group", "neighborhood")
RULES = ("av", "seq_pav", "mes+av", "gjcr+av", "seq_phragmen", "exo_greedy")
BASES = ("pool", "approvals")
TIGHTNESS = (0.5, 0.75, 1.0)
CATEGORY = "primary_category"
PRESETS = {"quick": {"instances": ("wola_2018", "srodmiescie_2019")},
           "paper": {"instances": tuple(SELECTED)}}
KEYS = ("measure", "instance", "m", "n", "k", "n_categories", "attribute", "group", "category",
        "rule", "basis", "tightness", "objective")
METRICS = {"exo_check": "degree", "exo_group": "ratio", "exo_price": "loss_percent",
           "category_share": "share", "div_feasible": "feasible", "div_check": "degree",
           "div_price": "loss_percent"}
TRIAL_COLUMNS = (*KEYS, "seed", "attributes", "committee", "satisfied", "degree", "degree_numerator",
                 "degree_denominator", "size", "q_s", "tau_s", "group_utility", "ratio",
                 "ratio_numerator", "ratio_denominator", "units", "total_units", "share",
                 "quota_bounds", *r4.PRICE_COLUMNS)
ERRORS = (TooLargeError, UndecidedError, InfeasibleError)


def _attempt(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ERRORS as error:
        return error


def _group_rows(instance, attribute, rule, committee, seats, thresholds, sizes):
    base = dict(attribute=attribute, rule=rule)
    if isinstance(committee, ERRORS):
        status = r4._status(committee)
        yield {**base, "measure": "exo_check", "status": status}
        for group, q in seats.items():
            yield {**base, "measure": "exo_group", "group": group, "size": sizes[group],
                   "q_s": q, "tau_s": thresholds[group], "status": status}
        return
    base["committee"] = json.dumps(committee)
    utilities = group_utilities(instance, committee, attribute)
    ratios = []
    for group, q in seats.items():
        tau = thresholds[group]
        utility = utilities[group]["total"]
        ratio = Fraction(utility, tau) if tau else Fraction(1)
        ratios.append(ratio)
        yield {**base, "measure": "exo_group", "group": group, "size": utilities[group]["size"],
               "q_s": q, "tau_s": tau, "group_utility": utility, "ratio": float(ratio),
               "ratio_numerator": ratio.numerator, "ratio_denominator": ratio.denominator, "status": "ok"}
    result = _attempt(check_exo, instance, committee, attributes=(attribute,))
    if isinstance(result, ERRORS):
        yield {**base, "measure": "exo_check", "status": r4._status(result)}
    else:
        degree = min(ratios, default=Fraction(1))
        yield {**base, "measure": "exo_check", "satisfied": result.satisfied, "degree": result.degree,
               "degree_numerator": degree.numerator, "degree_denominator": degree.denominator,
               "status": "undecided" if result.satisfied is None else "ok"}


def _category_shares(instance, committee):
    categories = tuple(value if value is not None else "Uncategorized"
                       for value in instance.candidate_attributes[CATEGORY])
    pool = Counter(categories)
    approvals = Counter()
    for value, score in zip(categories, instance.approval_scores):
        approvals[value] += score
    masses = {"pool": pool, "approvals": approvals if approvals.total() else pool}
    if not isinstance(committee, ERRORS):
        masses["av"] = Counter(categories[c] for c in committee)
    for category in sorted(pool):
        for basis in ("pool", "approvals", "av"):
            row = dict(measure="category_share", category=category, basis=basis)
            if basis not in masses:
                yield {**row, "status": r4._status(committee)}
            else:
                units, total = masses[basis][category], masses[basis].total()
                yield {**row, "units": units, "total_units": total, "share": units / total, "status": "ok"}


def _price(instance, objective, spec, baselines):
    baseline = baselines[objective]
    if isinstance(baseline, ERRORS):
        return {"status": r4._status(baseline)}
    return r4._constrained_price(instance, objective, spec, baseline)


def _quota_rows(instance, task, committees, baselines):
    prices = {}
    for basis in task["bases"]:
        for tightness in task["tightness"]:
            quotas = proportional_quotas(instance, [CATEGORY], tightness=tightness, basis=basis)
            config = dict(attribute=CATEGORY, basis=basis, tightness=tightness)
            feasible = _attempt(div_feasible, instance, quotas)
            if isinstance(feasible, ERRORS):
                status = r4._status(feasible)
                feasible = False if status == "infeasible" else None
            else:
                status = "undecided" if feasible is None else ("ok" if feasible else "infeasible")
            yield {**config, "measure": "div_feasible", "quota_bounds": json.dumps(quotas[CATEGORY], sort_keys=True),
                   "feasible": feasible, "status": status}
            for rule in ("av", "mes+av"):
                committee = committees[rule]
                result = committee if isinstance(committee, ERRORS) else _attempt(check_div, instance, committee,
                                                                                  quotas=quotas)
                row = {**config, "measure": "div_check", "rule": rule}
                if isinstance(result, ERRORS):
                    yield {**row, "status": r4._status(result)}
                else:
                    yield {**row, "committee": json.dumps(committee), "satisfied": result.satisfied,
                           "degree": result.degree, "status": "undecided" if result.satisfied is None else "ok"}
            spec = constraint("div", quotas=quotas)
            for objective in task["objectives"]:
                key = (tuple(quotas[CATEGORY].items()), objective)
                if key not in prices:
                    if feasible is False:
                        prices[key] = r4._price_fields(getattr(baselines[objective], "value", None), None)
                    else:
                        prices[key] = _price(instance, objective, spec, baselines)
                yield {**config, "measure": "div_price", "objective": objective,
                       "feasible": feasible, **prices[key]}


def _measure(instance, task):
    attributes = [a for a in task["attributes"] if a in instance.voter_attributes
                  and any(v is not None for v in instance.voter_attributes[a])]
    committees = {rule: _attempt(get_rule(rule), instance) for rule in task["rules"] if rule != "exo_greedy"}
    baselines = {obj: _attempt(best_committee, instance, obj, method="auto", lexicographic=False)
                 for obj in task["objectives"]}
    for attribute in attributes:
        seats = exo_seats(instance, attribute)
        thresholds = exo_thresholds(instance, attribute)
        sizes = Counter(instance.voter_attributes[attribute])
        for rule in task["rules"]:
            committee = (_attempt(get_rule(rule), instance, attribute=attribute)
                         if rule == "exo_greedy" else committees[rule])
            yield from _group_rows(instance, attribute, rule, committee, seats, thresholds, sizes)
    for label, attrs in [*((a, (a,)) for a in attributes), ("all", tuple(attributes))]:
        yield {"measure": "exo_price", "attribute": label, "attributes": json.dumps(attrs),
               "objective": "sw", **_price(instance, "sw", constraint("exo", attributes=attrs), baselines)}
    yield from _category_shares(instance, committees["av"])
    yield from _quota_rows(instance, task, committees, baselines)


def trial(task):
    instance = load_selected(task["instance"], k=task["k"])
    base = dict(instance=task["instance"], m=instance.m, n=instance.n, k=instance.k, seed=task["seed"],
                n_categories=len(instance.candidate_groups(CATEGORY)))
    return [{**base, **row} for row in _measure(instance, task)]


def _summary(rows):
    for row in rows:
        metric = METRICS[row["measure"]]
        values = [row[metric]] if row["status"] == "ok" else []
        fields = (*KEYS, "q_s", "tau_s", "price", "price_numerator", "price_denominator")
        yield {**{key: row.get(key) for key in fields}, "scope": "instance", "metric": metric,
               "status": row["status"], **r4._stats(values)}
    cells = {}
    for row in rows:
        if row["measure"] == "div_price":
            key = (row["basis"], row["tightness"], row["objective"])
            cells.setdefault(key, []).append(row)
    for (basis, tightness, objective), group in cells.items():
        values = [r["loss_percent"] for r in group if r["status"] == "ok" and r["feasible"]]
        statuses = {r["status"] for r in group}
        status = "ok" if values else next(s for s in ("undecided", "too_large", "infeasible") if s in statuses)
        stats = r4._stats(values)
        if values:
            stats.update(ci_low=max(0, stats["ci_low"]), ci_high=min(100, stats["ci_high"]))
        yield dict(measure="div_price", scope="across_instances", attribute=CATEGORY, basis=basis,
                   tightness=tightness, objective=objective, metric="loss_percent", status=status,
                   **stats)


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started = time()
    config = PRESETS[preset]
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset, root="dataset"), force=force)
    tasks = [dict(instance=name, k="half", seed=510000 + i, rules=RULES, attributes=ATTRIBUTES,
                  bases=BASES, tightness=TIGHTNESS, objectives=("sw", "cov"))
             for i, name in enumerate(config["instances"])]
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows, columns=TRIAL_COLUMNS)
    write_table(out / "summary.csv", _summary(rows))
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params={**config, "tasks": tasks, "workers": workers},
                   seeds=[task["seed"] for task in tasks],
                   sources=[*r4._sources(__file__, config["instances"]), r4.__file__], started=started)
    return out


def _markers(ax, xs, frame, series, color, label):
    ax.errorbar(xs, frame["mean"], yerr=[frame["mean"] - frame.ci_low, frame.ci_high - frame["mean"]],
                color=color, marker=plotting.marker_for(series), label=label, linestyle="none", markersize=4.5)


def _panels(names, width, height):
    import matplotlib.pyplot as plt
    ncols = min(2, len(names))
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharey=True,
                             figsize=(width * ncols, height * nrows + 0.65))
    for ax in list(axes.flat)[len(names):]:
        ax.remove()
    return fig, list(axes.flat)[:len(names)]


def _neighborhoods(data, dest):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    frame = data[(data.measure == "exo_group") & (data.attribute == "neighborhood")]
    names = list(frame.instance.unique())
    if not names:
        return []
    fig, axes = _panels(names, 3.55, 2.2)
    for ax, name in zip(axes, names):
        panel = frame[frame.instance == name]
        groups = sorted(panel.group.unique())
        ax.axhline(1, **plotting.THEORY_STYLE)
        for j, rule in enumerate(RULES):
            series = panel[panel.rule == rule].set_index("group").reindex(groups)
            _markers(ax, [i + (j - 2.5) * 0.135 for i in range(len(groups))], series, rule,
                     plotting.color_for(rule), plotting.display_name(rule))
        district = r4.LABELS[name].rsplit(" ", 1)[0]
        no_quota = set(panel.loc[panel.q_s == 0, "group"])
        labels = []
        for group in groups:
            label = group.replace("_", " ").removeprefix(district + " ")
            if "," in label:
                label = ",\n".join(part.strip() for part in label.split(","))
            elif " + " in label:
                label = label.replace(" + ", "\n+ ")
            else:
                label = textwrap.fill(label, 10 if len(groups) > 3 else 18, break_long_words=False)
            labels.append(label + ("\n(q = 0)" if group in no_quota else ""))
        ax.set_xticks(range(len(groups)), labels, fontsize=8)
        ax.set_xlim(-0.54, len(groups) - 0.46)
        ax.set_xlabel(r4.LABELS[name])
    axes[0].set_ylim(bottom=0)
    axes[0].yaxis.set_major_locator(MultipleLocator(1))
    fig.align_xlabels(axes)
    fig.supylabel("Group utility / EXO threshold", fontsize=9.5)
    fig.supxlabel("Voter neighborhood (q = 0 gives a ratio of 1 by definition)", fontsize=9)
    handles = [Line2D([], [], linestyle="none", marker=plotting.marker_for(rule), color=plotting.color_for(rule),
                      markersize=5, label=plotting.display_name(rule)) for rule in RULES]
    handles.append(Line2D([], [], **plotting.THEORY_STYLE, label="EXO threshold = 1"))
    # Matplotlib fills legend columns first. Reading across each row matches the marker order.
    fig.legend(handles=[handles[i] for i in (0, 4, 1, 5, 2, 6, 3)], loc="outside upper center",
               ncols=4, fontsize=9, columnspacing=1.2, handlelength=2)
    return r4._finish(fig, dest / "r5_exo_ratio_by_group")


def _category_fig(data, dest, colors):
    frame = data[data.measure == "category_share"]
    ranked = frame[["instance", "n_categories"]].drop_duplicates().sort_values(
        ["n_categories", "instance"], ascending=[False, True])
    names = list(ranked.instance.head(4))
    fig, axes = _panels(names, 5.5, 2.8)
    for ax, name in zip(axes, names):
        panel = frame[frame.instance == name]
        groups = sorted(panel.category.unique(), key=lambda c: (c == "Uncategorized", c))
        for j, (basis, label) in enumerate((("pool", "Project pool"), ("approvals", "Approvals"),
                                            ("av", plotting.display_name("av") + " seats"))):
            series = panel[panel.basis == basis].set_index("category").reindex(groups)
            _markers(ax, [i + (j - 1) * 0.15 for i in range(len(groups))], series, basis, colors[basis], label)
        labels = [c.replace("public transit and roads", "transit & roads").capitalize() for c in groups]
        ax.set_xticks(range(len(groups)), labels, rotation=33, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_xlabel(r4.LABELS[name])
    axes[0].set_ylim(bottom=-0.022)
    fig.align_xlabels(axes)
    fig.supylabel("Share of total (fraction)", fontsize=10)
    fig.supxlabel("Primary project category", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    return r4._finish(fig, dest / "r5_category_shares")


def _div_prices(data, dest, colors):
    import matplotlib.pyplot as plt
    frame = data[(data.scope == "across_instances") & (data.measure == "div_price") & (data.objective == "sw")]
    fig, ax = plt.subplots(figsize=(4.6, 3.05))
    for basis in BASES:
        group = frame[frame.basis == basis].sort_values("tightness")
        color = colors[basis]
        ax.plot(group.tightness, group["mean"], color=color, marker=plotting.marker_for(basis),
                linestyle=plotting.linestyle_for(basis), label=plotting.display_name(basis).capitalize())
        ax.fill_between(group.tightness, group.ci_low, group.ci_high, color=color, alpha=0.16)
    ax.set_xticks(TIGHTNESS)
    ax.set_xlabel("Quota tightness")
    ax.set_ylabel("Mean welfare loss (%, 95% CI)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2)
    return r4._finish(fig, dest / "r5_div_price")


def plot(out_dir, fig_dir=None) -> list[Path]:
    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    plotting.apply_style()
    colors = dict(zip(("av", "approvals", "pool"), plotting.PALETTE))
    return _neighborhoods(data, dest) + _category_fig(data, dest, colors) + _div_prices(data, dest, colors)


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, root="dataset", description=__doc__))
