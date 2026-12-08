"""When do predefined voter groups receive their share, and what does it cost?

Grouped electorates have three voter groups and approval rate 0.2. Quick uses
60 voters, 12 candidates, four seats, homophily 0, .5, 1, and three profiles
per cell. Paper uses (120, 15, 6), homophily 0, .2, .4, .6, .8, 1, and 60
profiles per cell. The two size profiles are equal groups and a 3:2:1 split.
Independent profile seeds start at 700000 (quick) or 710000 (paper), in size,
homophily, replicate order. Each profile is shared across rules and constraints.
The label_only comparison copies the source group with probability rho in
{0, .25, .5, .75, 1}, otherwise drawing a uniform label. The same attribute
seed (profile seed + 100000) couples these five comparisons within a profile.

In the cross_cutting part, 120 voters elect six winners from two blocks of
seven candidates. The first block's approvals depend on the balanced group
attribute. The second block's approvals depend on t2, drawn by copying group
with probability rho or taking a uniform label, redrawing if a label is absent.
Both blocks use approval rate .2 and the same homophily (.4, .6, .8 or 1).
Each (homophily, rho) cell has three independent profiles in quick and 60 in
paper. First-block seeds start at 701000 or 720000 in homophily, rho, replicate
order. The t2 and second-block seeds add 100000 and 200000, respectively.

For each rule, satisfied is the 0/1 verdict for JR, EJR+ or single-attribute
EXO. EXO degree is the minimum group utility divided by the sum of its q
largest candidate scores, where q is its floor-proportional seat entitlement.
A zero group threshold contributes one. Welfare counts approvals of winners,
coverage counts voters approving a winner, and score_share divides the
committee's score by the exact unrestricted optimum. For EXO, JR, EJR+ and
EXO with EJR+, price divides the unrestricted optimum by the constrained one
for each objective. The cross-cutting part measures feasibility, exact welfare
price and percent welfare loss for each attribute alone and for both together.
Every group threshold uses approvals across both blocks. Loss is 100 times one
minus the reciprocal price. A zero-over-zero ratio is one. Proven infeasibility gives a zero feasibility
observation, an infinite price with status infeasible, and no loss observation.

trials.csv identifies each measured quantity, seed and committee. Exact ratios
have numerator and denominator columns (1/0 denotes infinity). summary.csv
gives counts, sample SD, range and 95% intervals by configuration. Binary
means use Wilson intervals. Other means use Student t intervals intersected
with the metric's range. manifest.json records the design and source hashes.
exo_by_rule plots EXO pass rates, and prices plots mean feasible welfare loss,
both by homophily for equal and unequal electorates. two_attributes plots joint
EXO feasibility against copy probability for each cross-cutting homophily.
Lines, markers and pointwise intervals share the measured x values. Wider
strokes and larger hollow markers keep coincident estimates visible.
"""
import math
import random
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist, fmean, stdev

from method.axioms.exogenous import exo_thresholds
from method.core import InfeasibleError, Instance, TooLargeError, UndecidedError, constraint, get_objective, get_rule
from method.objectives.metrics import group_utilities
from method.optimize.brute import best_committee
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.generators.attributes import add_voter_attribute, grouped_electorate

EXPERIMENT = "e07"
RULES = ("av", "seq_pav", "greedy_cc+av", "gjcr+av", "mes+av", "seq_phragmen", "exo_greedy")
REQUIREMENTS = ("exo", "jr", "ejr+", "exo & ejr+")
TWO_ATTRIBUTES = "exo(group,t2)"
CROSS_ATTRIBUTES = (("group",), ("t2",), ("group", "t2"))
RHO = (0, .25, .5, .75, 1)
PRESETS = {
    "quick": dict(n=60, m=12, k=4, homophily=(0, .5, 1), repetitions=3, seed_start=700000,
                  group_sizes=((20, 20, 20), (30, 20, 10)), cross_seed_start=701000),
    "paper": dict(n=120, m=15, k=6, homophily=(0, .2, .4, .6, .8, 1), repetitions=60,
                  seed_start=710000, group_sizes=((40, 40, 40), (60, 40, 20)), cross_seed_start=720000),
}


def _call(fn, *args, **kwargs):
    """Keep a failed measurement local to the rule, objective or checker."""
    try:
        result = fn(*args, **kwargs)
    except TooLargeError:
        return "too_large", None
    except UndecidedError:
        return "undecided", None
    except InfeasibleError:
        return "infeasible", None
    return ("undecided" if result is None else "ok"), result


def _optimum(instance, objective, constraints=()):
    status, result = _call(best_committee, instance, objective, constraints)
    if result is not None and not result.feasible:
        status = "infeasible"
    return status, result


def _measure(metric, value=None, *, status="ok", **fields):
    num = den = None
    if isinstance(value, (int, Fraction)):
        num, den = value.numerator, value.denominator
    elif value == math.inf:
        num, den = 1, 0
    return dict(**fields, metric=metric, status=status, value=None if value is None else float(value),
                numerator=num, denominator=den)


def _members(committee):
    return " ".join(map(str, committee)) if committee is not None else None


def _feasibility(status, **fields):
    if status in ("ok", "infeasible"):
        return _measure("feasible", int(status == "ok"), **fields)
    return _measure("feasible", status=status, **fields)


def _ratio(a, b):
    return Fraction(a, b) if b else (math.inf if a else Fraction(1))


def _price_rows(free, limited, **fields):
    free_status, unrestricted = free
    status, constrained = limited
    best = unrestricted.value if unrestricted is not None else None
    attained = constrained.value if constrained is not None else None
    committee = constrained.committee if constrained is not None else None
    fields.update(optimum=best, score=attained, committee=_members(committee))
    if status == "ok":
        status = free_status
    price = loss = None
    if status == "ok":
        price = _ratio(best, attained)
        loss = 100 * (1 - _ratio(attained, best))
    elif status == "infeasible":
        price = math.inf
    return [_measure("price", price, status=status, **fields),
            _measure("loss_pct", loss, status=status, **fields)]


def _score_share(instance, election, reference, objective, **fields):
    status, committee = election
    score = get_objective(objective)(instance, committee) if status == "ok" else None
    ref_status, result = reference
    best = result.value if result is not None else None
    if status == "ok":
        status = ref_status
    share = _ratio(score, best) if status == "ok" else None
    return _measure("score_share", share, status=status, objective=objective,
                    score=score, optimum=best, committee=_members(committee), **fields)


def _checked(instance, election, spec):
    status, committee = election
    if status != "ok":
        return status, None
    status, result = _call(spec.check, instance, committee)
    if result is not None and result.satisfied is None:
        status = "undecided"
    return status, result


def _rule_observations(instance, free, exo, rules):
    rows = []
    targets = exo_thresholds(instance, "group")
    for name in rules:
        options = {"attribute": "group"} if name == "exo_greedy" else {}
        election = _call(get_rule(name), instance, **options)
        _, committee = election
        for spec in (exo, constraint("jr"), constraint("ejr+")):
            checked, result = _checked(instance, election, spec)
            fields = dict(rule=name, constraint=spec.name, committee=_members(committee), status=checked)
            rows.append(_measure("satisfied", int(result.satisfied) if checked == "ok" else None, **fields))
            if spec.name == "exo":
                degree = None
                if checked == "ok":
                    totals = group_utilities(instance, committee, "group")
                    degree = min((Fraction(totals[g]["total"], t) if t else Fraction(1)
                                  for g, t in targets.items()), default=Fraction(1))
                rows.append(_measure("degree", degree, **fields))
        for objective, reference in free.items():
            rows.append(_score_share(instance, election, reference, objective, rule=name))
    return rows


def _constraint_observations(instance, free, label, specs):
    rows = []
    for objective, reference in free.items():
        limited = _optimum(instance, objective, specs)
        if objective == "sw":
            rows.append(_feasibility(limited[0], constraint=label))
        rows.extend(_price_rows(reference, limited, objective=objective, constraint=label))
    return rows


def _cross_cutting(n, m1, m2, k, *, homophily, rho, seed, attribute_seed, second_block_seed,
                   groups=3, approval_rate=.2):
    """Join two approval blocks after aligning their voters within t2 groups."""
    if n < groups or not 0 <= rho <= 1:
        raise ValueError("All groups need a voter and rho must lie in [0, 1]")
    options = dict(groups=groups, homophily=homophily, approval_rate=approval_rate)
    first = grouped_electorate(n, m1, k, seed=seed, **options)
    group = first.voter_attributes["group"]
    rng = random.Random(attribute_seed)
    while True:
        t2 = tuple(v if rng.random() < rho else rng.randrange(groups) for v in group)
        counts = tuple(t2.count(v) for v in range(groups))
        if all(counts):
            break
    second = grouped_electorate(n, m2, k, seed=second_block_seed, group_sizes=counts, **options)
    # voter_groups lists the second block's voters of each label in index order.
    source = {v: iter(indices) for v, indices in second.voter_groups("group").items()}
    ballots = tuple(left.union(m1 + c for c in second.approvals[next(source[v])])
                    for left, v in zip(first.approvals, t2))
    return Instance(ballots, m1 + m2, k, voter_attributes={"group": group, "t2": t2},
                    candidate_attributes={"group": first.candidate_attributes["group"] + (None,) * m2,
                                          "t2": (None,) * m1 + second.candidate_attributes["group"]})


def _cross_trial(task):
    names = ("n", "m1", "m2", "k", "homophily", "rho", "seed", "attribute_seed",
             "second_block_seed", "groups", "approval_rate")
    settings = {name: task[name] for name in names}
    instance = _cross_cutting(**settings)
    fields = dict(settings, m=instance.m, part="cross_cutting", replicate=task["replicate"], size_profile="equal")
    for name, column in (("group", "group_sizes"), ("t2", "t2_sizes")):
        sizes = instance.voter_groups(name)
        fields[column] = " ".join(str(len(sizes[v])) for v in range(task["groups"]))
    free = {"sw": _optimum(instance, "sw")}
    rows = []
    for attributes in CROSS_ATTRIBUTES:
        label = f"exo({','.join(attributes)})"
        specs = (constraint("exo", attributes=attributes),)
        rows.extend(_constraint_observations(instance, free, label, specs))
    return [{**fields, **row} for row in rows]


def trial(task):
    """Measure a grouped or cross-cutting electorate with the task's fixed seeds."""
    if task.get("part") == "cross_cutting":
        return _cross_trial(task)
    instance = grouped_electorate(task["n"], task["m"], task["k"], groups=task["groups"],
                                  group_sizes=task["group_sizes"], homophily=task["homophily"],
                                  approval_rate=task["approval_rate"], seed=task["seed"])
    free = {obj: _optimum(instance, obj) for obj in ("sw", "cov")}
    exo = constraint("exo", attributes=("group",))
    jr, ejr_plus = constraint("jr"), constraint("ejr+")
    rows = _rule_observations(instance, free, exo, task["rules"])
    for name, specs in zip(REQUIREMENTS, ((exo,), (jr,), (ejr_plus,), (exo, ejr_plus))):
        rows.extend(_constraint_observations(instance, free, name, specs))

    for rho in task["rho"]:
        augmented = add_voter_attribute(instance, "t2", groups=task["groups"], seed=task["attribute_seed"],
                                        source="group", correlation=rho)
        joint = (constraint("exo", attributes=("group", "t2")),)
        observations = _constraint_observations(augmented, {"sw": free["sw"]}, TWO_ATTRIBUTES, joint)
        rows.extend(dict(row, part="label_only", rho=rho, attribute_seed=task["attribute_seed"])
                    for row in observations)

    profile = {key: task[key] for key in ("n", "m", "k", "replicate", "seed", "size_profile", "homophily")}
    profile.update(part="grouped", group_sizes=" ".join(map(str, task["group_sizes"])),
                   max_approval_score=max(instance.approval_scores))
    return [{**profile, **row} for row in rows]


def _summarize(rows, keys):
    from scipy.stats import t

    keys = (*keys, "rule", "constraint", "objective", "metric", "status")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row["value"])
    critical = {}
    z = NormalDist().inv_cdf(.975)
    summary = []
    for key, values in groups.items():
        fields = dict(zip(keys, key))
        n = len(values)
        stats = dict(count=n, mean=None, std=None, min=None, max=None, ci_low=None, ci_high=None)
        if fields["status"] == "ok":
            mean = fmean(values)
            sd = stdev(values) if n > 1 and math.isfinite(mean) else None
            stats.update(mean=mean, std=sd, min=min(values), max=max(values))
            metric = fields["metric"]
            if metric in ("satisfied", "feasible"):
                center = (mean + z*z/(2*n)) / (1 + z*z/n)
                radius = z * math.sqrt(mean*(1-mean)/n + z*z/(4*n*n)) / (1 + z*z/n)
                stats.update(ci_low=0 if mean == 0 else center-radius,
                             ci_high=1 if mean == 1 else center+radius)
            elif sd is not None:
                if n not in critical:
                    critical[n] = t.ppf(.975, n-1)
                radius = critical[n] * sd / math.sqrt(n)
                lower = 1 if metric == "price" else 0
                upper = {"loss_pct": 100, "score_share": 1}.get(metric, math.inf)
                stats.update(ci_low=max(lower, mean-radius), ci_high=min(upper, mean+radius))
        summary.append({**fields, **stats})
    return summary


def _write_run(out, *, experiment, preset, params, tasks, workers, fn, keys, sources, started):
    rows = [row for batch in run_trials(fn, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", _summarize(rows, keys))
    seeds = defaultdict(list)
    for task in tasks:
        for key, value in task.items():
            if key.endswith("seed"):
                seeds[key].append(value)
    write_manifest(out, experiment=experiment, preset=preset, params=params, seeds=seeds,
                   sources=[*sources, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
                            "synthetic_exp/plotting.py"], started=started, extra={"workers": workers})
    return out


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    """Write raw measurements, pointwise summaries and provenance."""
    started = time.time()
    cross = dict(n=120, m1=7, m2=7, k=6, homophily=(.4, .6, .8, 1), second_block_seed_offset=200000)
    params = dict(PRESETS[preset], groups=3, approval_rate=.2, rho=RHO, rules=RULES,
                  requirements=REQUIREMENTS, attribute_seed_offset=100000, cross_cutting=cross)
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset), force=force)
    tasks = []
    for size_profile, sizes in zip(("equal", "unequal"), params["group_sizes"]):
        for h in params["homophily"]:
            for rep in range(params["repetitions"]):
                seed = params["seed_start"] + len(tasks)
                tasks.append(dict(n=params["n"], m=params["m"], k=params["k"], groups=params["groups"],
                                  approval_rate=params["approval_rate"], size_profile=size_profile,
                                  group_sizes=sizes, homophily=h, replicate=rep, seed=seed, rules=RULES,
                                  rho=RHO, attribute_seed=seed + params["attribute_seed_offset"]))
    seed = params["cross_seed_start"]
    for h in cross["homophily"]:
        for rho in RHO:
            for rep in range(params["repetitions"]):
                tasks.append(dict(part="cross_cutting", n=cross["n"], m1=cross["m1"], m2=cross["m2"],
                                  k=cross["k"], groups=params["groups"], approval_rate=params["approval_rate"],
                                  homophily=h, rho=rho, replicate=rep, seed=seed,
                                  attribute_seed=seed + params["attribute_seed_offset"],
                                  second_block_seed=seed + cross["second_block_seed_offset"]))
                seed += 1
    return _write_run(out, experiment=EXPERIMENT, preset=preset, params=params, tasks=tasks,
                      workers=workers, fn=trial, keys=("part", "n", "m", "k", "size_profile", "group_sizes",
                                                      "homophily", "rho"), sources=[__file__], started=started)


def _line(ax, data, x, label, style, index, total, *, color=None):
    """Draw each estimate at its measured x, with wider series behind narrower ones."""
    if data.empty:
        return
    data = data.sort_values(x)
    xs = data[x].to_numpy(dtype=float)
    y = data["mean"].to_numpy(dtype=float)
    low, high = (data[key].to_numpy(dtype=float) for key in ("ci_low", "ci_high"))
    color = color or plotting.color_for(style)
    layers_above = total - index - 1
    ax.errorbar(xs, y, yerr=[(y-low).clip(min=0), (high-y).clip(min=0)], fmt="none", ecolor=color,
                elinewidth=.65 + .18 * layers_above, capsize=1.6 + .45 * layers_above, capthick=.7, zorder=1.9)
    ax.plot(xs, y, label=label, color=color, linestyle=plotting.linestyle_for(style),
            linewidth=1.1 + .55 * layers_above, marker=plotting.marker_for(style),
            markersize=3.4 + 1.35 * layers_above, markeredgewidth=.85, markerfacecolor="none" if layers_above else color)


def _rate_axis(ax, low=0):
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    # Keep an all-success panel readable while showing its complete Wilson intervals.
    bottom = max(0, math.floor((low-.035)*10)/10)
    ax.set_ylim(bottom - .045*(1-bottom), 1 + .045*(1-bottom))
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def _save(fig, axes, stem, columns, *, legend_title=None):
    import matplotlib.pyplot as plt

    entries = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles))
    if entries:
        fig.legend(entries.values(), entries.keys(), loc="outside lower center", title=legend_title, title_fontsize=8,
                   ncols=min(columns, len(entries)), fontsize=8, columnspacing=1.25)
    paths = plotting.save_figure(fig, stem)
    plt.close(fig)
    return paths


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Render the three figures using only summary.csv as input data."""
    import matplotlib.pyplot as plt

    plotting.apply_style()
    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    data = data[data.status == "ok"]
    grouped = data[data.part == "grouped"]
    paths = []
    for slug in ("exo_by_rule", "prices"):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35), sharey=True)
        if slug == "exo_by_rule":
            selected = grouped[(grouped.metric == "satisfied") & (grouped.constraint == "exo")]
            series, column, ylabel = RULES, "rule", "Committees satisfying EXO"
        else:
            selected = grouped[(grouped.metric == "loss_pct") & (grouped.objective == "sw")]
            series, column, ylabel = REQUIREMENTS, "constraint", "Mean welfare loss (%)"
        for ax, profile in zip(axes, ("equal", "unequal")):
            panel = selected[selected.size_profile == profile]
            for i, item in enumerate(series):
                if item == "exo & ejr+":
                    label = " and ".join(map(plotting.display_name, ("exo", "ejr+")))
                    style, color = "ejr+", plotting.NEUTRAL_DARK
                else:
                    label, style, color = plotting.display_name(item), item, None
                _line(ax, panel[panel[column] == item], "homophily", label, style, i, len(series), color=color)
            ax.set_xticks(sorted(selected.homophily.unique()))
            ax.set_xlabel(f"Homophily · {profile} groups")
        axes[0].set_ylabel(ylabel)
        if slug == "prices":
            axes[0].set_ylim(bottom=-.045 * max(1, axes[0].get_ylim()[1]))
        else:
            low = selected.ci_low.min()
            _rate_axis(axes[0], low if math.isfinite(low) else 0)
        paths.extend(_save(fig, axes, dest / f"{EXPERIMENT}_{slug}", 4))

    joint = data[(data.part == "cross_cutting") & (data.constraint == TWO_ATTRIBUTES) & (data.metric == "feasible")]
    levels = sorted(joint.homophily.unique())
    fig, ax = plt.subplots(figsize=(4.7, 3.1))
    for i, (h, color) in enumerate(zip(levels, plotting.sequential_colors(len(levels)))):
        _line(ax, joint[joint.homophily == h], "rho", f"h = {h:g}", "exo", i, len(levels), color=color)
    ax.set_xticks(sorted(joint.rho.unique()))
    ax.set_xlabel("Attribute-copy probability (ρ)")
    ax.set_ylabel("Joint EXO feasibility")
    low = joint.ci_low.min()
    _rate_axis(ax, low if math.isfinite(low) else 0)
    paths.extend(_save(fig, (ax,), dest / f"{EXPERIMENT}_two_attributes", 4))
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
