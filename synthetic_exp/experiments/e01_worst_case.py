"""Do three worst-case approval elections attain the paper's prices, and which rules attain them?

In A (Section 4.1.1), k = s² = n. A bloc of s voters approves the same k
candidates and each other voter has a private candidate. Quick uses s = 2, 3
and paper uses 2 through 8. In B (Section 4.3.1), k voters approve the same
k/2 candidates and another k voters each have a private candidate. Quick uses
k = 2, 4, 6 and paper uses even k through 16, then 20, 24, 30. In C (Section
4.1.2), each of k exogenous groups has r voters. One group approves the same k
candidates and each other voter has a private candidate. Quick crosses k = 2, 3
with r = 2, 4. Paper crosses k = 2, 3, 4, 6 with r = 1, 2, 4, 8, 16, 32.
The constructions and rules are deterministic. Their seed identifiers are
100000 + s, 200000 + k and 300000 + 1000k + r, respectively.

Social welfare counts approvals of elected candidates with multiplicity.
Coverage counts voters with at least one approved winner. A price divides
the unrestricted size-k optimum by the best value satisfying the named
axiom. A rule ratio divides the same optimum by the elected committee's
score. A records JR and EJR+ verdicts for each rule, and C records EXO for
the group attribute. Rule ratios use one unrestricted optimum per instance.
When a registered CC completion exceeds its enumeration limit, the ILP fixes
the same first stage and maximizes coverage, then welfare, with lexicographic
ties. All price comparisons use reduced fractions. Enumeration
uses the registered checkers, reusing verdicts for interchangeable committees
in A and B. Above three million committees the price solver uses integer
programming for JR, EJR+ and EXO. In A the other five axioms are tested at
s = 2, 3 and in B they are tested through k = 16.

trials.csv contains one row per price or rule, including the scores, exact
ratios, rule committees and solver outcomes. summary.csv gives counts, means,
standard deviations, extrema and 95% intervals for each configuration. Each
configuration exhausts a deterministic population of one, so its standard
deviation is zero and its interval is the observed value. manifest.json records
parameters, seeds, versions, timing and source hashes.

In e01_sw_jr and e01_cov_pjr the top panel compares exact prices (nested
markers at ties) with theory. Each lower panel compares one rule with the
same family curve on common axes. In A, s²/(2s-1) gives both the family price
and the Brill–Peters upper bound at square k. The second curve is sqrt(k)/2.
In B, the reference price is 1 for JR and (4k-2)/(3k) for the stronger
axioms. The horizontal upper bound is 4/3.
In e01_sw_exo, follow each k across the logarithmic group-size axis. Open
squares show exact prices, inner dots show EXO greedy with AV completion,
colored curves give kr/(r+k-1) and horizontal lines mark the limits k.
"""
from __future__ import annotations

import json
import math
import os
from fractions import Fraction
from pathlib import Path
from time import time

from method.core import InfeasibleError, TooLargeError, UndecidedError, constraint, get_objective, get_rule
from method.optimize.brute import best_committee, committee_count
from method.optimize.price import price_exact
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.generators.worst_case import elkind_coverage, exo_single_attribute, lackner_skowron

try:
    from synthetic_exp.plotting import sequential_colors
except ImportError:
    def sequential_colors(n):
        from matplotlib.colors import LinearSegmentedColormap, to_hex
        ramp = LinearSegmentedColormap.from_list("seq_blue", ["#9ec5f4", "#257de0", "#0b3a75"])
        return [to_hex(ramp(i / max(1, n - 1))) for i in range(n)]


EXPERIMENT = "e01"
PRESETS = {
    "quick": {"s": (2, 3), "coverage_k": (2, 4, 6), "exo_k": (2, 3), "r": (2, 4)},
    "paper": {"s": tuple(range(2, 9)), "coverage_k": (*range(2, 17, 2), 20, 24, 30),
              "exo_k": (2, 3, 4, 6), "r": (1, 2, 4, 8, 16, 32)},
}
AXIOMS = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")
RULES = ("av", "seq_cc", "seq_pav", "greedy_cc+av", "greedy_cc+cc", "gjcr+av",
         "gjcr+cc", "mes+av", "mes+cc", "mes+phragmen", "seq_phragmen")
ENUMERATION_LIMIT = 3_000_000
_STATUS = {TooLargeError: "too_large", UndecidedError: "undecided", InfeasibleError: "infeasible"}
_CONFIG = ("part", "family", "k", "s", "r", "objective", "measure", "entity")
_RAW_COLUMNS = (*_CONFIG, "n", "m", "seed", "status", "method", "value", "optimum", "attained",
                "price_num", "price_den", "closed_num", "closed_den", "matches_closed_form",
                "ratio_num", "ratio_den", "committee", "satisfies_jr", "satisfies_ejr_plus",
                "satisfies_exo", "detail")


def _tasks(grid):
    tasks = []
    for s in grid["s"]:
        tasks.append(dict(part="A", family="lackner_skowron", k=s * s, s=s, r=None, objective="sw",
                          axioms=AXIOMS if s <= 3 else ("jr", "ejr+"), rules=RULES, seed=100000 + s))
    for k in grid["coverage_k"]:
        tasks.append(dict(part="B", family="elkind_coverage", k=k, s=None, r=None, objective="cov",
                          axioms=AXIOMS if k <= 16 else ("jr", "ejr+"), rules=(*RULES, "cc"), seed=200000 + k))
    for k in grid["exo_k"]:
        for r in grid["r"]:
            tasks.append(dict(part="C", family="exo_single_attribute", k=k, s=None, r=r, objective="sw",
                              axioms=("exo",), rules=("exo_greedy",), seed=300000 + 1000 * k + r))
    return tasks


def _closed_form(task, axiom):
    k = task["k"]
    if task["part"] == "A":
        return Fraction(k, 2 * task["s"] - 1)
    if task["part"] == "B":
        return Fraction(1) if axiom == "jr" else Fraction(4 * k - 2, 3 * k)
    r = task["r"]
    return Fraction(k * r, r + k - 1)


def _enumerated_constraint(instance, spec):
    """Cache verdicts only if the actual ballots admit the bloc/private-voter symmetry."""
    (bloc, _), *private = instance.ballot_types
    if (len(bloc) + len(private) != instance.m or
            any(n != 1 or len(b) != 1 or not bloc.isdisjoint(b) for b, n in private)):
        return spec
    verdicts = {}

    def holds(election, members):
        # Permuting bloc candidates and simultaneously relabeling private voter/candidate
        # pairs preserves every endogenous axiom. The shared seat count identifies an orbit.
        shared = len(bloc.intersection(members))
        if shared not in verdicts:
            verdicts[shared] = spec.holds(election, members)
        return verdicts[shared]

    return holds


def _cc_completion_ilp(instance, base):
    """Fix the first stage and optimize coverage, then welfare, then candidate indices."""
    partial = set(get_rule(base)(instance))
    attribute = "e01_first_stage"
    fixed = instance.with_attributes(candidate={attribute: tuple(c in partial for c in range(instance.m))})
    quotas = {attribute: {True: (len(partial), len(partial))}}
    # One additional covered voter outweighs the full range of total welfare.
    # These Thiele weights are proportional to (n*k + 1)*coverage + welfare.
    weights = (Fraction(1),) + (Fraction(1, instance.n * instance.k + 2),) * (instance.k - 1)
    result = best_committee(fixed, weights, (constraint("div", quotas=quotas),), limit=0, lexicographic=True)
    if not result.feasible:
        raise InfeasibleError(f"No coverage completion of {sorted(partial)}")
    return result.committee


def _committee(instance, name):
    params = {"attribute": "group", "completion": "av"} if name == "exo_greedy" else {}
    try:
        return get_rule(name)(instance, **params), "registered"
    except TooLargeError:
        if not name.endswith("+cc"):
            raise
    return _cc_completion_ilp(instance, name.removesuffix("+cc")), "ilp_completion"


def trial(task) -> list[dict]:
    """Measure all requested axioms and rules on one deterministic construction."""
    part, k, objective = task["part"], task["k"], task["objective"]
    if part == "A":
        instance = lackner_skowron(task["s"])
    elif part == "B":
        instance = elkind_coverage(k)
    else:
        instance = exo_single_attribute(k, task["r"])
    base = {key: task[key] for key in ("part", "family", "k", "s", "r", "objective", "seed")}
    base.update(n=instance.n, m=instance.m)
    enumerate_prices = committee_count(instance.m, k) <= ENUMERATION_LIMIT
    try:
        # All rule ratios for this instance have the same exact numerator.
        optimum = best_committee(instance, objective, lexicographic=False).value
        optimum_error = None
    except (TooLargeError, UndecidedError, InfeasibleError) as exc:
        optimum, optimum_error = None, exc

    score = get_objective(objective)
    rows = []
    for measure, names in (("price", task["axioms"]), ("rule_ratio", task["rules"])):
        for name in names:
            row = dict(base, measure=measure, entity=name, status="ok", optimum=optimum)
            rows.append(row)
            if measure == "price":
                closed = _closed_form(task, name)
                row.update(closed_num=closed.numerator, closed_den=closed.denominator,
                           method="enumeration" if enumerate_prices else "ilp")
            try:
                if optimum_error is not None:
                    raise optimum_error
                if measure == "price":
                    spec = constraint("exo", attributes=("group",)) if name == "exo" else constraint(name)
                    if enumerate_prices and part in ("A", "B"):
                        spec = _enumerated_constraint(instance, spec)
                    value = price_exact(instance, objective, (spec,))
                    if value == math.inf:
                        # Every candidate in these families has an approval and k is positive.
                        raise InfeasibleError(f"No feasible {name} committee")
                    if not isinstance(value, Fraction):
                        raise TypeError(f"Expected an exact price for {name}, got {value!r}")
                    row.update(value=float(value), price_num=value.numerator, price_den=value.denominator,
                               matches_closed_form=value == closed, attained=Fraction(optimum) / value)
                else:
                    members, row["method"] = _committee(instance, name)
                    members = instance.committee(members, size=k)
                    attained = score(instance, members)
                    value = Fraction(optimum, attained)
                    row.update(value=float(value), ratio_num=value.numerator, ratio_den=value.denominator,
                               attained=attained, committee=json.dumps(members))
                    if part == "A":
                        row["satisfies_jr"] = constraint("jr").holds(instance, members)
                        row["satisfies_ejr_plus"] = constraint("ejr+").holds(instance, members)
                    elif part == "C":
                        row["satisfies_exo"] = constraint("exo", attributes=("group",)).holds(instance, members)
            except (TooLargeError, UndecidedError, InfeasibleError) as exc:
                row.update(status=_STATUS[type(exc)], detail=str(exc))
                if measure == "price" and isinstance(exc, InfeasibleError):
                    row.update(value=math.inf, matches_closed_form=False)
    return rows


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    """Write raw measurements and deterministic configuration summaries, checking all prices."""
    started = time()
    cpu_start = sum(os.times()[:4])  # User and system time of the parent and its children.
    tasks = _tasks(PRESETS[preset])
    out = fresh_output_dir(out_dir if out_dir is not None else results_dir(EXPERIMENT, preset), force=force)
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    write_table(out / "trials.csv", rows, columns=_RAW_COLUMNS)
    summary = []
    for row in rows:
        ok = row["status"] == "ok"
        value = row["value"] if ok else None
        summary.append({**{key: row[key] for key in _CONFIG}, "status": row["status"],
                        "count": int(ok), "mean": value, "std": 0.0 if ok else None,
                        "min": value, "max": value, "ci_low": value, "ci_high": value})
    write_table(out / "summary.csv", summary)
    for row in rows:
        if row.get("matches_closed_form") is False:
            measured = f"{row['price_num']}/{row['price_den']}" if "price_num" in row else "infinity"
            raise AssertionError(f"{row['family']} (s={row['s']}, k={row['k']}, r={row['r']}, "
                                 f"n={row['n']}, m={row['m']}): {row['objective']} price of {row['entity']} "
                                 f"is {measured}, expected {row['closed_num']}/{row['closed_den']}. "
                                 f"Measurements saved in {out / 'trials.csv'}")
    write_manifest(out, experiment=EXPERIMENT, preset=preset, started=started,
                   params={"workers": workers, "enumeration_limit": ENUMERATION_LIMIT, "tasks": tasks},
                   seeds=[task["seed"] for task in tasks],
                   sources=(__file__, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
                            "synthetic_exp/plotting.py"),
                   extra={"compute_cpu_seconds": sum(os.times()[:4]) - cpu_start})
    return out


def _observations(ax, data, ticks, x, name, label, *, points=False, color=None, marker=None,
                  size=3.7, hollow=False):
    """Leave gaps at unavailable sizes and draw the recorded 95% intervals."""
    values = data[data["status"] == "ok"].set_index(x).reindex(ticks)
    mean = values["mean"].to_numpy(dtype=float)
    errors = (mean - values["ci_low"].to_numpy(dtype=float), values["ci_high"].to_numpy(dtype=float) - mean)
    color = color or plotting.color_for(name)
    bars = ax.errorbar(ticks, mean, yerr=errors, color=color,
                       marker=marker or plotting.marker_for(name), markersize=size,
                       markerfacecolor="none" if hollow else color,
                       linestyle="none" if points else plotting.linestyle_for(name),
                       linewidth=1.6, elinewidth=0.8, label="_nolegend_", zorder=3)
    bars.lines[0].set_label(label)
    return bars.lines[0]


def _endogenous_figure(frame, part, destination):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    data = frame[frame["part"] == part]
    ks = sorted(data["k"].unique())
    grid = np.linspace(ks[0], ks[-1], 201)
    if part == "A":
        curve = grid / (2 * np.sqrt(grid) - 1)
        other = np.sqrt(grid) / 2
        curve_label = "Family and Brill–Peters EJR+ bound\n" + r"$k/(2\sqrt{k}-1)$"
        other_label = r"Elkind et al. lower-bound scale  $\sqrt{k}/2$"
        prices, slug, objective = ("jr", "ejr+"), "sw_jr", "sw"
    else:
        curve = (4 * grid - 2) / (3 * grid)
        other = np.full_like(grid, 4 / 3)
        curve_label = r"Family  $(4k-2)/(3k)$"
        other_label = r"Upper bound  $4/3$"
        prices, slug, objective = ("pjr", "ejr+", "jr"), "cov_pjr", "cov"

    fig = plt.figure(figsize=(7.4, 5.6), layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=(1.45, 3.0))
    top = rows[0].subgridspec(1, 2, width_ratios=(1.2, 1))
    ax = fig.add_subplot(top[0])
    key = fig.add_subplot(top[1])
    key.set_axis_off()
    ax.plot(grid, curve, label=curve_label, **plotting.THEORY_STYLE)
    ax.plot(grid, other, label=other_label, **plotting.THEORY_STYLE)
    for index, name in enumerate(prices):
        group = data[(data["measure"] == "price") & (data["entity"] == name)]
        _observations(ax, group, ks, "k", name, f"{plotting.display_name(name)} price",
                      points=True, size=10 - 3 * index, hollow=index < len(prices) - 1)
    handles, labels = ax.get_legend_handles_labels()
    key.legend(handles, labels, loc="center left", borderaxespad=0, fontsize=8, labelspacing=0.65)
    ax.set_xticks(ks)
    ax.tick_params(labelsize=8)

    values = np.concatenate((curve, other, data.loc[data["status"] == "ok", "mean"]))
    low, high = values.min(), values.max()
    margin = 0.075 * max(high - low, 0.1)
    ax.set_ylim(low - margin, high + margin)
    small = rows[1].subgridspec(3, 4)
    rules = data[(data["measure"] == "rule_ratio") & (data["status"] == "ok")]["entity"].unique()
    for index, name in enumerate(rules):
        panel = fig.add_subplot(small[index // 4, index % 4])
        group = data[(data["measure"] == "rule_ratio") & (data["entity"] == name)]
        panel.plot(grid, curve, **plotting.THEORY_STYLE)
        line = _observations(panel, group, ks, "k", name, plotting.display_name(name), size=3)
        panel.legend(handles=[line], loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=7.4,
                     borderaxespad=0, borderpad=0, handlelength=1.5, handletextpad=0.4)
        panel.set_xlim(ax.get_xlim())
        panel.set_ylim(ax.get_ylim())
        panel.set_xticks(sorted({ks[0], ks[len(ks) // 2], ks[-1]}))
        panel.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=(1, 2, 2.5, 5, 10)))
        panel.tick_params(labelsize=7, labelleft=index % 4 == 0)
    fig.supxlabel(r"Committee size $k$ (seats)", fontsize=9)
    fig.supylabel(f"{plotting.display_name(objective).capitalize()} ratio (optimum / attained)", fontsize=9)
    paths = plotting.save_figure(fig, destination / f"{EXPERIMENT}_{slug}")
    plt.close(fig)
    return paths


def _exo_figure(frame, destination):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import StrMethodFormatter

    data = frame[frame["part"] == "C"]
    ks, rs = sorted(data["k"].unique()), sorted(data["r"].unique())
    grid = np.geomspace(rs[0], rs[-1], 201)
    fig, ax = plt.subplots(figsize=(7.0, 3.2), layout="constrained")
    handles = []
    # Use the shared square glyph for exact solutions and the rule's own dot.
    exact_marker = plotting.marker_for("optimum+cc")
    for k, color in zip(ks, sequential_colors(len(ks))):
        group = data[data["k"] == k]
        style = {**plotting.THEORY_STYLE, "color": color}
        line, = ax.plot(grid, k * grid / (grid + k - 1), label=rf"$k = {k}$", **style)
        handles.append(line)
        limit = ax.axhline(k, label=r"Limit $k$", **plotting.THEORY_STYLE)
        _observations(ax, group[group["measure"] == "price"], rs, "r", "exo", "Exact price", points=True,
                      color=color, marker=exact_marker, size=8, hollow=True)
        _observations(ax, group[group["measure"] == "rule_ratio"], rs, "r", "exo_greedy", "Rule ratio",
                      points=True, color=color, size=3.3)
    for marker, size, hollow, label in (
        (exact_marker, 8, True, f"Exact {plotting.display_name('exo')} price"),
        (plotting.marker_for("exo_greedy"), 3.3, False, f"{plotting.display_name('exo_greedy')} + AV"),
    ):
        neutral = plotting.THEORY_STYLE["color"]
        handles.append(Line2D([], [], marker=marker, markersize=size, color=neutral, linestyle="none",
                              markerfacecolor="none" if hollow else neutral, label=label))
    ax.legend(handles=[*handles, limit], loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(rs)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_xlabel(r"Group size $r$ (voters)")
    ax.set_ylabel(f"{plotting.display_name('sw').capitalize()} ratio (optimum / attained)")
    paths = plotting.save_figure(fig, destination / f"{EXPERIMENT}_sw_exo")
    plt.close(fig)
    return paths


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Render the three comparisons using only the saved summary CSV."""
    out = Path(out_dir)
    destination = out / "figures" if fig_dir is None else Path(fig_dir)
    frame = read_table(out / "summary.csv")
    plotting.apply_style()
    return [*_endogenous_figure(frame, "A", destination), *_endogenous_figure(frame, "B", destination),
            *_exo_figure(frame, destination)]


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
