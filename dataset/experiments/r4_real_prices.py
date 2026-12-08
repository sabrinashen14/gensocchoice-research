"""When does the welfare-maximizing AV committee already provide proportional representation?

Projects have unit cost. The paper grid uses k=2,...,m-2 for m<=17. Larger
elections use six sizes from 2 to m-2 with floor(m/2) included. Quick uses
Wola and Obszar 3 at 2, half, and m-2.
Each deterministic (election, k) task has a fixed seed identifier.
We maximize total approvals (sw) and represented voters (cov), before and
after imposing JR, PJR, EJR, or EJR+. The 33-, 48- and 90-project elections
use JR and EJR+. Automatic optimization uses enumeration or the MILP. A
feasible unrestricted optimizer certifies both optima. Exact optimization
calls have a 40-second wall limit. A timeout has status too_large.

trials.csv records both integer optima, their exact ratio, and loss as
100*(optimum-constrained optimum)/optimum (zero when both vanish).
diagnostics.csv has one row per election and k. The AV degrees maximize
u*k/(ell*n), where u counts supporters of an omitted project with fewer than
ell approved winners. JR uses ell=1 and EJR+ uses ell=1,...,k. A degree of
at least one is a violation. seats_changed counts replacements from AV to
the exact EJR+ welfare optimum returned by explain_loss, or zero if AV passes.
The GJCR first-stage share is its number of selected projects divided by k.
summary.csv gives per-configuration statistics. These fixed elections each
supply one observation and a point interval. At half size, explanations.csv pairs
departing and arriving project IDs in candidate order, gives approval counts
and absolute welfare loss, and lists projects in every or no feasible committee.
A no_swap record preserves membership information even when the loss is zero.
table_half.csv records the four exact half-size prices, AV's EJR+ degree and
seats changed. av_degree_vs_k shows both AV degrees against the violation
threshold. Rings identify a certified EJR+ welfare price above one.
price_at_half compares half-size percentage losses in welfare and coverage.
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from fractions import Fraction
from itertools import combinations, product
from math import comb, inf, prod, sqrt, ulp
from pathlib import Path
from statistics import fmean, stdev
from time import time

from dataset.selection import SELECTED, load_selected, selected_path
from method.axioms.endogenous import check_all
from method.core import InfeasibleError, TooLargeError, UndecidedError, constraint
from method.objectives.basic import cov
from method.optimize.brute import best_committee, committee_count
from method.optimize.explain import explain_loss
from method.rules.av import av
from method.rules.gjcr import gjcr
from synthetic_exp import plotting
from synthetic_exp.common import (REPO_ROOT, experiment_cli, fresh_output_dir, read_table,
                                  results_dir, run_trials, write_manifest, write_table)

EXPERIMENT = "r4"
AXIOMS = ("jr", "pjr", "ejr", "ejr+")
OBJECTIVES = ("sw", "cov")
LIMIT = 3_000_000
TIME_LIMIT = 40
AV_AXIOMS = ("jr", "ejr+")
ERRORS = (TooLargeError, UndecidedError, InfeasibleError)
PRESETS = {
    "quick": {"instances": ("wola_2018", "obszar_3_2019"), "grid": "three"},
    "paper": {"instances": tuple(SELECTED), "grid": "paper"},
}
LABELS = {
    "wysokie_okecie_2017": "Wysokie Okęcie 2017", "ursynow_wp_2018": "Ursynów WP 2018",
    "praga_polnoc_2017": "Praga-Północ 2017", "praga_polnoc_2022": "Praga-Północ 2022",
    "obszar_3_2019": "Obszar 3 2019", "wola_2018": "Wola 2018",
    "srodmiescie_2019": "Śródmieście 2019", "wilanow_2018": "Wilanów 2018",
    "bemowo_2019": "Bemowo 2019", "ochota_2019": "Ochota 2019",
}
PRICE_COLUMNS = ("optimum", "constrained_optimum", "feasible", "price", "price_numerator",
                 "price_denominator", "loss_percent", "status")
KEYS = ("instance", "m", "n", "k", "k_over_m", "enumerable", "axiom", "objective")
EXPLANATION_COLUMNS = ("instance", "m", "n", "k", "seed", "record_type", "removed_project",
                       "removed_score", "added_project", "added_score", "seats_changed", "loss",
                       "optimum", "constrained_optimum", "forced_projects", "excluded_projects", "status")


def _sources(module, names):
    # Hash the loader and the actual selected inputs without traversing the raw archive.
    return [module, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
            "synthetic_exp/plotting.py", "dataset/selection.py",
            *sorted((REPO_ROOT / "dataset/pabulib").glob("*.py")),
            *(selected_path(name) for name in names)]


def _grid(m, grid):
    half = m // 2
    if grid == "three":
        return [2, half, m - 2]
    if m <= 17:
        return list(range(2, m - 1))
    span = m - 2 - half
    return [2, round(Fraction(2 + half, 2)), half, half + round(Fraction(span, 3)),
            half + round(Fraction(2 * span, 3)), m - 2]


def _stats(values):
    if not values:
        return dict(count=0, mean=None, std=None, min=None, max=None, ci_low=None, ci_high=None)
    mean = fmean(values)
    sd = margin = 0.0
    if len(values) > 1:
        from scipy.stats import t
        sd = stdev(values)
        margin = t.ppf(0.975, len(values) - 1) * sd / sqrt(len(values))
    return dict(count=len(values), mean=mean, std=sd, min=float(min(values)), max=float(max(values)),
                ci_low=mean - margin, ci_high=mean + margin)


def _status(error):
    if isinstance(error, TooLargeError):
        return "too_large"
    return "undecided" if isinstance(error, UndecidedError) else "infeasible"


def _price_fields(optimum, attained):
    if attained is None:
        return dict(optimum=optimum, constrained_optimum=None, feasible=False, price=inf,
                    price_numerator=None, price_denominator=None, loss_percent=None, status="infeasible")
    ratio = Fraction(optimum, attained) if attained else (inf if optimum else Fraction(1))
    loss = Fraction(100 * (optimum - attained), optimum) if optimum else Fraction(0)
    return dict(optimum=optimum, constrained_optimum=attained, feasible=True, price=float(ratio),
                price_numerator=ratio.numerator if ratio != inf else None,
                price_denominator=ratio.denominator if ratio != inf else None,
                loss_percent=float(loss), status="ok")


def _solver_worker():
    """Run a public solver in a fresh interpreter using the parent's private pipe."""
    fn, args, options = pickle.load(sys.stdin.buffer)
    try:
        result = fn(*args, **options)
    except ERRORS as error:
        result = error
    pickle.dump(result, sys.stdout.buffer, protocol=pickle.HIGHEST_PROTOCOL)


def _solve(fn, *args, time_limit=None, **options):
    if time_limit is None:
        return fn(*args, **options)
    # auto and explain_loss have no deadline argument. A separate interpreter also
    # bounds native HiGHS calls and lets the same trial finish its other measurements.
    command = [sys.executable, "-c", "from dataset.experiments.r4_real_prices import _solver_worker\n_solver_worker()"]
    request = pickle.dumps((fn, args, options), protocol=pickle.HIGHEST_PROTOCOL)
    try:
        process = subprocess.run(command, input=request, stdout=subprocess.PIPE, timeout=time_limit, check=True)
    except subprocess.TimeoutExpired as error:
        raise TooLargeError(f"{fn.__name__} exceeded {time_limit} seconds") from error
    result = pickle.loads(process.stdout)
    if isinstance(result, ERRORS):
        raise result
    return result


def _full_coverage(instance, spec, target):
    """Decide feasibility at full coverage if disjoint ballots give a short enumeration."""
    used, disjoint = set(), []
    for ballot, _ in sorted(instance.ballot_types, key=lambda pair: (len(pair[0]), tuple(sorted(pair[0])))):
        if ballot and used.isdisjoint(ballot):
            disjoint.append(tuple(sorted(ballot)))
            used.update(ballot)
    free = instance.k - len(disjoint)
    if free < 0:
        return False
    visits = prod(map(len, disjoint)) * comb(instance.m - len(disjoint), free)
    if visits > 20_000:
        return None
    pool, seen = set(range(instance.m)), set()
    # Every full cover contains a representative of each disjoint ballot.
    for representatives in product(*disjoint):
        for rest in combinations(sorted(pool.difference(representatives)), free):
            committee = tuple(sorted(representatives + rest))
            if committee not in seen:
                seen.add(committee)
                if cov(instance, committee) == target and spec.holds(instance, committee):
                    return True
    return False


def _large_coverage(instance, spec, baseline, time_limit=None):
    """Certify a close integer optimum before invoking the unrestricted-size EJR+ MILP."""
    pool = range(instance.m)
    options = dict(method="auto", lexicographic=False, time_limit=time_limit)
    upper = baseline.value
    if upper == sum(weight for ballot, weight in instance.ballot_types if ballot):
        possible = _full_coverage(instance, spec, upper)
        if possible:
            return upper
        if possible is False:
            upper -= 1
    else:
        # Exclude each verified violation. An optimum of the remaining committees
        # still bounds all feasible committees, including other ties at the same score.
        marks, quotas, proposal = {}, {}, baseline
        for i in range(8):
            name = f"excluded_committee_{i}"
            marks[name] = tuple(c in proposal.committee for c in pool)
            quotas[name] = {True: (0, instance.k - 1)}
            marked = instance.with_attributes(candidate=marks)
            exclude = constraint("div", quotas=quotas)
            proposal = _solve(best_committee, marked, "cov", (exclude,), **options)
            if not proposal.feasible or spec.holds(instance, proposal.committee):
                return proposal.value
            upper = proposal.value

    # Pin omitted witness candidates to seek a feasible committee attaining the upper bound.
    marked = instance.with_attributes(candidate={"project_index": tuple(pool)})
    required, proposal = {}, baseline
    while len(required) < instance.k:
        verdict = spec.check(instance, proposal.committee)
        if verdict.satisfied is not False:
            if verdict.satisfied and proposal.value == upper:
                return upper
            break
        c = verdict.witness["candidates"][0]
        required[c] = (1, 1)
        pin = constraint("div", quotas={"project_index": required})
        proposal = _solve(best_committee, marked, "cov", (pin,), **options)
        if proposal.value < upper:
            break
    return _solve(best_committee, instance, "cov", (spec,), **options).value


def _constrained_price(instance, objective, spec, baseline, time_limit=None):
    try:
        verdict = spec.check(instance, baseline.committee).satisfied
        if verdict is True:
            value = baseline.value
        elif (verdict is False and objective == "cov" and spec.name in ("jr", "ejr+")
              and committee_count(instance.m, instance.k) > LIMIT):
            value = _large_coverage(instance, spec, baseline, time_limit)
        else:
            value = _solve(best_committee, instance, objective, (spec,), method="auto",
                           lexicographic=False, time_limit=time_limit).value
        return _price_fields(baseline.value, value)
    except (TooLargeError, UndecidedError, InfeasibleError) as error:
        if isinstance(error, InfeasibleError):
            return _price_fields(baseline.value, None)
        return {"optimum": baseline.value, "status": _status(error)}


def _membership(instance, spec, winner, time_limit):
    """Certify possible presences and absences across all feasible committees."""
    members = set(winner)
    unseen_in = set(range(instance.m)) - members
    unseen_out = members.copy()
    for c in sorted(unseen_in):
        for d in winner:
            if (c in unseen_in or d in unseen_out) and spec.holds(instance, members - {d} | {c}):
                unseen_in.discard(c)
                unseen_out.discard(d)
    if unseen_in or unseen_out:
        indexed = instance.with_attributes(candidate={"project_index": tuple(range(instance.m))})
        for unseen, bound in ((unseen_in, (1, 1)), (unseen_out, (0, 0))):
            for c in sorted(unseen):
                pin = constraint("div", quotas={"project_index": {c: bound}})
                if _solve(best_committee, indexed, "sw", (spec, pin), method="ilp",
                          lexicographic=False, time_limit=time_limit).feasible:
                    unseen.remove(c)
    return sorted(unseen_out), sorted(unseen_in)


def _explanations(instance, base, *, membership=True, time_limit=None):
    spec = constraint("ejr+")
    count = committee_count(instance.m, instance.k)
    # Use the MILP and individual membership certificates to avoid scanning the whole space.
    method = "ilp" if 30_000 < count <= LIMIT else "auto"
    try:
        result = _solve(explain_loss, instance, "sw", (spec,), method=method, time_limit=time_limit)
        if not result["feasible"]:
            return [{**base, "record_type": "unavailable", "status": "infeasible"}]
        forced, excluded = result["forced"], result["excluded"]
        status = "ok"
        if membership and forced is None:
            try:
                forced, excluded = _membership(instance, spec, result["constrained"]["committee"], time_limit)
            except ERRORS as error:
                status = _status(error)
        names = instance.candidate_names
        info = dict(seats_changed=result["seats_changed"], loss=result["loss"],
                    optimum=result["unconstrained"]["value"], constrained_optimum=result["constrained"]["value"],
                    forced_projects=json.dumps([names[c] for c in forced], ensure_ascii=False) if forced is not None else None,
                    excluded_projects=json.dumps([names[c] for c in excluded], ensure_ascii=False) if excluded is not None else None,
                    status=status)
        rows = [{**base, **info, "record_type": "swap", "removed_project": names[old["candidate"]],
                 "removed_score": old["approval_score"], "added_project": names[new["candidate"]],
                 "added_score": new["approval_score"]}
                for old, new in zip(result["removed"], result["added"], strict=True)]
        return rows or [{**base, **info, "record_type": "no_swap"}]
    except (TooLargeError, UndecidedError, InfeasibleError) as error:
        return [{**base, "record_type": "unavailable", "status": _status(error)}]


def _av_diagnostics(instance):
    checks = check_all(instance, av(instance), axioms=AV_AXIOMS)
    size = len(gjcr(instance))
    share = Fraction(size, instance.k)
    row = dict(gjcr_size=size, gjcr_share=float(share), gjcr_share_numerator=share.numerator,
               gjcr_share_denominator=share.denominator)
    for axiom, result in checks.items():
        key = "av_" + axiom.replace("+", "_plus")
        row[key + "_satisfied"] = result.satisfied
        row[key + "_degree"] = result.degree
        if result.degree is None:
            continue
        # degree*n/k = supporter count / ell, with ell <= k. Distinct such
        # rationals differ by at least 1/k², so the rounded output identifies
        # its exact value whenever its uncertainty is smaller than half that gap.
        scale = Fraction(instance.n, instance.k)
        exact = (Fraction(result.degree) * scale).limit_denominator(instance.k) / scale
        if Fraction(ulp(result.degree)) * scale * 2 * instance.k**2 >= 1 or float(exact) != result.degree:
            raise ArithmeticError(f"Could not recover exact {axiom} degree {result.degree}")
        row[key + "_degree_numerator"] = exact.numerator
        row[key + "_degree_denominator"] = exact.denominator
    return row


def trial(task):
    return _measure(load_selected(task["instance"], k=task["k"]), task)


def _measure(instance, task):
    base = dict(instance=task["instance"], m=instance.m, n=instance.n, k=instance.k, seed=task["seed"])
    config = {**base, "k_over_m": instance.k / instance.m, "enumerable": task["enumerable"]}
    diagnostics = {**config, **_av_diagnostics(instance)}
    rows, deadline = [], task["time_limit"]
    for objective in task["objectives"]:
        try:
            baseline = _solve(best_committee, instance, objective, method="auto", lexicographic=False,
                              time_limit=deadline)
        except (TooLargeError, UndecidedError, InfeasibleError) as error:
            baseline, status = None, _status(error)
        for axiom in task["axioms"]:
            spec = constraint(axiom, budget=task["checker_budget"])
            result = _constrained_price(instance, objective, spec, baseline, deadline) if baseline else {"status": status}
            rows.append({**config, "axiom": axiom, "objective": objective, **result})
    welfare = next(r for r in rows if r["objective"] == "sw" and r["axiom"] == "ejr+")
    loss = None
    if welfare["status"] == "ok":
        loss = welfare["optimum"] > welfare["constrained_optimum"]
    elif welfare["status"] == "infeasible":
        loss = True
    diagnostics["ejr_plus_sw_price_above_one"] = loss
    av_passes = diagnostics["av_ejr_plus_satisfied"] is True
    half = instance.k == instance.m // 2
    changed, seat_status = (0, "ok") if av_passes else (None, welfare["status"])
    if half or (not av_passes and welfare["status"] == "ok"):
        explanations = _explanations(instance, base, membership=half, time_limit=deadline)
        if not av_passes:
            changed = explanations[0].get("seats_changed")
            seat_status = explanations[0]["status"] if changed is None else "ok"
        if half:
            rows.extend(explanations)
    diagnostics.update(seats_changed=changed, seats_changed_status=seat_status, status=seat_status)
    return [*rows, diagnostics]


def _summary(prices, diagnostics):
    for row in prices:
        yield {**{key: row[key] for key in KEYS}, "metric": "loss_percent", "status": row["status"],
               **_stats([row["loss_percent"]] if row["status"] == "ok" else [])}
    for row in diagnostics:
        config = {key: row[key] for key in KEYS if key not in ("axiom", "objective")}
        for axiom in AV_AXIOMS:
            key = "av_" + axiom.replace("+", "_plus")
            degree = row[key + "_degree"]
            yield {**config, "rule": "av", "axiom": axiom, "metric": "av_degree",
                   "satisfied": row[key + "_satisfied"], "status": "ok" if degree is not None else "undecided",
                   "ejr_plus_sw_price_above_one": row["ejr_plus_sw_price_above_one"],
                   **_stats([] if degree is None else [degree])}
        yield {**config, "rule": "gjcr", "metric": "gjcr_share", "status": "ok", **_stats([row["gjcr_share"]])}
        yield {**config, "axiom": "ejr+", "objective": "sw", "metric": "seats_changed",
               "status": row["seats_changed_status"],
               **_stats([] if row["seats_changed"] is None else [row["seats_changed"]])}


def _half_table(prices, diagnostics):
    at_half = {(r["instance"], r["objective"], r["axiom"]): r for r in prices if r["k"] == r["m"] // 2}
    for row in diagnostics:
        if row["k"] != row["m"] // 2:
            continue
        record = {key: row.get(key) for key in ("instance", "m", "n", "k", "av_ejr_plus_degree",
                                                "av_ejr_plus_degree_numerator", "av_ejr_plus_degree_denominator",
                                                "seats_changed", "seats_changed_status", "status")}
        for objective in OBJECTIVES:
            for axiom in AV_AXIOMS:
                price = at_half[row["instance"], objective, axiom]
                prefix = objective + "_" + axiom.replace("+", "_plus") + "_"
                for field in ("price", "price_numerator", "price_denominator", "status"):
                    record[prefix + field] = price.get(field)
                if price["status"] != "ok":
                    record["status"] = price["status"]
        yield record


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started = time()
    config = PRESETS[preset]
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset, root="dataset"), force=force)
    tasks = []
    for i, name in enumerate(config["instances"]):
        m = load_selected(name, k="half").m
        for k in _grid(m, config["grid"]):
            enumerable = committee_count(m, k) <= LIMIT
            tasks.append(dict(instance=name, k=k, seed=410000 + i * 100 + k, enumerable=enumerable,
                              axioms=AXIOMS if committee_count(m, m // 2) <= LIMIT else AV_AXIOMS,
                              objectives=OBJECTIVES, checker_budget=2_000_000, time_limit=TIME_LIMIT))
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    prices = [row for row in rows if "axiom" in row]
    diagnostics = [row for row in rows if "av_jr_satisfied" in row]
    write_table(out / "trials.csv", prices, columns=(*KEYS, "seed", *PRICE_COLUMNS))
    write_table(out / "diagnostics.csv", diagnostics)
    write_table(out / "table_half.csv", _half_table(prices, diagnostics))
    write_table(out / "explanations.csv", (row for row in rows if "record_type" in row), columns=EXPLANATION_COLUMNS)
    write_table(out / "summary.csv", _summary(prices, diagnostics))
    write_manifest(out, experiment=EXPERIMENT, preset=preset,
                   params={**config, "tasks": tasks, "workers": workers, "time_limit": TIME_LIMIT},
                   seeds=[task["seed"] for task in tasks], sources=_sources(__file__, config["instances"]),
                   started=started)
    return out


def _finish(fig, stem):
    import matplotlib.pyplot as plt
    paths = plotting.save_figure(fig, stem)
    plt.close(fig)
    return paths


def _loss_axis(ax, maximum):
    top = maximum * 1.12 if maximum > 0 else 1.0
    ax.set_ylim(-0.065 * top, top)


def _stacked_label(name):
    district, year = LABELS[name].rsplit(" ", 1)
    return f"{district}\n{year}"


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    plotting.apply_style()
    degrees = data[data.metric == "av_degree"]
    names = list(degrees.instance.unique())
    ncols = min(5, len(names))
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True,
                             figsize=(7.1 if ncols > 2 else 5.6, 1.55 * nrows + 0.75))
    styles = {a: dict(color=plotting.color_for(a), marker=plotting.marker_for(a),
                      linestyle=plotting.linestyle_for(a), label=plotting.display_name(a),
                      linewidth=2.25 if a == "jr" else 1, markersize=4.6 if a == "jr" else 2.4,
                      markerfacecolor="none" if a == "jr" else plotting.color_for(a)) for a in AV_AXIOMS}
    ring = dict(marker=plotting.marker_for("ejr+"), color=plotting.NEUTRAL_DARK, linestyle="none",
                markerfacecolor="none", markeredgewidth=1.1, markersize=8, label="EJR+ welfare price > 1")
    for ax, name in zip(axes.flat, names):
        panel = degrees[degrees.instance == name]
        ax.axhline(1, **plotting.THEORY_STYLE)
        for axiom in AV_AXIOMS:
            group = panel[panel.axiom == axiom].sort_values("k")
            ax.errorbar(group.k_over_m, group["mean"],
                        yerr=[group["mean"] - group.ci_low, group.ci_high - group["mean"]], **styles[axiom])
        costly = panel[(panel.axiom == "ejr+") & panel.ejr_plus_sw_price_above_one.eq(True)]
        ax.plot(costly.k_over_m, costly["mean"], **ring)
        ax.set_xlabel(_stacked_label(name), fontsize=8.4)
        ax.set_xticks((0, 0.5, 1), ("0", "0.5", "1"))
        ax.tick_params(labelbottom=True, labelsize=8)
    for ax in list(axes.flat)[len(names):]:
        ax.remove()
    axes.flat[0].set(xlim=(-0.055, 1.055), ylim=(-0.06, max(1, degrees["max"].max()) * 1.12))
    axes.flat[0].yaxis.set_major_locator(MultipleLocator(0.5))
    fig.supxlabel("Committee share of the project pool (k/m)", fontsize=9)
    fig.supylabel("AV degree (quota multiples)", fontsize=9)
    handles = [Line2D([], [], **styles[a]) for a in AV_AXIOMS]
    handles.extend([Line2D([], [], **plotting.THEORY_STYLE, label="Violation threshold"),
                    Line2D([], [], **ring)])
    fig.legend(handles=handles, loc="outside upper center", ncols=4, fontsize=8.3,
               handlelength=1.6, columnspacing=1.1)
    paths = _finish(fig, dest / "r4_av_degree_vs_k")

    half = data[(data.metric == "loss_percent") & (data.k == data.m // 2) & data.axiom.isin(AV_AXIOMS)]
    names = list(half.instance.unique())
    fig, axes = plt.subplots(2, sharex=True, figsize=(max(4.1, 0.99 * len(names)), 4.3))
    for ax, objective in zip(axes, OBJECTIVES):
        frame = half[half.objective == objective]
        for offset, axiom in ((-0.11, "jr"), (0.11, "ejr+")):
            group = frame[frame.axiom == axiom].set_index("instance").reindex(names)
            ax.errorbar([i + offset for i in range(len(names))], group["mean"],
                        yerr=[group["mean"] - group.ci_low, group.ci_high - group["mean"]],
                        color=plotting.color_for(axiom), marker=plotting.marker_for(axiom),
                        linestyle="none", label=plotting.display_name(axiom))
        ax.set_ylabel(f"{plotting.display_name(objective).capitalize()}\nloss (%)")
        _loss_axis(ax, frame["max"].max())
    axes[-1].set_xticks(range(len(names)), [_stacked_label(name) for name in names],
                        rotation=25 if len(names) > 5 else 0, ha="right" if len(names) > 5 else "center")
    axes[-1].set_xlim(-0.5, len(names) - 0.5)
    axes[-1].set_xlabel("Warsaw election")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    return paths + _finish(fig, dest / "r4_price_at_half")


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, root="dataset", description=__doc__))
