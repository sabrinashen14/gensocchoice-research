"""How large can the welfare and coverage prices be, and which requirements conflict?

For k=2,3,4 we maximize both prices for every JR-family axiom, coverage
price for single-attribute EXO, and welfare price for EXO together with JR
(paper sections 4.1.1 and 4.3.1--4.3.4). Each seeded restart has at most
eight voters and seven candidates. Starts include independent random ballots
and every fitting Lackner-Skowron, Elkind and single-attribute EXO example
in the brief. Other starts use a two-voter bloc and private alternatives, or
one approving voter per satellite group. The last restart varies the common
bloc size to maximize coverage loss within this single-group construction.
Profiles without a voter attribute get one group for EXO.
Hill climbing accepts nondecreasing finite prices, including ties. Moves flip
an approval, add or remove one voter, or change one group label. The fixed
budget per target is restarts times evaluations per restart (see PRESETS).
Seeds are 11000000 + 100000 * target index + restart index.

Price is the unconstrained optimum divided by the constrained optimum over
size-k committees. Two zero optima give one. Infinite values are counted and
excluded from the maximization. trials.csv records the best fraction, sizes
and evaluation counts of each restart. summary.csv gives the maximum, mean,
sample SD, range and Student t 95% interval of the restart maxima, and exact
comparisons with the applicable upper bound. The interval describes restart
variation under this mixture of starts. It does not bound the global maximum.
witnesses.json records the winning profile, both lexicographically first
optimal committees, their values and the exact fraction for every price.

Four compatibility targets minimize (n,m), then k, among profiles admitting
each requirement separately and no joint committee. The base box is n,m<=4,
k<=2. We extend to n,m<=5, k<=3 and retain the base result separately. Search
enumerates ballot multisets, all attribute partitions including missing values,
and all feasible integer quota intervals up to equivalence on size-k committees.
It stops a target in each box at its first conflicting size. The JSON includes
the individual feasible committees, quotas and searched bounds.

In e11_max_price_found each filled marker is the best finite price and each
hollow marker and whisker shows the restart mean and its 95% interval. Markers
are offset horizontally to distinguish equal values at the same integer k.
The dashed welfare curve bounds EJR+ and its implications. The coverage lines
show the even-k construction (interpolated between even k) and the 4/3
JR-family upper bound. Neither line bounds EXO. The manifest records seeds,
parameters, source hashes and processing time.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, islice, product
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from method.axioms.endogenous import ALL_AXIOMS
from method.core import (InfeasibleError, Instance, TooLargeError, UndecidedError,
                         constraint, min_group_size, proportional_seats)
from method.optimize.brute import best_committee
from method.optimize.price import price_exact
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.generators.worst_case import elkind_coverage, exo_single_attribute, lackner_skowron

EXPERIMENT = "e11"
PRESETS = {
    "quick": {"restarts": 10, "steps": 10},
    "paper": {"restarts": 720, "steps": 400},
}
PRICE_BOX = (8, 7)
BASE_BOX = (4, 4, 2)
EXTENDED_BOX = (5, 5, 3)
PAIRS = (("jr", "div"), ("exo", "div"), ("exo", "jr"), ("exo", "ejr+"))
SOURCES = (__file__, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
           "synthetic_exp/plotting.py")


def _constraints(name):
    if name == "exo+jr":
        return (*_constraints("exo"), constraint("jr"))
    if name == "exo":
        return (constraint("exo", attributes=("group",)),)
    return (constraint(name),)


@lru_cache(maxsize=None)
def _family_starts(k, max_n, max_m):
    starts = {}
    if k == 4:
        starts["lackner_skowron(2)"] = lackner_skowron(2)
    if k % 2 == 0:
        starts[f"elkind_coverage({k})"] = elkind_coverage(k)
    else:
        # For k=3, four voters share two candidates and two have private ones.
        shared = (k + 1) // 2
        ballots = [range(shared)] * (k + 1) + [(c,) for c in range(shared, shared + k - 1)]
        starts["odd_coverage_bloc"] = Instance(ballots, shared + k - 1, k)
        starts["welfare_bloc"] = Instance([range(k)] * 2 + [(k,)], k + 1, k)
    for r in range(1, max_n // k + 1):
        instance = exo_single_attribute(k, r)
        if instance.m <= max_m:
            starts[f"exo_single_attribute({k},{r})"] = instance
    # In a single group EXO maximizes welfare. Each private candidate
    # contributes one approval, while every bloc candidate contributes two.
    private = [(c,) for c in range(k, 2 * k - 1)]
    starts["single_group_coverage"] = Instance([range(k)] * 2 + private, 2 * k - 1, k)
    r = max_n // k
    ballots = [range(k)] * r
    for ballot in private:
        ballots.extend([ballot] + [()] * (r - 1))
    labels = [group for group in range(k) for _ in range(r)]
    starts["sparse_exo_groups"] = Instance(ballots, 2 * k - 1, k, voter_attributes={"group": labels})
    return {name: i for name, i in starts.items() if i.n <= max_n and i.m <= max_m}


def _random_ballot(rng, m, p):
    return frozenset(c for c in range(m) if rng.random() < p)


def _coverage_bloc(k, max_n):
    # All k bloc candidates receive b approvals. Each private alternative can
    # have up to b-1 supporters and still lose strictly in welfare.
    choices = [(min(max_n, b + (k - 1) * (b - 1)), b) for b in range(2, max_n + 1)]
    return max(choices, key=lambda pair: Fraction(*pair))


def _start(task, rng):
    k, max_n, max_m = task["k"], task["max_n"], task["max_m"]
    exo = task["axiom"] in ("exo", "exo+jr")
    if task["start"] != "random":
        if task["start"] == "coverage_blocks":
            n, b = _coverage_bloc(k, max_n)
            private = [(k + i // (b - 1),) for i in range(n - b)]
            instance = Instance([range(k)] * b + private, 2 * k - 1, k)
        else:
            instance = _family_starts(k, max_n, max_m)[task["start"]]
        if exo and "group" not in instance.voter_attributes:
            return instance.with_attributes(voter={"group": [0] * instance.n})
        return instance
    n, m = rng.randint(1, max_n), rng.randint(k + 1, max_m)
    p, groups = rng.uniform(0.1, 0.8), rng.randint(1, k)
    ballots = [_random_ballot(rng, m, p) for _ in range(n)]
    attrs = {"group": [rng.randrange(groups) for _ in range(n)]} if exo else {}
    return Instance(ballots, m, k, voter_attributes=attrs)


def _neighbor(instance, exo, max_n, rng):
    ballots = list(instance.approvals)
    groups = list(instance.voter_attributes["group"]) if exo else []
    moves = ["flip", "flip", "flip"]
    if instance.n < max_n:
        moves.append("add")
    if instance.n > 1:
        moves.append("remove")
    if exo:
        moves.append("group")
    move, i = rng.choice(moves), rng.randrange(instance.n)
    if move == "flip":
        ballots[i] = ballots[i] ^ {rng.randrange(instance.m)}
    elif move == "add":
        ballots.append(ballots[i] if rng.randrange(2) else _random_ballot(rng, instance.m, rng.random()))
        if exo:
            groups.append(groups[i])
    elif move == "remove":
        ballots.pop(i)
        if exo:
            groups.pop(i)
    else:
        labels = set(groups)
        fresh = next(v for v in range(max_n + 1) if v not in labels)
        groups[i] = rng.choice([*sorted(labels - {groups[i]}), fresh])
    return Instance(ballots, instance.m, instance.k, voter_attributes={"group": groups} if exo else {})


def _price_restart(task):
    rng = random.Random(task["seed"])
    current = _start(task, rng)
    specs = _constraints(task["axiom"])
    current_value = best_value = best = None
    statuses = Counter()
    start_price = None
    for step in range(task["steps"]):
        candidate = current if step == 0 else _neighbor(current, task["axiom"] in ("exo", "exo+jr"),
                                                        task["max_n"], rng)
        try:
            price = price_exact(candidate, task["objective"], specs)
            if price == math.inf:
                raise InfeasibleError("No finite price")
            value = Fraction(price)
        except (TooLargeError, UndecidedError, InfeasibleError) as error:
            status = {TooLargeError: "too_large", UndecidedError: "undecided",
                      InfeasibleError: "infeasible"}[type(error)]
            statuses[status] += 1
            if current_value is None:
                current = candidate
            continue
        statuses["ok"] += 1
        if step == 0:
            start_price = value
        if current_value is None or value >= current_value:
            current_value, current = value, candidate
        if best_value is None or value > best_value or (value == best_value and candidate.n < best.n):
            best_value, best = value, candidate
    return dict(task, status="ok" if best else statuses.most_common(1)[0][0],
                n=best.n if best else None, m=best.m if best else None,
                evaluations=sum(statuses.values()), start_price=str(start_price) if start_price is not None else None,
                best_price=float(best_value) if best else None, price_numerator=best_value.numerator if best else None,
                price_denominator=best_value.denominator if best else None,
                **{f"{s}_evaluations": statuses[s] for s in ("ok", "too_large", "undecided", "infeasible")},
                _instance=best.to_dict() if best else None)


def _assignments(size):
    """Restricted-growth strings enumerate partitions up to value renaming."""
    def extend(labels, used):
        if len(labels) == size:
            yield labels
            return
        for value in range(used + 1):
            yield from extend((*labels, str(value)), max(used, value + 1))
        yield from extend((*labels, None), used)
    yield from extend((), 0)


def _groups(labels):
    return {v: tuple(i for i, label in enumerate(labels) if label == v)
            for v in dict.fromkeys(labels) if v is not None}


@lru_cache(maxsize=None)
def _voter_partitions(n, k):
    # Zero-seat groups impose no constraint, whatever their ballots.
    partitions = {}
    for labels in _assignments(n):
        positive = tuple(g for g in _groups(labels).values() if proportional_seats(len(g), n, k))
        partitions.setdefault(positive, labels)
    return partitions


def _div_masks(members, weights, k):
    """Retain one assignment and quota specification per feasible committee family."""
    states = {}
    for labels in _assignments(members.shape[1]):
        groups = _groups(labels)
        options = []
        for group in groups.values():
            sizes = members[:, group].sum(axis=1)
            cap = min(len(group), k)
            options.append([(lo, hi, (sizes >= lo) & (sizes <= hi))
                            for hi in range(cap + 1) for lo in range(hi + 1)])
        for bounds in product(*options):
            feasible = np.ones(len(weights), dtype=bool)
            for _, _, allowed in bounds:
                feasible &= allowed
            mask = int(feasible @ weights)
            if mask and mask not in states:
                quotas = {v: (lo, hi) for v, (lo, hi, _) in zip(groups, bounds)}
                states[mask] = (labels, {"class": quotas})
    return states


def _states(name, ballots, members, weights, k):
    """Pack each profile's feasible committees into one integer for intersection."""
    size, n, _ = ballots.shape
    full = int(weights.sum())
    if name == "div":
        for mask, (labels, quotas) in _div_masks(members, weights, k).items():
            yield mask, labels, quotas
    elif name == "exo":
        group_masks = {}
        for positive, labels in _voter_partitions(n, k).items():
            allowed = np.full(size, full)
            for group in positive:
                if group not in group_masks:
                    scores = ballots[:, group, :].sum(axis=1)
                    q = proportional_seats(len(group), n, k)
                    tau = np.sort(scores, axis=1)[:, -q:].sum(axis=1)
                    group_masks[group] = ((scores @ members.T) >= tau[:, None]) @ weights
                allowed &= group_masks[group]
            yield allowed, labels, None
    else:
        utility = ballots @ members.T
        allowed = np.ones((size, len(weights)), dtype=bool)
        levels = range(1, k + 1) if name == "ejr+" else (1,)
        for ell in levels:
            deficient = (utility < ell).transpose(0, 2, 1)
            counts = deficient @ ballots
            allowed &= ((counts < min_group_size(ell, n, k)) | members).all(axis=2)
        yield allowed @ weights, None, None


def _search_cell(pair, n, m, k):
    committees = list(combinations(range(m), k))
    members = np.array([[c in w for c in range(m)] for w in committees], dtype=np.int16)
    weights = 1 << np.arange(len(committees), dtype=np.int64)
    types = np.array([[(mask >> c) & 1 for c in range(m)] for mask in range(1 << m)], dtype=np.int16)
    # Sorting voters loses no profiles because all attribute assignments follow.
    profiles = combinations_with_replacement(range(1 << m), n)
    evaluated = 0
    while batch := list(islice(profiles, 512)):
        ballots = types[np.asarray(batch)]
        right = list(_states(pair[1], ballots, members, weights, k))
        for left_state in _states(pair[0], ballots, members, weights, k):
            left = left_state[0]
            for other, labels, quotas in right:
                failures = np.flatnonzero((left != 0) & (other != 0) & ((left & other) == 0))
                evaluated += len(batch)
                if len(failures):
                    i = int(failures[0])
                    approvals = [np.flatnonzero(ballot).tolist() for ballot in ballots[i]]
                    voter = {"group": left_state[1]} if pair[0] == "exo" else {}
                    candidate = {"class": labels} if pair[1] == "div" else {}
                    instance = Instance(approvals, m, k, voter_attributes=voter, candidate_attributes=candidate)
                    specs = [_constraints(pair[0])[0],
                             constraint("div", quotas=quotas) if quotas else _constraints(pair[1])[0]]
                    individual = [[w for w in committees if spec.holds(instance, w)] for spec in specs]
                    if not all(individual) or set(individual[0]).intersection(individual[1]):
                        raise ArithmeticError(f"Library verification disagrees for {pair}: {instance.to_dict()}")
                    return dict(instance=instance.to_dict(), quotas=quotas,
                                individual_committees={a: ws[0] for a, ws in zip(pair, individual)},
                                joint_committee=None, n=n, m=m, k=k), evaluated
    return None, evaluated


def _compatibility(task):
    pair = (task["left"], task["right"])
    base = expanded = None
    evaluated = 0
    bn, bm, bk = task["base_box"]
    en, em, ek = task["extended_box"]
    for n in range(1, en + 1):
        for m in range(1, em + 1):
            for k in range(1, min(ek, m) + 1):
                in_base = n <= bn and m <= bm and k <= bk
                if expanded is not None and (not in_base or base is not None):
                    continue
                found, count = _search_cell(pair, n, m, k)
                evaluated += count
                if found is not None:
                    if expanded is None:
                        expanded = found
                    if in_base:
                        base = found
    none = "none up to the bounds searched"
    outcome = "incompatible" if expanded else none
    base_outcome = "incompatible" if base else none
    return dict(task, status="ok", outcome=outcome, base_outcome=base_outcome, evaluations=evaluated,
                **{key: expanded[key] if expanded else None for key in ("n", "m", "k")},
                _witness=dict(kind="compatibility", status="ok", pair=pair, base_box=task["base_box"],
                              base_outcome=base_outcome, base_witness=base, extended_box=task["extended_box"],
                              outcome=outcome, witness=expanded))


def trial(task):
    """Run one independent hill climb or one exhaustive compatibility target."""
    return [_price_restart(task) if task["kind"] == "price" else _compatibility(task)]


def _tasks(params):
    tasks = []
    targets = [(obj, axiom, k) for k in (2, 3, 4) for obj in ("sw", "cov")
               for axiom in (*ALL_AXIOMS, "exo+jr" if obj == "sw" else "exo")]
    for index, (obj, axiom, k) in enumerate(targets):
        starts = list(_family_starts(k, *PRICE_BOX))
        for restart in range(params["restarts"]):
            start = starts[restart] if restart < len(starts) else "random"
            if restart == params["restarts"] - 1:
                start = "coverage_blocks"
            tasks.append(dict(kind="price", target=f"{obj}/{axiom}/k{k}", objective=obj, axiom=axiom,
                              k=k, max_n=PRICE_BOX[0], max_m=PRICE_BOX[1], steps=params["steps"],
                              restart=restart, seed=11000000 + 100000 * index + restart,
                              start=start))
    for i, (left, right) in enumerate(PAIRS):
        tasks.append(dict(kind="compatibility", target=f"compatibility/{left}/{right}", left=left, right=right,
                          restart=0, seed=11000000 + 100000 * (len(targets) + i), start="exhaustive",
                          base_box=BASE_BOX, extended_box=EXTENDED_BOX))
    return tasks


def _comparison(difference):
    return "exceeded" if difference > 0 else "attained" if difference == 0 else "below"


def _bound_columns(obj, axiom, k, price):
    cols = {}
    bound = exact = None
    family = None
    if axiom == "exo":
        family = Fraction(*_coverage_bloc(k, PRICE_BOX[0]))
    elif axiom == "exo+jr":
        r = PRICE_BOX[0] // k
        family = Fraction(k * r, r + k - 1)
    elif obj == "sw" and k == 4:
        family = Fraction(4, 3)
    elif obj == "cov" and axiom != "jr":
        family = Fraction(4 * k - 2, 3 * k) if k % 2 == 0 else Fraction(4 * k, 3 * k + 1)
    if family is not None:
        cols.update(family_price=float(family), family_numerator=family.numerator,
                    family_denominator=family.denominator, family_comparison=_comparison(price - family))
    if axiom not in ALL_AXIOMS:
        return dict(cols, known_bound_formula=None)
    if obj == "cov":
        exact = Fraction(1) if axiom == "jr" else Fraction(4, 3)
        bound = float(exact)
        comparison = _comparison(price - exact)
        formula = str(exact)
    else:
        # For p=a/b, 2*a*sqrt(k) and k*b+a are both positive, so square them.
        a, b = price.as_integer_ratio()
        comparison = _comparison(4 * k * a**2 - (k * b + a)**2)
        ref = k / (2 * math.sqrt(k) - 1)
        cols.update(welfare_reference=ref, welfare_reference_comparison=comparison)
        if axiom in ("fpjr", "fjr"):
            return dict(cols, known_bound_formula=None)
        bound, formula = ref, "k/(2*sqrt(k)-1)"
        if math.isqrt(k)**2 == k:
            exact = Fraction(k, 2 * math.isqrt(k) - 1)
    cols.update(known_bound=bound, known_bound_formula=formula, bound_comparison=comparison,
                bound_attained=comparison == "attained", bound_exceeded=comparison == "exceeded",
                ratio_to_bound=float(price) / bound)
    if exact is not None:
        ratio = price / exact
        cols.update(bound_numerator=exact.numerator, bound_denominator=exact.denominator,
                    ratio_to_bound_numerator=ratio.numerator, ratio_to_bound_denominator=ratio.denominator)
    return cols


def _price_summary(group):
    from scipy.stats import t

    row = group[0]
    summary = {key: row[key] for key in ("kind", "target", "objective", "axiom", "k")}
    ok = [r for r in group if r["status"] == "ok"]
    summary.update(count=len(ok), restarts=len(group), evaluations=sum(r["evaluations"] for r in group))
    if not ok:
        summary["status"] = Counter(r["status"] for r in group).most_common(1)[0][0]
        return summary, dict(summary, instance=None)
    def exact(r):
        return Fraction(r["price_numerator"], r["price_denominator"])
    best = max(ok, key=lambda r: (exact(r), -r["n"], -r["m"]))
    price = exact(best)
    values = [r["best_price"] for r in ok]
    avg, sd = mean(values), stdev(values) if len(ok) > 1 else None
    margin = t.ppf(0.975, len(ok) - 1) * sd / math.sqrt(len(ok)) if sd is not None else None
    summary.update(status="ok", mean=avg, std=sd, min=min(values), max=max(values),
                   ci_low=avg - margin if margin is not None else None,
                   ci_high=avg + margin if margin is not None else None,
                   **{key: best[key] for key in ("best_price", "price_numerator", "price_denominator",
                                                "n", "m", "seed", "restart", "start")})
    summary.update(_bound_columns(row["objective"], row["axiom"], row["k"], price))
    instance = Instance.from_dict(best["_instance"])
    free = best_committee(instance, row["objective"], lexicographic=True)
    fair = best_committee(instance, row["objective"], _constraints(row["axiom"]), lexicographic=True)
    if not fair.feasible or free.value != price * fair.value or (fair.value == 0 and price != 1):
        raise ArithmeticError(f"Optima disagree with restart price for {row['target']}")
    return summary, dict(kind="price", status="ok", objective=row["objective"], axiom=row["axiom"],
                         instance=instance.to_dict(), seed=best["seed"], restart=best["restart"],
                         unconstrained_committee=free.committee, constrained_committee=fair.committee,
                         unconstrained_value=free.value, constrained_value=fair.value,
                         price_numerator=price.numerator, price_denominator=price.denominator, exact_price=str(price))


def _cpu_seconds():
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


def _write_results(out, groups):
    summaries, witnesses = [], {}
    for target, group in groups.items():
        if group[0]["kind"] == "compatibility":
            row = group[0]
            summary = {key: value for key, value in row.items() if not key.startswith("_")}
            summary.update(count=1, restarts=1)
            witness = row.pop("_witness")
        else:
            summary, witness = _price_summary(group)
            for row in group:
                row.pop("_instance")
        summaries.append(summary)
        witnesses[target] = witness
    write_table(out / "trials.csv", [r for group in groups.values() for r in group])
    write_table(out / "summary.csv", summaries)
    (out / "witnesses.json").write_text(json.dumps(witnesses, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started, cpu = time.time(), _cpu_seconds()
    params = PRESETS[preset]
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset), force=force)
    tasks = _tasks(params)
    groups = defaultdict(list)
    for batch in run_trials(trial, tasks, workers=workers, chunksize=8):
        for row in batch:
            groups[row["target"]].append(row)
    _write_results(out, groups)
    write_manifest(out, experiment=EXPERIMENT, preset=preset,
                   params=dict(params, k=[2, 3, 4], price_box=PRICE_BOX, axioms=ALL_AXIOMS,
                               compatibility_pairs=PAIRS, base_box=BASE_BOX, extended_box=EXTENDED_BOX),
                   seeds=[task["seed"] for task in tasks], sources=SOURCES, started=started,
                   extra=dict(workers_requested=workers, cpu_seconds=_cpu_seconds() - cpu))
    return out


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    data = data[(data.kind == "price") & (data.status == "ok")]
    plotting.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.15))
    handles = {}
    for ax, obj in zip(axes, ("sw", "cov")):
        names = (*ALL_AXIOMS, "exo+jr" if obj == "sw" else "exo")
        for name, offset in zip(names, np.linspace(-0.21, 0.21, len(names))):
            points = data[(data.objective == obj) & (data.axiom == name)].sort_values("k")
            x = points.k + offset
            color = plotting.NEUTRAL_DARK if name == "exo+jr" else plotting.color_for(name)
            label = " + ".join(map(plotting.display_name, ("exo", "jr"))) if name == "exo+jr" else plotting.display_name(name)
            marker = plotting.marker_for(name)
            handle, = ax.plot(x, points.best_price, linestyle="none", marker=marker, color=color,
                              markersize=5, label=label, zorder=4)
            handles[label] = handle
            ax.errorbar(x, points["mean"], yerr=[(points["mean"] - points.ci_low).clip(lower=0),
                                                (points.ci_high - points["mean"]).clip(lower=0)],
                        color=color, fmt=marker, markersize=3.2, markerfacecolor="none",
                        elinewidth=0.85, capsize=2, alpha=0.85, zorder=3)
        ks = np.linspace(2, 4, 81)
        if obj == "sw":
            theory = ax.plot(ks, ks / (2 * np.sqrt(ks) - 1), label=r"EJR+ bound $k/(2\sqrt{k}-1)$",
                             **plotting.THEORY_STYLE)
        else:
            theory = ax.plot(ks, (4 * ks - 2) / (3 * ks), label=r"Even-$k$ family $(4k-2)/(3k)$",
                             **plotting.THEORY_STYLE)
            theory.append(ax.axhline(4 / 3, label=r"JR-family bound $4/3$", **plotting.THEORY_STYLE))
        ax.legend(handles=theory, loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0,
                  fontsize=7.5)
        ax.set_xticks([2, 3, 4])
        ax.set_xlim(1.63, 4.37)
        ax.set_xlabel("Committee size ($k$)")
        ax.set_ylabel(f"{plotting.display_name(obj).capitalize()} price (ratio)")
    neutral = plotting.THEORY_STYLE["color"]
    handles["Restart mean (95% CI)"] = Line2D([], [], marker=plotting.marker_for("jr"),
                                              color=neutral, markerfacecolor="none", linestyle="none",
                                              markersize=3.2, label="Restart mean (95% CI)")
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=5, fontsize=8)
    paths = plotting.save_figure(fig, dest / "e11_max_price_found")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
