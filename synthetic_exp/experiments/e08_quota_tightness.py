"""How do the tightness and basis of candidate quotas affect voting outcomes?

Each impartial-culture profile has 100 voters, 15 candidates, six winners and independent
approval probability .2. Three candidate classes range from randomly assigned
(skew 0) to contiguous approval-score ranks (skew 1). Quick uses three profiles
at skew 1 and tightness 0, .5, 1. Paper uses 50 profiles at each skew 0, .5, 1
and tightness 0, .2, .4, .6, .8, 1. Profile seeds start at 800000 (quick) or
810000 (paper). The same ballots and class-assignment random draws are paired
across skews, bases and tightnesses within a replicate (class seed = profile
seed + 100000).

The party-list part uses 120 voters, 15 candidates and six seats. The three
parties have five candidates each. Voter party probabilities are balanced
(one third each) or skewed (.5, .3, .2). Each approval is flipped with
probability .05 or .15. Each of the four settings has three independent profiles
in quick and 300 in paper. The fixed paper sample gives a 95% chance to observe
at least one failure at a 1% failure rate. Seeds start at 801000 or 820000 and
cycle through party-size and noise settings in batches of three or 50 replicates
per setting. Each profile is shared across tightness 0, .2, .4, .6, .8, 1
and all three quota bases. The voters basis uses each party's realized share
of voters. We measure feasibility of DIV, DIV with JR, and DIV with EJR+,
and welfare prices for DIV alone, EJR+ alone, and their conjunction.

For a class with target a = k times its share of candidates, approvals or voters
under the selected basis, lower and upper bounds interpolate as floor(t*a) and
ceil(a + (1-t)*(k-a)), with the upper bound capped at class size. Feasibility
is the indicator that some size-k committee meets all constraints. We use
div_feasible for DIV and exact welfare optimization for DIV with JR or EJR+.
The price divides the exact unrestricted optimum by the constrained optimum.
It is measured for welfare and coverage under DIV, and for welfare under each
conjunction. Loss is 100 times one minus the reciprocal price. A zero-over-zero
ratio is one. An infeasible requirement has an infinite price and contributes
zero to feasibility. Each loss mean uses the profiles feasible for its own requirement.

Quota miss sums all lower-bound shortfalls and upper-bound excesses in seats
for AV, seq-PAV and MES + AV. For DIV-AV and DIV-seq-CC we record the quota
verdict and the achieved welfare or coverage divided by its exact DIV-constrained
optimum. Welfare counts approvals of winners. Coverage counts represented voters.
trials.csv contains these observations, integer scores, committees and the class
bounds. Exact ratios use numerator and denominator (1/0 denotes infinity).
summary.csv gives count, mean, sample SD, range and pointwise 95% intervals
(Wilson for indicators, Student t intersected with the metric range otherwise).
manifest.json records the parameters, seeds and sources.

price_vs_tightness shows mean feasible loss by objective (row), basis (column)
and skew (line). quota_miss shows mean missed seats at tight pool-based quotas.
joint_price compares the welfare losses of DIV, EJR+ and both under pool-based
quotas at 5% ballot noise. Panels distinguish balanced and skewed parties.
In every paper party-list cell (party size, noise, quota basis and tightness),
all 300 of 300 profiles admitted a committee satisfying DIV and EJR+ (100%,
pointwise 95% Wilson interval 98.74% to 100%).
"""
import json
import time
from pathlib import Path

from method.axioms.diversity import div_feasible, proportional_quotas
from method.core import constraint, get_rule
from synthetic_exp import plotting
from synthetic_exp.common import experiment_cli, fresh_output_dir, read_table, results_dir
from synthetic_exp.experiments import e07_exo_vs_endo as e07
from synthetic_exp.generators.attributes import add_candidate_classes
from synthetic_exp.generators.random_models import impartial_culture, party_list

EXPERIMENT = "e08"
BASES = ("pool", "approvals")
PARTY_BASES = ("pool", "approvals", "voters")
PARTY_WEIGHTS = {"balanced": (1/3, 1/3, 1/3), "skewed": (.5, .3, .2)}
RULES = ("av", "seq_pav", "mes+av")
REQUIREMENTS = ("div", "div & jr", "div & ejr+")
PRESETS = {
    "quick": dict(n=100, m=15, k=6, skews=(1,), tightness=(0, .5, 1), repetitions=3, seed_start=800000,
                  party_seed_start=801000, party_repetitions=3),
    "paper": dict(n=100, m=15, k=6, skews=(0, .5, 1), tightness=(0, .2, .4, .6, .8, 1),
                  repetitions=50, seed_start=810000, party_seed_start=820000, party_repetitions=300),
}


def _quota_observations(instance, quotas, free, elections):
    rows = []
    div = constraint("div", quotas=quotas)
    status, possible = e07._call(div_feasible, instance, quotas)
    rows.append(e07._feasibility("infeasible" if possible is False else status, constraint="div"))
    limited = {}
    for objective in ("sw", "cov"):
        limited[objective] = e07._optimum(instance, objective, (div,))
        rows.extend(e07._price_rows(free[objective], limited[objective], objective=objective, constraint="div"))
    for name in ("jr", "ejr+"):
        conjunction = f"div & {name}"
        joint = e07._optimum(instance, "sw", (div, constraint(name)))
        rows.append(e07._feasibility(joint[0], constraint=conjunction))
        rows.extend(e07._price_rows(free["sw"], joint, objective="sw", constraint=conjunction))

    for name, election in elections.items():
        checked, result = e07._checked(instance, election, div)
        rows.append(e07._measure("missed_seats", result.degree if checked == "ok" else None,
                                 status=checked, committee=e07._members(election[1]), constraint="div", rule=name))
    for name, objective in (("div_av", "sw"), ("div_seq_cc", "cov")):
        election = e07._call(get_rule(name), instance, quotas=quotas)
        rows.append(e07._score_share(instance, election, limited[objective], objective, rule=name, constraint="div"))
        checked, result = e07._checked(instance, election, div)
        rows.append(e07._measure("satisfied", int(result.satisfied) if checked == "ok" else None, status=checked,
                                 committee=e07._members(election[1]), rule=name, constraint="div"))
    return rows


def _party_observations(instance, quotas, free, ejr_only):
    div = constraint("div", quotas=quotas)
    status, possible = e07._call(div_feasible, instance, quotas)
    rows = [e07._feasibility("infeasible" if possible is False else status, constraint="div")]
    div_only = e07._optimum(instance, "sw", (div,))
    for name in ("jr", "ejr+"):
        joint = e07._optimum(instance, "sw", (div, constraint(name)))
        label = f"div & {name}"
        rows.append(e07._feasibility(joint[0], constraint=label))
        if name == "ejr+":
            rows.extend(e07._price_rows(free, joint, objective="sw", constraint=label))
    for name, optimum in (("div", div_only), ("ejr+", ejr_only)):
        rows.extend(e07._price_rows(free, optimum, objective="sw", constraint=name))
    return rows


def _quota_grid(instance, attribute, task, measure, *args):
    # Rounding can give distinct bases or tightness levels identical class bounds.
    by_bounds = {}
    for basis in task["bases"]:
        for tightness in task["tightness"]:
            quotas = proportional_quotas(instance, [attribute], tightness=tightness, basis=basis)
            bounds = json.dumps(quotas[attribute], sort_keys=True, separators=(",", ":"))
            if bounds not in by_bounds:
                by_bounds[bounds] = measure(instance, quotas, *args)
            for row in by_bounds[bounds]:
                yield dict(basis=basis, tightness=tightness, quotas=bounds, **row)


def _party_trial(task):
    instance = party_list(task["n"], task["m"], task["k"], parties=len(task["weights"]),
                          weights=task["weights"], noise=task["noise"], seed=task["seed"])
    free = e07._optimum(instance, "sw")
    ejr_only = e07._optimum(instance, "sw", (constraint("ejr+"),))
    fields = {key: task[key] for key in ("part", "n", "m", "k", "party_size", "noise", "replicate", "seed")}
    sizes = instance.voter_groups("party")
    fields["party_counts"] = " ".join(str(len(sizes.get(p, ()))) for p in range(len(task["weights"])))
    grid = _quota_grid(instance, "party", task, _party_observations, free, ejr_only)
    return [{**fields, **row} for row in grid]


def trial(task):
    """Evaluate the paired quota configurations on one profile of the requested model."""
    if task.get("part") == "party_list":
        return _party_trial(task)
    profile = impartial_culture(task["n"], task["m"], task["k"], p=task["p"], seed=task["seed"])
    free = {obj: e07._optimum(profile, obj) for obj in ("sw", "cov")}
    elections = {name: e07._call(get_rule(name), profile) for name in task["rules"]}
    fields = {key: task[key] for key in ("n", "m", "k", "replicate", "seed", "class_seed")}
    rows = []
    for skew in task["skews"]:
        instance = add_candidate_classes(profile, "class", classes=task["classes"], skew=skew, seed=task["class_seed"])
        grid = _quota_grid(instance, "class", task, _quota_observations, free, elections)
        rows.extend(dict(fields, part="impartial_culture", skew=skew, **row) for row in grid)
    return rows


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    """Write the paired trial measurements, configuration summaries and manifest."""
    started = time.time()
    party = dict(n=120, m=15, k=6, weights=PARTY_WEIGHTS, noise=(.05, .15),
                 bases=PARTY_BASES, tightness=(0, .2, .4, .6, .8, 1))
    params = dict(PRESETS[preset], p=.2, classes=3, bases=BASES, rules=RULES, requirements=REQUIREMENTS,
                  class_seed_offset=100000, party_list=party)
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset), force=force)
    tasks = []
    for rep in range(params["repetitions"]):
        seed = params["seed_start"] + rep
        tasks.append(dict(n=params["n"], m=params["m"], k=params["k"], p=params["p"], classes=params["classes"],
                          skews=params["skews"], bases=BASES, tightness=params["tightness"], rules=RULES,
                          replicate=rep, seed=seed, class_seed=seed + params["class_seed_offset"]))
    seed = params["party_seed_start"]
    batch = params["repetitions"]
    # Preserve the original seeds when adding balanced batches of party profiles.
    for start in range(0, params["party_repetitions"], batch):
        for size, weights in party["weights"].items():
            for noise in party["noise"]:
                for rep in range(start, min(start + batch, params["party_repetitions"])):
                    tasks.append(dict(part="party_list", n=party["n"], m=party["m"], k=party["k"],
                                      party_size=size, weights=weights, noise=noise, tightness=party["tightness"],
                                      bases=party["bases"], replicate=rep, seed=seed))
                    seed += 1
    return e07._write_run(out, experiment=EXPERIMENT, preset=preset, params=params, tasks=tasks,
                          workers=workers, fn=trial, keys=("part", "n", "m", "k", "skew", "party_size", "noise",
                                                         "basis", "tightness"),
                          sources=[__file__, e07.__file__], started=started)


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Draw the objective losses and missed seats from summary.csv."""
    import matplotlib.pyplot as plt

    plotting.apply_style()
    out = Path(out_dir)
    dest = Path(fig_dir) if fig_dir is not None else out / "figures"
    data = read_table(out / "summary.csv")
    data = data[data.status == "ok"]
    ic = data[data.part == "impartial_culture"]
    skews = sorted(ic["skew"].unique())
    ticks = sorted(ic.tightness.unique())
    colors = plotting.sequential_colors(len(skews))
    paths = []

    loss = ic[(ic.constraint == "div") & (ic.metric == "loss_pct")]
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.45), sharex=True, sharey="row")
    for row, obj in enumerate(("sw", "cov")):
        for col, basis in enumerate(BASES):
            ax = axes[row, col]
            panel = loss[(loss.objective == obj) & (loss.basis == basis)]
            for i, skew in enumerate(skews):
                e07._line(ax, panel[panel["skew"] == skew], "tightness", f"Skew {skew:g}", obj, i, len(skews),
                          color=colors[i])
            ax.set_xticks(ticks)
            if row == 1:
                ax.set_xlabel(f"Quota tightness · {basis} basis")
        axes[row, 0].set_ylabel(f"Mean {plotting.display_name(obj)}\nloss (%)")
        axes[row, 0].set_ylim(bottom=-.045 * max(1, axes[row, 0].get_ylim()[1]))
    paths.extend(e07._save(fig, axes.flat, dest / f"{EXPERIMENT}_price_vs_tightness", 3))

    party = data[(data.part == "party_list") & (data.noise == .05) & (data.basis == "pool") &
                 (data.metric == "loss_pct") & (data.objective == "sw")]
    series = ("div", "ejr+", "div & ejr+")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True)
    for ax, size in zip(axes, PARTY_WEIGHTS):
        panel = party[party.party_size == size]
        for i, name in enumerate(series):
            parts = name.split(" & ")
            label = " and ".join(map(plotting.display_name, parts))
            color = plotting.NEUTRAL_DARK if len(parts) > 1 else plotting.color_for(name)
            e07._line(ax, panel[panel.constraint == name], "tightness", label, parts[-1], i, len(series), color=color)
        ax.set_xticks(sorted(party.tightness.unique()))
        ax.set_xlabel(f"Quota tightness · {size} parties")
    axes[0].set_ylabel("Mean welfare loss (%)")
    axes[0].set_ylim(bottom=-.045 * max(1, axes[0].get_ylim()[1]))
    paths.extend(e07._save(fig, axes, dest / f"{EXPERIMENT}_joint_price", 3,
                           legend_title="Pool-based quotas · 5% ballot noise"))

    missed = ic[(ic.basis == "pool") & (ic.metric == "missed_seats") & (ic.tightness == 1)]
    fig, ax = plt.subplots(figsize=(4.15, 2.95))
    for i, rule in enumerate(RULES):
        e07._line(ax, missed[missed.rule == rule], "skew", plotting.display_name(rule), rule, i, len(RULES))
    ax.set_xticks(skews)
    if len(skews) == 1:
        ax.set_xlim(skews[0] - .3, skews[0] + .3)
    ax.set_xlabel("Candidate-class skew")
    ax.set_ylabel("Mean quota miss (seats)")
    ax.set_ylim(bottom=-.045 * max(1, ax.get_ylim()[1]))
    paths.extend(e07._save(fig, (ax,), dest / f"{EXPERIMENT}_quota_miss", 3))
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
