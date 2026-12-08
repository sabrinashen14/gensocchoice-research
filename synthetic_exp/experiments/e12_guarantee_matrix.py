"""Which voting rules satisfy the seven endogenous representation axioms?

For Section 5, all 15 rules face the same election on each draw, with 30
voters and four seats. The four models pooled at nine candidates are
independent approvals (p=.3), uniform 2D Euclidean (radius .35), party list
(three equally likely parties, entry noise .1) and resampling (p=.3, phi=.5).
A fifth model, party_list_cohesive, has 12 candidates in three four-candidate
lists. Voters draw a party with probabilities (.5, .3, .2) and each approval
is flipped with probability .02. Quick uses five draws per model and paper
uses 250. Model j and replicate i, both zero-based, use seed 12,000,000 +
10,000*j + i in the order above. The random committee uses that seed plus
1,000,000, independently of ballot generation.

Each axiom observation is the Boolean verdict of check_all at strength one.
A group is entitled to l seats when its size is at least l*n/k. PJR and EJR
test entitled groups with l common approvals. PJR requires l approved winners
in the group's union, EJR requires one voter approving l winners, and JR is
the level-one condition. PJR+ and EJR+ use the respective tests for entitled
groups sharing one unelected candidate. FPJR and FJR use the respective tests
for groups entitled to |T| seats for some nonempty set T from which every
member approves at least l candidates.
For G in {sw, cov}, the objective share is G(W) / max_{|U|=k} G(U), with a
share of one if the optimum is zero. Welfare counts approvals of winners and
coverage counts voters approving at least one winner. Both denominators are
exact optima. A check mark uses the registry entry for the rule, or for GCR
in the case of GCR + AV, since adding winners preserves its guarantees.

trials.csv contains one row per instance, rule and measurement. summary.csv
reports model-specific and pooled counts, means, sample standard deviations,
extrema and 95% intervals using decided observations. Each summary row lists
its included models and election dimensions. Binary shares use Wilson
intervals and objective shares use Student t intervals clipped to [0, 1].
The manifest records the configuration, seeds and source hashes. For each
model and violated guarantee, counterexamples.json preserves the first
election, its committee and the checker's witness in replicate order.

e12_guarantee_matrix shows the four nine-candidate models pooled.
e12_guarantee_matrix_cohesive shows the 12-candidate party-list model.
Read across a rule's row in either figure. The first seven percentages
give the share of elections satisfying each axiom. The last two give the mean
percentage of optimal welfare and coverage. Darker cells mean higher shares.
The whisker below each mean gives its 95% interval relative to that mean, on
a percentage-point scale shared by both figures. A dash denotes an unavailable estimate.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, fmean, stdev
from time import time

from method.axioms.endogenous import check_all
from method.core import InfeasibleError, TooLargeError, UndecidedError, get_objective, get_rule, rule_info
from method.optimize.brute import best_committee
from method.rules.completion import two_stage
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)
from synthetic_exp.generators.random_models import MODELS

EXPERIMENT = "e12"
PRESETS = {"quick": {"repetitions": 5}, "paper": {"repetitions": 250}}
POOLED_MODELS = ("impartial_culture", "euclidean_2d", "party_list", "resampling")
COHESIVE_MODEL = "party_list_cohesive"
CANDIDATES_BY_MODEL = {**dict.fromkeys(POOLED_MODELS, 9), COHESIVE_MODEL: 12}
MODEL_PARAMS = {
    "impartial_culture": {"p": 0.3},
    "euclidean_2d": {"dim": 2, "radius": 0.35},
    "party_list": {"parties": 3, "noise": 0.1},
    "resampling": {"p": 0.3, "phi": 0.5},
    COHESIVE_MODEL: {"parties": 3, "weights": (0.5, 0.3, 0.2), "noise": 0.02},
}
RULES = ("av", "cc", "seq_cc", "pav", "seq_pav", "random", "greedy_cc+av",
         "greedy_cc+cc", "gjcr+av", "gjcr+cc", "mes+av", "mes+cc", "mes+phragmen",
         "seq_phragmen", "gcr+av")
AXIOMS = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")
OBJECTIVES = ("sw", "cov")
_COLUMNS = ("model", "replicate", "seed", "rule_seed", "n", "m", "k", "rule", "committee",
            "metric", "axiom", "guaranteed", "satisfied", "score", "optimum", "numerator",
            "denominator", "value", "status")


def _attempt(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), "ok"
    except TooLargeError:
        return None, "too_large"
    except UndecidedError:
        return None, "undecided"
    except InfeasibleError:
        return None, "infeasible"


def _tasks(repetitions):
    tasks = []
    for j, model in enumerate((*POOLED_MODELS, COHESIVE_MODEL)):
        for i in range(repetitions):
            seed = 12_000_000 + 10_000 * j + i
            tasks.append(dict(model=model, model_params=MODEL_PARAMS[model], replicate=i, seed=seed,
                              rule_seed=seed + 1_000_000, n=30, m=CANDIDATES_BY_MODEL[model], k=4, rules=RULES,
                              axioms=AXIOMS, strength=1, budget=2_000_000))
    return tasks


def trial(task) -> list[dict]:
    """Measure all rules on one election, sharing only identical-committee checks."""
    model = task["model"]
    generator = MODELS[{"euclidean_2d": "euclidean", COHESIVE_MODEL: "party_list"}.get(model, model)]
    instance = generator(task["n"], task["m"], task["k"], seed=task["seed"], **task["model_params"])
    base = {key: task[key] for key in ("model", "replicate", "seed", "rule_seed", "n", "m", "k")}
    optima = {g: _attempt(best_committee, instance, g, lexicographic=False) for g in OBJECTIVES}
    rows = []
    checks = {}
    for name in task["rules"]:
        if name == "gcr+av":
            rule, info = two_stage("gcr", "av"), rule_info("gcr")
        else:
            rule, info = get_rule(name), rule_info(name)
        params = {"seed": task["rule_seed"]} if name == "random" else {}
        committee, status = _attempt(rule, instance, **params)
        if status == "ok":
            committee = instance.committee(committee, size=instance.k)
            if committee not in checks:
                checks[committee] = _attempt(check_all, instance, committee, axioms=task["axioms"],
                                             strength=task["strength"], budget=task["budget"])
        record = dict(base, rule=name, committee=None if committee is None else " ".join(map(str, committee)))
        verdicts, check_status = checks.get(committee, (None, status))
        for axiom in task["axioms"]:
            result = verdicts[axiom] if check_status == "ok" else None
            satisfied = result.satisfied if result is not None else None
            row = dict(record, metric="satisfied", axiom=axiom, guaranteed=axiom in info.guarantees,
                       satisfied=satisfied, value=None if satisfied is None else int(satisfied),
                       status="undecided" if result is not None and satisfied is None else check_status)
            if row["guaranteed"] and satisfied is False:
                row["_counterexample"] = dict(base, rule=name, guarantee_source=info.name, axiom=axiom,
                                              instance=instance.to_dict(), committee=committee,
                                              strength=task["strength"], budget=task["budget"],
                                              method=result.method, witness=result.witness)
            rows.append(row)
        for g, (optimum, opt_status) in optima.items():
            if opt_status == "ok" and not optimum.feasible:
                opt_status = "infeasible"
            row = dict(record, metric=f"{g}_share", axiom=None, guaranteed=None,
                       status=opt_status if status == "ok" else status)
            if row["status"] == "ok":
                score = get_objective(g)(instance, committee)
                share = Fraction(score, optimum.value) if optimum.value else Fraction(1)
                row.update(score=score, optimum=optimum.value, numerator=share.numerator,
                           denominator=share.denominator, value=float(share))
            rows.append(row)
    return rows


def _interval(n, mean, sd, binary):
    from scipy.stats import t

    if binary:
        z = NormalDist().inv_cdf(0.975)
        z2 = z * z
        center = (n * mean + z2 / 2) / (n + z2)
        half = z * sqrt(n * mean * (1 - mean) + z2 / 4) / (n + z2)
        return (0.0 if mean == 0 else center - half, 1.0 if mean == 1 else center + half)
    if n == 1:
        return None, None
    half = float(t.ppf(0.975, n - 1)) * sd / sqrt(n)
    return max(0.0, mean - half), min(1.0, mean + half)


def _summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["rule"], row["metric"], row["axiom"]
        groups[row["model"], *key].append(row)
        if row["model"] in POOLED_MODELS:
            groups["pooled", *key].append(row)

    summary = []
    for (model, rule, metric, axiom), group in groups.items():
        statuses = Counter(row["status"] for row in group)
        values = [row["value"] for row in group if row["status"] == "ok"]
        count = len(values)
        mean = fmean(values) if count else None
        sd = stdev(values) if count > 1 else None
        low, high = _interval(count, mean, sd, axiom is not None) if count else (None, None)
        guaranteed = group[0]["guaranteed"]
        hits = sum(values) if axiom is not None else None
        included = ", ".join(dict.fromkeys(r["model"] for r in group)) if model == "pooled" else model
        summary.append(dict(model=model, included_models=included, n=group[0]["n"], m=group[0]["m"],
                            k=group[0]["k"], rule=rule, metric=metric, axiom=axiom,
                            guaranteed=guaranteed, instances=len(group), count=count,
                            satisfied_count=hits, share_satisfied=mean if axiom is not None else None,
                            counterexamples=count - hits if guaranteed else None,
                            mean=mean, std=sd, min=min(values, default=None), max=max(values, default=None),
                            ci_low=low, ci_high=high, too_large_count=statuses["too_large"],
                            undecided_count=statuses["undecided"], infeasible_count=statuses["infeasible"],
                            status="ok" if count else group[0]["status"]))
    return sorted(summary, key=lambda row: (row["model"] != "pooled", row["model"]))


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started = time()
    tasks = _tasks(PRESETS[preset]["repetitions"])
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset), force=force)
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    examples = {}
    for row in rows:
        if "_counterexample" in row:
            examples.setdefault((row["model"], row["rule"], row["axiom"]), row.pop("_counterexample"))
    write_table(out / "trials.csv", rows, columns=_COLUMNS)
    write_table(out / "summary.csv", _summarize(rows))
    (out / "counterexamples.json").write_text(json.dumps(list(examples.values()), indent=2) + "\n",
                                              encoding="utf-8")
    params = dict(PRESETS[preset], models=MODEL_PARAMS, m_by_model=CANDIDATES_BY_MODEL,
                  pooled_models=POOLED_MODELS, workers=workers,
                  **{key: tasks[0][key] for key in ("n", "k", "rules", "axioms", "strength", "budget")})
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params=params,
                   seeds=[t["seed"] for t in tasks], sources=[__file__, "method", "synthetic_exp/generators",
                   "synthetic_exp/common.py", "synthetic_exp/plotting.py"], started=started,
                   extra={"rule_seed_offset": 1_000_000,
                          "violated_guaranteed_pairs": len({(r, a) for _, r, a in examples}),
                          "violated_guaranteed_pairs_by_model": {
                              model: sum(m == model for m, _, _ in examples) for model in MODEL_PARAMS}})
    return out


try:
    from synthetic_exp.plotting import sequential_colors
except ImportError:
    def sequential_colors(n):
        from matplotlib.colors import LinearSegmentedColormap, to_hex
        ramp = LinearSegmentedColormap.from_list("seq_blue", ["#9ec5f4", "#257de0", "#0b3a75"])
        return [to_hex(ramp(i / max(1, n - 1))) for i in range(n)]


def _draw_matrix(sample, regime_label, span, stem):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import numpy as np

    columns = [*AXIOMS, "sw_share", "cov_share"]

    def matrix(field):
        return sample.pivot(index="rule", columns="column", values=field).reindex(index=RULES, columns=columns)

    available = matrix("status") == "ok"
    means, lows, highs = [matrix(field).where(available).to_numpy(dtype=float) * 100
                          for field in ("mean", "ci_low", "ci_high")]
    flags = matrix("guaranteed").eq(True).to_numpy()
    fig, ax = plt.subplots(figsize=(plotting.DOUBLE_COLUMN[0], 5.6))
    paper, ink = fig.get_facecolor(), plt.rcParams["text.color"]
    cmap = LinearSegmentedColormap.from_list("shares", [paper, *sequential_colors(3)])
    image = ax.imshow(means, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(range(len(columns)), [plotting.display_name(a) for a in AXIOMS] +
                  [plotting.display_name(g).capitalize().replace(" ", "\n") for g in OBJECTIVES])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(RULES)), [plotting.display_name(r) for r in RULES])
    ax.tick_params(axis="both", length=0, labelsize=8, pad=4)
    ax.set_ylabel("Voting rule")
    ax.axvline(len(AXIOMS) - 0.5, color=paper, lw=2)
    for (i, j), mean in np.ndenumerate(means):
        color = paper if np.isfinite(mean) and mean >= 65 else ink
        percent = f"{mean:.1f}".removesuffix(".0") if np.isfinite(mean) else "–"
        ax.text(j, i - 0.10, ("✓ " if flags[i, j] else "") + percent,
                ha="center", va="center", fontsize=8.3, color=color)
        if np.isfinite(lows[i, j]) and np.isfinite(highs[i, j]):
            errors = [[max(0, mean - lows[i, j])], [max(0, highs[i, j] - mean)]]
            ax.errorbar(j, i + 0.25, xerr=np.array(errors) * 0.5 / span, color=color,
                        fmt=plotting.marker_for("sw"), markersize=1.5, elinewidth=0.7,
                        capsize=1.2, capthick=0.6)
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.046,
                       pad=0.02, aspect=44, ticks=[0, 25, 50, 75, 100])
    bar.ax.tick_params(labelsize=7, length=2)
    bar.outline.set_visible(False)
    bar.set_label("Elections satisfying the axiom (%)   •   Share of the objective optimum (%)", fontsize=8)
    ax.set_xlabel(f"{regime_label}   ·   {int(sample.instances.max()):,} elections\n"
                  f"✓  Registry guarantee     •     95% CI about each mean     •     "
                  f"Half a cell spans {span} percentage points", fontsize=7.5, labelpad=6)
    try:
        return plotting.save_figure(fig, stem)
    finally:
        plt.close(fig)


def plot(out_dir, fig_dir=None) -> list[Path]:
    """Plot both regimes from summary.csv with common row, color and interval scales."""
    import numpy as np

    out = Path(out_dir)
    destination = Path(fig_dir or out / "figures")
    summary = read_table(out / "summary.csv")
    summary["column"] = summary.axiom.fillna(summary.metric)
    regimes = {"pooled": ("Four models pooled, 9 candidates", "e12_guarantee_matrix"),
               COHESIVE_MODEL: ("Cohesive party lists, 12 candidates", "e12_guarantee_matrix_cohesive")}
    ok = summary.loc[summary.model.isin(regimes) & (summary.status == "ok")]
    offsets = np.r_[0.0, ok["mean"] - ok.ci_low, ok.ci_high - ok["mean"]]
    span = max(1, ceil(100 * np.nanmax(offsets) / 0.84))  # Keep whiskers inside each cell.
    plotting.apply_style()
    paths = []
    for model, (label, filename) in regimes.items():
        sample = summary.loc[summary.model == model]
        if not sample.empty:
            paths.extend(_draw_matrix(sample, label, span, destination / filename))
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__))
