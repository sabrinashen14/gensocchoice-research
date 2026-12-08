"""How often does a uniform committee satisfy JR or EJR+ on the Warsaw ballots?

Following the questions of Boehmer, Glessen and Peters, projects have unit cost.
Paper uses all ten bundled elections. For each distinct k = round(m*j/10),
j = 1,...,9, it makes 1,000 independent uniform size-k draws with replacement
between draws. Quick uses Wysokie Okecie, Praga-Polnoc 2017 and Obszar 3,
j = 2,5,8 and 30 draws. Each seed is 110000 + 1000*selection_index + k.

Each trials.csv row records the two success counts divided by the same number
of draws, their 95% Wilson intervals, and the committees, verdicts and degrees
of AV and MES completed by Phragmen. JR degree is the largest unrepresented
support of a candidate times k/n. EJR+ degree maximizes the number of supporters
of an unelected candidate with utility below ell, times k/(ell*n), over that
candidate and ell = 1,...,k. Verdicts use exact quotas. The Bernoulli summaries
in summary.csv describe variation across draws. The manifest records seeds,
parameters and source hashes. In r1_share_vs_k each panel is an election.
Read the heights as satisfaction probabilities and the bands as pointwise
Monte Carlo intervals for this fixed election.
"""
from __future__ import annotations

import math
import random
import time
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

from dataset.selection import SELECTED, load_selected, selected_path
from method.axioms.endogenous import check_all, check_ejr_plus, check_jr
from method.core import InfeasibleError, TooLargeError, UndecidedError, get_rule
from synthetic_exp import plotting
from synthetic_exp.common import (REPO_ROOT, experiment_cli, fresh_output_dir, read_table,
                                  results_dir, run_trials, write_manifest, write_table)

EXPERIMENT = "r1"
PRESETS = {
    "quick": dict(instances=("wysokie_okecie_2017", "praga_polnoc_2017", "obszar_3_2019"),
                  tenths=(2, 5, 8), samples=30),
    "paper": dict(instances=tuple(SELECTED), tenths=tuple(range(1, 10)), samples=1000),
}
_AXIOMS = ("jr", "ejr+")
_Z95 = NormalDist().inv_cdf(0.975)
_FAILURES = {TooLargeError: "too_large", UndecidedError: "undecided", InfeasibleError: "infeasible"}


def _sources(module, names):
    # Hash the loader code and the input files actually used by this run.
    return [module, __file__, "method", "synthetic_exp/generators", "synthetic_exp/common.py",
            "synthetic_exp/plotting.py", "dataset/selection.py",
            *sorted((REPO_ROOT / "dataset/pabulib").glob("*.py")), *(selected_path(n) for n in names)]


def _instance_label(name):
    district, year = name.rsplit("_", 1)
    district = {"wysokie_okecie": "Wysokie Okęcie", "ursynow_wp": "Ursynów WP",
                "praga_polnoc": "Praga-Północ", "srodmiescie": "Śródmieście",
                "wilanow": "Wilanów"}.get(district, plotting.display_name(district).title())
    return f"{district} {year}"


def _wilson(hits, total):
    if total == 0:
        return None, None
    p = hits / total
    z2 = _Z95 ** 2
    center = hits + z2 / 2
    radius = _Z95 * math.sqrt(total * p * (1 - p) + z2 / 4)
    return (0.0 if hits == 0 else (center - radius) / (total + z2),
            1.0 if hits == total else (center + radius) / (total + z2))


def _binary_summary(hits, total):
    lo, hi = _wilson(hits, total)
    return dict(count=total, successes=hits, mean=hits / total if total else None,
                std=math.sqrt(hits * (total - hits) / (total * (total - 1))) if total > 1 else None,
                min=int(hits == total) if total else None, max=int(hits > 0) if total else None,
                ci_low=lo, ci_high=hi)


def _sample_committees(instance, samples, seed):
    rng = random.Random(seed)
    candidates = range(instance.m)
    for _ in range(samples):
        committee = tuple(sorted(rng.sample(candidates, instance.k)))
        plus = check_ejr_plus(instance, committee).satisfied
        jr = True if plus is True else check_jr(instance, committee).satisfied
        if jr is None or plus is None:
            raise UndecidedError("The sampled committee has an undecided JR or EJR+ verdict")
        yield committee, jr, plus


def trial(task) -> list[dict]:
    instance = load_selected(task["instance"], k="half").with_k(task["k"])
    row = dict(**task, m=instance.m, n=instance.n, k_over_m=instance.k / instance.m,
               status="ok", sample_status="ok")
    counts = dict(jr=0, ejr_plus=0)
    try:
        for _, jr, plus in _sample_committees(instance, task["samples"], task["seed"]):
            counts["jr"] += jr
            counts["ejr_plus"] += plus
    except tuple(_FAILURES) as exc:
        row["status"] = row["sample_status"] = _FAILURES[type(exc)]
    for name, hits in counts.items():
        ok = row["sample_status"] == "ok"
        row[f"count_{name}"] = hits if ok else None
        row[f"share_{name}"] = hits / task["samples"] if ok else None
        lo, hi = _wilson(hits, task["samples"]) if ok else (None, None)
        row[f"share_{name}_ci_low"], row[f"share_{name}_ci_high"] = lo, hi

    for rule, prefix in (("av", "av"), ("mes+phragmen", "mes_phragmen")):
        row[f"{prefix}_status"] = "ok"
        row[f"{prefix}_committee"] = None
        for axiom in ("jr", "ejr_plus"):
            row[f"{prefix}_{axiom}"] = row[f"{prefix}_{axiom}_degree"] = None
        try:
            committee = instance.committee(get_rule(rule)(instance), size=instance.k)
            row[f"{prefix}_committee"] = " ".join(map(str, committee))
            for name, result in check_all(instance, committee, axioms=_AXIOMS).items():
                key = f"{prefix}_{name.replace('+', '_plus')}"
                row[key], row[f"{key}_degree"] = result.satisfied, result.degree
                if result.satisfied is None:
                    row["status"] = row[f"{prefix}_status"] = "undecided"
        except tuple(_FAILURES) as exc:
            row["status"] = row[f"{prefix}_status"] = _FAILURES[type(exc)]
    return [row]


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    started = time.time()
    params = PRESETS[preset]
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset, root="dataset"), force=force)
    tasks = []
    for name in params["instances"]:
        m = load_selected(name, k="half").m
        sizes = sorted({round(Fraction(j * m, 10)) for j in params["tenths"]})
        for k in sizes:
            seed = 110000 + 1000 * tuple(SELECTED).index(name) + k
            tasks.append(dict(instance=name, k=k, samples=params["samples"], seed=seed))
    rows = [row for batch in run_trials(trial, tasks, workers=workers) for row in batch]
    summary = []
    for row in rows:
        for axiom in _AXIOMS:
            tag = axiom.replace("+", "_plus")
            counts = (row[f"count_{tag}"], row["samples"]) if row["sample_status"] == "ok" else (0, 0)
            summary.append({key: row[key] for key in ("instance", "m", "n", "k", "k_over_m", "samples")}
                           | dict(axiom=axiom, status=row["sample_status"], **_binary_summary(*counts)))
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", summary)
    write_manifest(out, experiment=EXPERIMENT, preset=preset, params={**params, "workers": workers},
                   seeds=[t["seed"] for t in tasks], sources=_sources(__file__, params["instances"]),
                   started=started)
    return out


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    data = read_table(out / "summary.csv")
    names = data["instance"].unique()
    cols = len(names) if len(names) <= 5 else 5
    rows = math.ceil(len(names) / cols)
    plotting.apply_style()
    fig, axes = plt.subplots(rows, cols, squeeze=False, sharex=True, sharey=True,
                             figsize=(max(5.8, 1.75 * cols), 1.8 * rows + 0.95))
    for ax, name in zip(axes.flat, names):
        case = data[(data["instance"] == name) & (data["status"] == "ok")]
        for axiom in _AXIOMS:
            points = case[case["axiom"] == axiom].sort_values("k")
            x = points.k_over_m.to_numpy()
            color = plotting.color_for(axiom)
            ax.plot(x, points["mean"], color=color, marker=plotting.marker_for(axiom),
                    linestyle=plotting.linestyle_for(axiom), label=plotting.display_name(axiom),
                    markersize=4.6 if axiom == "jr" else 2.7, linewidth=2.6 if axiom == "jr" else 1.3)
            ax.fill_between(x, points.ci_low, points.ci_high, color=color, alpha=0.19, linewidth=0)
        ax.set_xlabel(_instance_label(name))
        ax.set(xlim=(0, 1), ylim=(-0.03, 1.03), xticks=(0.1, 0.5, 0.9), yticks=(0, 0.5, 1))
    for ax in list(axes.flat)[len(names):]:
        ax.remove()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    fig.supxlabel("Committee size (share of projects)", fontsize=10)
    fig.supylabel("Share of committees satisfying the axiom", fontsize=10)
    paths = plotting.save_figure(fig, Path(fig_dir or out / "figures") / "r1_share_vs_k")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, root="dataset", description=__doc__))
