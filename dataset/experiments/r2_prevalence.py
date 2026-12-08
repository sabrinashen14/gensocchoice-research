"""Which projects appear in uniformly sampled committees satisfying JR or EJR+?

All projects have unit cost and k = floor(m/2). Paper uses the ten bundled
Warsaw elections and 2,000 independent uniform draws per election. Quick uses
Wysokie Okecie and Obszar 3 with 60 draws each. The seed is 220000 plus the
election's zero-based selection index. Each draw contributes to every class
it belongs to, including the unconditional class.

trials.csv has one row per project. Approval share is its number of approving
voters divided by n. Prevalence is the number of eligible draws containing the
project divided by the number of eligible draws. Zero eligible draws leave
prevalence undefined. Fewer than 30 mark the pair insufficient. AV and
MES + Phragmen membership refer to their deterministic committees. summary.csv
describes the Bernoulli inclusion indicator in each class, with pointwise 95%
Wilson intervals. correlations.csv gives Spearman's rho across candidates
using average ranks for ties. Empty classes and constant ranks have no rho.
The manifest records the design, input hashes and seeds.

r2_prevalence_vs_approval shows the five cases named by Boehmer, Glessen and
Peters that are in the run. Each point is a candidate, with a vertical interval
for conditional prevalence. Hollow points mark insufficient samples. Counts
under each panel give the denominators. The dashed uniform baseline k/m is the
exact unconditional inclusion probability.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from dataset.selection import SELECTED, load_selected
from method.core import get_rule
from synthetic_exp import plotting
from synthetic_exp.common import (experiment_cli, fresh_output_dir, read_table, results_dir,
                                  run_trials, write_manifest, write_table)

from .r1_axiom_likelihood import (_AXIOMS, _FAILURES, _binary_summary, _instance_label,
                                  _sample_committees, _sources)

EXPERIMENT = "r2"
PRESETS = {
    "quick": dict(instances=("wysokie_okecie_2017", "obszar_3_2019"), samples=60),
    "paper": dict(instances=tuple(SELECTED), samples=2000),
}
_CLASSES = ("all", *_AXIOMS)
_MIN_FEASIBLE = 30


def trial(task) -> list[dict]:
    instance = load_selected(task["instance"], k="half")
    common = dict(**task, n=instance.n, m=instance.m, k=instance.k, status="ok", sample_status="ok",
                  uniform_baseline=instance.k / instance.m,
                  uniform_baseline_num=instance.k, uniform_baseline_den=instance.m)
    included = {name: [0] * instance.m for name in _CLASSES}
    feasible = dict.fromkeys(_CLASSES, 0)
    try:
        for committee, jr, plus in _sample_committees(instance, task["samples"], task["seed"]):
            for name, eligible in zip(_CLASSES, (True, jr, plus)):
                if eligible:
                    feasible[name] += 1
                    for c in committee:
                        included[name][c] += 1
    except tuple(_FAILURES) as exc:
        common["status"] = common["sample_status"] = _FAILURES[type(exc)]

    members = {}
    for column, rule in (("in_av", "av"), ("in_mes_phragmen", "mes+phragmen")):
        try:
            members[column] = set(instance.committee(get_rule(rule)(instance), size=instance.k))
        except tuple(_FAILURES) as exc:
            common["status"] = _FAILURES[type(exc)]
            members[column] = None

    scores = [0] * instance.m
    for ballot, weight in instance.ballot_types:
        for c in ballot:
            scores[c] += weight
    rows = []
    for c, score in enumerate(scores):
        row = dict(**common, candidate=c, project_id=instance.candidate_names[c],
                   approval_score=score, approval_share=score / instance.n)
        for column, committee in members.items():
            row[column] = c in committee if committee is not None else None
        for name in _CLASSES:
            tag = name.replace("+", "_plus")
            ok = common["sample_status"] == "ok"
            total = feasible[name] if ok else None
            hits = included[name][c] if ok else None
            row[f"feasible_{tag}"] = total
            row[f"prevalence_{tag}_num"], row[f"prevalence_{tag}_den"] = hits, total
            row[f"prevalence_{tag}"] = hits / total if total else None
            quality = None if total is None else "sufficient" if total >= _MIN_FEASIBLE else "insufficient"
            row[f"sample_quality_{tag}"] = quality
        rows.append(row)
    return rows


def run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path:
    from scipy.stats import spearmanr

    started = time.time()
    params = PRESETS[preset]
    out = fresh_output_dir(out_dir or results_dir(EXPERIMENT, preset, root="dataset"), force=force)
    tasks = [dict(instance=name, samples=params["samples"], seed=220000 + tuple(SELECTED).index(name))
             for name in params["instances"]]
    batches = run_trials(trial, tasks, workers=workers)
    rows, summary, correlations = [], [], []
    for batch in batches:
        rows.extend(batch)
        first = batch[0]
        for name in _CLASSES:
            tag = name.replace("+", "_plus")
            base = {key: first[key] for key in ("instance", "n", "m", "k", "samples", "uniform_baseline")}
            base.update(axiom=name, feasible_count=first[f"feasible_{tag}"],
                        sample_quality=first[f"sample_quality_{tag}"], status=first["sample_status"])
            for row in batch:
                counts = (row[f"prevalence_{tag}_num"], base["feasible_count"]) if base["status"] == "ok" else (0, 0)
                summary.append(dict(**base, candidate=row["candidate"], approval_share=row["approval_share"],
                                    **_binary_summary(*counts)))
            if name in _AXIOMS:
                # Integer counts have exactly the same ranks as the shares.
                approvals = [r["approval_score"] for r in batch]
                hits = [r[f"prevalence_{tag}_num"] for r in batch]
                rho = None
                if base["feasible_count"] and len(set(approvals)) > 1 and len(set(hits)) > 1:
                    rho = float(spearmanr(approvals, hits).statistic)
                correlations.append(dict(**base, spearman_rho=rho))
    write_table(out / "trials.csv", rows)
    write_table(out / "summary.csv", summary)
    write_table(out / "correlations.csv", correlations)
    write_manifest(out, experiment=EXPERIMENT, preset=preset,
                   params={**params, "k_mode": "half", "min_feasible": _MIN_FEASIBLE, "workers": workers},
                   seeds=[task["seed"] for task in tasks], sources=_sources(__file__, params["instances"]),
                   started=started)
    return out


def plot(out_dir, fig_dir=None) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    out = Path(out_dir)
    data = read_table(out / "summary.csv")
    names = [name for name in tuple(SELECTED)[:5] if name in set(data["instance"])]
    upper = math.ceil(10 * data.loc[data["instance"].isin(names), "approval_share"].max()) / 10
    cols = min(3, len(names))
    rows = math.ceil(len(names) / cols)
    plotting.apply_style()
    fig, axes = plt.subplots(rows, cols, squeeze=False, sharex=True, sharey=True,
                             figsize=(max(5.9, 2.65 * cols), 2.2 * rows + 1.05))
    handles = []
    insufficient = False
    for ax, name in zip(axes.flat, names):
        case = data[data["instance"] == name]
        baseline = case["uniform_baseline"].iloc[0]
        theory = ax.axhline(baseline, **plotting.THEORY_STYLE, label="Uniform baseline (k/m)")
        labels = []
        for axiom in _AXIOMS:
            points = case[(case["axiom"] == axiom) & (case["status"] == "ok")]
            total = int(points["count"].iloc[0]) if len(points) else None
            low_sample = total is not None and total < _MIN_FEASIBLE
            insufficient |= low_sample
            labels.append(f"{plotting.display_name(axiom)} {total if total is not None else '—'}")
            points = points.dropna(subset=["mean"])
            x, y = points.approval_share, points["mean"]
            color = plotting.color_for(axiom)
            ax.vlines(x, points.ci_low, points.ci_high, color=color, alpha=0.27, linewidth=0.7)
            ax.scatter(x, y, marker=plotting.marker_for(axiom), s=33 if axiom == "jr" else 12, edgecolors=color,
                       facecolors="none" if low_sample else color, linewidths=0.75, alpha=0.82)
        ax.set_xlabel(_instance_label(name) + "\n" + "  ·  ".join(labels), fontsize=8.5)
        ax.set(xlim=(-0.018, upper + 0.018), ylim=(-0.035, 1.035), yticks=(0, 0.5, 1))
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
    for axiom in _AXIOMS:
        handles.append(Line2D([], [], color=plotting.color_for(axiom), marker=plotting.marker_for(axiom),
                              linestyle="none", label=plotting.display_name(axiom)))
    handles.append(theory)
    if insufficient:
        handles.append(Line2D([], [], color=plotting.THEORY_STYLE["color"], marker=plotting.marker_for("jr"),
                              markerfacecolor="none", linestyle="none", label="Fewer than 30 eligible draws"))
    if len(names) < axes.size:
        legend_ax = axes.flat[len(names)]
        legend_ax.set_axis_off()
        legend_ax.legend(handles=handles, loc="center left", fontsize=9)
        for ax in list(axes.flat)[len(names) + 1:]:
            ax.remove()
    else:
        fig.legend(handles=handles, loc="outside upper center", ncols=2 if insufficient else 3)
    fig.supxlabel("Share of voters approving the project", fontsize=10)
    fig.supylabel("Share of eligible committees containing the project", fontsize=10)
    paths = plotting.save_figure(fig, Path(fig_dir or out / "figures") / "r2_prevalence_vs_approval")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    raise SystemExit(experiment_cli(run, plot, experiment=EXPERIMENT, root="dataset", description=__doc__))
