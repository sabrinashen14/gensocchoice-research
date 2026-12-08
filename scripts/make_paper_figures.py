"""Draw the two figures of the survey's platform section from the committed results.

No simulation is run here. The script only reads the summary tables written by

    python -m synthetic_exp.experiments.e02_average_price --preset paper
    python -m synthetic_exp.experiments.e07_exo_vs_endo --preset paper

fig_welfare_loss (synthetic_exp/results/e02/paper/summary.csv)
  (a) mean welfare loss under JR by committee size for five ballot models
      (n = 40, m = 12, 100 elections per model and k);
  (b) mean welfare loss under JR by approval flip probability for two
      party-list bloc structures (n = 60, m = 14, k = 5, 100 elections per cell);
  both against the loss 1 - (2 sqrt(k) - 1) / k implied by the upper bound
  k / (2 sqrt(k) - 1) on the price.

fig_exo_vs_endo (synthetic_exp/results/e07/paper/summary.csv)
  mean welfare loss under EXO, JR, EJR+, and EXO together with EJR+ by homophily
  (n = 120, m = 15, k = 6, 60 profiles per point) for
  (a) three voter groups of 40 voters each and (b) groups of 60, 40 and 20 voters.

Error bars are the 95% confidence intervals stored in the summaries. Run from the
repository root:

    python scripts/make_paper_figures.py              # docs/figures/, shown in the README
    python scripts/make_paper_figures.py --out DIR    # for example the paper's figures/
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Allow direct execution from scripts/.

from synthetic_exp import plotting

RESULTS = ROOT / "synthetic_exp" / "results"
DEFAULT_OUT = ROOT / "docs" / "figures"
FIGSIZE = (7.0, 3.05)
LOSS_LABEL = "Mean social welfare loss (%)"

EQUAL, SKEWED = "Party list, equal blocs", "Party list, 50/30/20 blocs"
BLOC_COLORS = {EQUAL: plotting.color_for("party_list"), SKEWED: plotting.PALETTE[5]}
MODELS = {  # model in the e02 summary -> (legend label, color)
    "impartial_culture": ("Impartial culture", plotting.color_for("impartial_culture")),
    "euclidean_1d": ("Euclidean (1D)", plotting.color_for("euclidean_1d")),
    "euclidean_2d": ("Euclidean (2D)", plotting.color_for("euclidean_2d")),
    "party_list": (EQUAL, BLOC_COLORS[EQUAL]),
    "party_list_cohesive": (SKEWED, BLOC_COLORS[SKEWED]),
}
BLOCS = {"equal": EQUAL, "50/30/20": SKEWED}
REQUIREMENTS = {  # constraint in the e07 summary -> (legend label, style key, color override)
    "exo": (r"EXO$_t$", "exo", None),
    "jr": ("JR", "jr", None),
    "ejr+": ("EJR+", "ejr+", None),
    "exo & ejr+": (r"EXO$_t$ and EJR+", "ejr+", plotting.NEUTRAL_DARK),
}


def bound(k):
    """Welfare loss (%) implied by the upper bound k / (2 sqrt(k) - 1) on the price."""
    k = np.asarray(k, dtype=float)
    return 100 * (1 - (2 * np.sqrt(k) - 1) / k)


def tag_panels(axes):
    for ax, tag in zip(axes, ("(a)", "(b)")):
        ax.text(0.02, 0.97, tag, transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold")


def estimate(ax, x, rows, **style):
    mean = rows.loss_percent_mean.to_numpy()
    errors = np.array([mean - rows.loss_percent_ci_low, rows.loss_percent_ci_high - mean])
    return ax.errorbar(x, mean, yerr=errors, marker="o", markersize=4, linewidth=1.5,
                       elinewidth=0.85, capsize=2, **style)


def welfare_loss_figure(plt):
    summary = pd.read_csv(RESULTS / "e02" / "paper" / "summary.csv", low_memory=False)
    rows = summary[(summary.objective == "sw") & (summary.axiom == "jr") & (summary.status == "ok")]
    by_k = rows[(rows.regime == "small") & (rows.scope == "by_k")]
    by_noise = rows[(rows.regime == "noise_sweep") & (rows.scope == "by_noise")]

    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=FIGSIZE)
    handles = {}

    ks = sorted(by_k.k.unique())
    for offset, (model, (label, color)) in zip(np.linspace(-0.1, 0.1, len(MODELS)), MODELS.items()):
        cell = by_k[by_k.model == model].sort_values("k")
        handles[label] = estimate(left, cell.k + offset, cell, color=color, label=label)
    grid = np.linspace(min(ks), max(ks), 80)
    handles["Worst-case bound"], = left.plot(grid, bound(grid), **plotting.THEORY_STYLE)
    left.set_xticks(ks)
    left.set_xticklabels([f"{int(k)}" for k in ks])
    left.set_xlim(min(ks) - 0.3, max(ks) + 0.3)
    left.set_xlabel("Committee size $k$ (seats)")
    left.set_ylabel(LOSS_LABEL)

    seats = by_noise.k.unique()
    assert len(seats) == 1, seats
    for blocs, label in BLOCS.items():
        cell = by_noise[by_noise.blocs == blocs].sort_values("noise")
        estimate(right, 100 * cell.noise, cell, color=BLOC_COLORS[label])
    right.axhline(float(bound(seats[0])), **plotting.THEORY_STYLE)
    right.set_xticks(sorted(100 * by_noise.noise.unique()))
    right.set_xticklabels([f"{value:g}" for value in sorted(100 * by_noise.noise.unique())])
    right.set_xlabel("Approval flip probability (%)")

    left.set_ylim(-1.2, 37.5)
    tag_panels((left, right))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=3, fontsize=8)
    return fig


def layered_line(ax, rows, label, style, index, total, *, color=None):
    """Draw wider series behind narrower ones so that coinciding curves stay visible."""
    rows = rows.sort_values("homophily")
    x, y = rows.homophily.to_numpy(dtype=float), rows["mean"].to_numpy(dtype=float)
    low, high = rows.ci_low.to_numpy(dtype=float), rows.ci_high.to_numpy(dtype=float)
    color = color or plotting.color_for(style)
    above = total - index - 1
    ax.errorbar(x, y, yerr=[(y - low).clip(min=0), (high - y).clip(min=0)], fmt="none", ecolor=color,
                elinewidth=0.65 + 0.18 * above, capsize=1.6 + 0.45 * above, capthick=0.7, zorder=1.9)
    return ax.plot(x, y, label=label, color=color, linewidth=1.1 + 0.55 * above,
                   marker=plotting.marker_for(style), markersize=3.4 + 1.35 * above, markeredgewidth=0.85,
                   markerfacecolor="none" if above else color)[0]


def exo_figure(plt):
    summary = pd.read_csv(RESULTS / "e07" / "paper" / "summary.csv", low_memory=False)
    rows = summary[(summary.part == "grouped") & (summary.metric == "loss_pct")
                   & (summary.objective == "sw") & (summary.status == "ok")]

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=FIGSIZE)
    handles = {}
    for ax, profile in zip(axes, ("equal", "unequal")):
        panel = rows[rows.size_profile == profile]
        for index, (constraint, (label, style, color)) in enumerate(REQUIREMENTS.items()):
            cell = panel[panel.constraint == constraint]
            assert len(cell) == panel.homophily.nunique(), (profile, constraint, len(cell))
            handles[label] = layered_line(ax, cell, label, style, index, len(REQUIREMENTS), color=color)
        ax.set_xticks(sorted(panel.homophily.unique()))
        ax.set_xlabel("Homophily $h$")
    axes[0].set_ylabel(LOSS_LABEL)
    axes[0].set_ylim(bottom=-0.045 * axes[0].get_ylim()[1])
    tag_panels(axes)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=4, fontsize=8)
    return fig


FIGURES = {"fig_welfare_loss": welfare_loss_figure, "fig_exo_vs_endo": exo_figure}


def draw(out_dir=DEFAULT_OUT) -> list[Path]:
    """Write every figure as PDF and PNG into `out_dir` and return the paths."""
    import matplotlib.pyplot as plt

    plotting.apply_style()
    paths = []
    for stem, figure in FIGURES.items():
        fig = figure(plt)
        paths.extend(plotting.save_figure(fig, Path(out_dir) / stem))
        plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, metavar="DIR",
                        help="output directory (default: docs/figures)")
    for path in draw(parser.parse_args().out):
        print(path)


if __name__ == "__main__":
    main()
