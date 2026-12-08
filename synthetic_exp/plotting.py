"""Shared figure sizes, publication style, and labels for approval elections."""
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.lines import Line2D

from method.core import canonical

SINGLE_COLUMN = (3.4, 2.6)
DOUBLE_COLUMN = (7.0, 2.8)
THEORY_STYLE = {"color": "#666666", "linestyle": "--", "linewidth": 1.0}
PALETTE: tuple[str, ...] = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
NEUTRAL_DARK = "#191919"

_SECONDARY = "#666666"
_COLORS = {
    name: color
    for color, names in (
        ("#257de0", ("av", "exo", "sw", "impartial_culture")),
        ("#f47230", ("cc", "seq_cc", "exo_first_stage", "exo_greedy", "fpjr", "cov", "euclidean_1d")),
        ("#00b894", ("pav", "seq_pav", "thiele", "seq_thiele", "pjr+", "euclidean_2d")),
        ("#f2a600", ("greedy_cc", "jr", "resampling")),
        ("#ee7fac", ("gjcr", "ejr+", "party_list")),
        ("#008a17", ("mes", "ejr", "grouped")),
        ("#6a4ce2", ("seq_phragmen", "div_av", "div_seq_cc", "pjr")),
        ("#ec4647", ("gcr", "fjr")),
    )
    for name in names
}
_NAMES = {
    "av": "AV", "cc": "CC", "seq_cc": "seq-CC", "pav": "PAV", "seq_pav": "seq-PAV",
    "thiele": "Thiele", "seq_thiele": "seq-Thiele", "greedy_cc": "GreedyCC",
    "gjcr": "GJCR", "mes": "MES", "gcr": "GCR", "seq_phragmen": "seq-Phragmén",
    "phragmen": "seq-Phragmén", "exo_first_stage": "EXO first stage", "exo_greedy": "EXO greedy",
    "div_av": "DIV-AV", "div_seq_cc": "DIV-seq-CC", "random": "Random",
    "optimum": "Optimum", "unconstrained": "Unconstrained", "sw": "social welfare", "cov": "coverage",
    "impartial_culture": "Impartial culture", "euclidean": "Euclidean",
    "euclidean_1d": "Euclidean (1D)", "euclidean_2d": "Euclidean (2D)",
    "resampling": "Resampling", "party_list": "Party list", "grouped": "Grouped electorate",
    **{name: name.upper() for name in ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr", "exo", "div")},
}
_COMPLETIONS = {
    "cc": ("--", "s"), "seq_cc": ("--", "s"),
    "phragmen": (":", "^"), "seq_phragmen": (":", "^"),
    "seq_pav": ("-.", "D"), "random": (":", "x"),
}


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9,
        "text.color": "#191919", "axes.labelcolor": "#191919",
        "xtick.color": _SECONDARY, "ytick.color": _SECONDARY, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e6e6",
        "axes.prop_cycle": mpl.cycler(color=[_SECONDARY]),
        "lines.linewidth": 1.8, "lines.markersize": 5, "lines.dotted_pattern": [1, 1.65],
        "legend.frameon": False, "legend.fontsize": 9, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
    })


def sequential_colors(n: int) -> list[str]:
    """Return a light-to-dark blue ramp for the levels of an ordered numeric parameter."""
    ramp = LinearSegmentedColormap.from_list("seq_blue", ["#9ec5f4", "#257de0", "#0b3a75"])
    return [to_hex(ramp(i / max(1, n - 1))) for i in range(n)]


def color_for(name: str) -> str:
    key = canonical(name)
    return _COLORS.get(key, _COLORS.get(key.partition("+")[0], _SECONDARY))


def marker_for(name: str) -> str:
    key = canonical(name)
    if key == "div":
        return "X"
    return _COMPLETIONS.get(key.partition("+")[2], ("-", "o"))[1]


def linestyle_for(name: str) -> str:
    return _COMPLETIONS.get(canonical(name).partition("+")[2], ("-", "o"))[0]


def display_name(name: str) -> str:
    key = canonical(name)
    if key in _NAMES:
        return _NAMES[key]
    base, _, completion = key.partition("+")
    if completion:
        return f"{display_name(base)} + {display_name(completion)}"
    return name.replace("_", " ")


def save_figure(fig, stem) -> list[Path]:
    """Write both formats, retaining the complete stem (including any dots)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    # Matplotlib has one dotted string style. Use the random-completion marker to
    # apply its wider dot spacing to both data lines and their legend handles.
    for line in fig.findobj(Line2D):
        if line.get_linestyle() == ":" and line.get_marker() == "x":
            line.set_dashes((1, 6))
    paths = [Path(f"{stem}.{extension}") for extension in ("pdf", "png")]
    for path in paths:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return paths
