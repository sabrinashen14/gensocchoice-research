"""Generate registry and e12 tables, or refresh the README's experiment figures."""
import argparse
import csv
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Allow direct execution from scripts/.

from method.core import AXIOMS, OBJECTIVES, load_all, rule_table


_GOALS = {
    "excellence": "Excellence", "diversity-voters": "Voter diversity",
    "diversity-candidates": "Candidate diversity", "proportionality-endogenous": "Endogenous proportionality",
    "proportionality-exogenous": "Exogenous proportionality", "tradeoff": "Tradeoff", "baseline": "Baseline",
}
_AXIS = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")
_SUMMARY = ROOT / "synthetic_exp/results/e12/paper/summary.csv"
_INDEX_START = "<!-- BEGIN EXPERIMENT TABLE -->"
_INDEX_END = "<!-- END EXPERIMENT TABLE -->"
_TEX = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    # Use the AMS check mark even with the draft's preamble (no amssymb macro).
    "✓": r'{\usefont{U}{msa}{m}{n}\symbol{"58}}', "—": "---",
})


def _markdown(header, rows):
    def line(cells):
        return "| " + " | ".join(s.replace("|", r"\|") for s in cells) + " |"

    return "\n".join([line(header), line(["---"] * len(header)),
                      *(line([f"`{name}`", *rest]) for name, *rest in rows)]) + "\n"


def _tabular(header, rows, widths, note="", heading="", description=""):
    """Wrap long metadata at the enclosing line width, using booktabs rules."""
    colsep = r"@{\hspace{.01\linewidth}}"
    spec = colsep.join(r"p{" + width + r"\linewidth}" for width in widths)

    def line(cells, header=False):
        output = []
        for j, cell in enumerate(cells):
            text = cell.translate(_TEX)
            if header:
                text = r"\textbf{" + text + "}"
            elif j == 0:
                text = r"\texttt{" + text + "}"
            output.append(r"\raggedright " + text)
        return " & ".join(output) + r" \tabularnewline"

    def full_row(text, column="@{}l@{}"):
        return rf"\multicolumn{{{len(header)}}}{{{column}}}{{{text}}} \tabularnewline"

    lines = [r"{\footnotesize", r"\begin{tabular}{@{}" + spec + "@{}}", r"\toprule"]
    if heading:
        lines += [full_row(r"\textbf{" + heading.translate(_TEX) + "}"),
                  full_row(description.translate(_TEX), r"@{}p{\linewidth}@{}"), r"\midrule"]
    lines += [line(header, True), r"\midrule", *(line(row) for row in rows)]
    if note:
        lines += [r"\midrule", full_row(note.translate(_TEX))]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}}"]) + "\n"


def _tables(header, rows, widths, note=""):
    return _markdown(header, rows), _tabular(header, rows, widths, note)


def _guarantees(summary):
    regimes = {
        "pooled": ("Four models pooled", 9, "Impartial culture, 2D Euclidean, an equal-weight party list "
                   "with 10% noise, and resampling."),
        "party_list_cohesive": ("Cohesive party lists", 12, "Each party has four candidates. Voter party "
                                "probabilities are 0.5, 0.3 and 0.2, with 2% approval-entry noise."),
    }
    matrices = {}
    instances = {}
    with Path(summary).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            model = row["model"]
            if model not in regimes or row["metric"] != "satisfied":
                continue
            matrix = matrices.setdefault(model, {})
            instances[model] = int(row.get("instances") or row["count"])
            cell = "—"
            if row["status"] == "ok" and int(row["count"]):
                percent = 100 * int(row["satisfied_count"]) / int(row["count"])
                cell = f"{percent:.1f}".removesuffix(".0") + "%"
            if row["guaranteed"] == "True":
                cell = "✓ " + cell
            matrix.setdefault(row["rule"], {})[row["axiom"]] = cell
    header = ["Rule", *(a.upper() for a in _AXIS)]
    widths = [".195", *([".105"] * 7)]
    note = "✓ denotes a registered guarantee. GCR + AV inherits the GCR guarantees."
    md = ["Each cell gives the percentage of decided elections satisfying the axiom. " + note]
    tex = []
    for model, (label, candidates, description) in regimes.items():
        if model in matrices:
            heading = f"{label} ({instances[model]:,} elections, {candidates} candidates)"
            rows = [[rule, *(cells[a] for a in _AXIS)] for rule, cells in matrices[model].items()]
            md.extend(["## " + heading, description, _markdown(header, rows).rstrip()])
            tex.append(_tabular(header, rows, widths, note=note, heading=heading, description=description))
    return "\n\n".join(md) + "\n", "\n\\par\\medskip\\noindent\n".join(tex)


def write_tables(out_dir=ROOT / "docs", summary=_SUMMARY):
    """Write registry tables and the guarantee matrices available in the paper summary."""
    load_all()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [[r["rule"], _GOALS[r["goal"]], "Partial" if r["partial"] else "Full",
             ", ".join(a.upper() for a in r["guarantees"]) or "—", r["complexity"] or "—",
             r["reference"] or "—"] for r in rule_table()]
    rules = _tables(["Rule", "Goal", "Size", "Guarantees", "Complexity", "Reference"], rows,
                    [".16", ".147", ".058", ".155", ".16", ".27"])
    axioms = _tables(["Axiom", "Goal", "Verification", "Reference"],
                     [[a.name, _GOALS[a.goal], a.verification or "—", a.reference or "—"]
                      for _, a in sorted(AXIOMS.items())], [".10", ".19", ".25", ".43"])
    objectives = _tables(["Objective", "Goal", "Score"],
                         [[o.name, _GOALS[o.goal], (o.fn.__doc__ or "—").strip().splitlines()[0]]
                          for _, o in sorted(OBJECTIVES.items())], [".15", ".25", ".58"])
    tables = {
        "rules": rules,
        "axioms": ("## Axioms\n\n" + axioms[0] + "\n## Objectives\n\n" + objectives[0],
                   axioms[1] + "\n\\par\\medskip\\noindent\n" + objectives[1]),
    }
    if Path(summary).is_file():
        tables["guarantees"] = _guarantees(summary)
    files = []
    for name, formats in tables.items():
        for suffix, content in zip(("md", "tex"), formats):
            path = out / f"{name}.{suffix}"
            path.write_text(content, encoding="utf-8")
            files.append(path)
    return files


def refresh_readme(root=ROOT) -> Path:
    """Refresh the figure cells in the marked experiment table using the on-disk PDFs."""
    root = Path(root)
    readme = root / "README.md"
    original = readme.read_bytes().decode("utf-8")
    if original.count(_INDEX_START) != 1 or original.count(_INDEX_END) != 1:
        raise ValueError("The README needs one marked experiment table.")
    before, rest = original.split(_INDEX_START)
    table, after = rest.split(_INDEX_END)
    figures = {}
    for package in ("synthetic_exp", "dataset"):
        for pdf in sorted((root / package / "figures").glob("*.pdf")):
            if pdf.is_file():
                experiment = pdf.stem.partition("_")[0]
                figures.setdefault(experiment, []).append(pdf.relative_to(root))

    def update_row(match):
        prefix, experiment, old_figures = match.groups()
        labels = {path: label for label, path in re.findall(r"\[([^]]+)\]\(([^)]+)\)", old_figures)}
        links = []
        for pdf in figures.pop(experiment, []):
            path = pdf.as_posix()
            label = labels.get(path) or pdf.stem.partition("_")[2].replace("_", " ").capitalize()
            links.append(f"[{label}]({path})")
        return prefix + (" · ".join(links) or "—") + " |"

    # Preserve the curated module, question and section of each row.
    updated = re.sub(r"^(\| ([er]\d+) \|[^\r\n]*\| )([^|\r\n]*) \|(?=\r?$)",
                     update_row, table, flags=re.MULTILINE)
    if figures:
        paths = [str(p) for group in figures.values() for p in group]
        raise ValueError("No experiment row for " + ", ".join(paths))
    if updated != table:
        with TemporaryDirectory(dir=readme.parent) as staging:
            replacement = Path(staging) / readme.name
            replacement.write_bytes((before + _INDEX_START + updated + _INDEX_END + after).encode("utf-8"))
            replacement.chmod(readme.stat().st_mode)
            replacement.replace(readme)
    return readme


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    mode.add_argument("--readme", action="store_true", help="Refresh only the README experiment figure links.")
    args = parser.parse_args()
    paths = [refresh_readme()] if args.readme else write_tables(args.out_dir)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
