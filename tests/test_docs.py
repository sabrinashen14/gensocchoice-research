"""Verify the README example, links, references and figures, the registry tables and the optional e12 table."""
from contextlib import redirect_stdout
import csv
from io import StringIO
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from method.core import AXIOMS, OBJECTIVES, load_all, rule_table
from scripts.make_paper_figures import FIGURES, draw
from scripts.make_tables import refresh_readme, write_tables

ROOT = Path(__file__).resolve().parents[1]
QUICK_START = '''from method.api import solve
from method.core import Instance, constraint, get_axiom, get_rule, load_all
from method.optimize.price import price

load_all()
ballots = [(0, 1, 2)] * 4 + [(3,)] * 2
election = Instance(ballots, num_candidates=4, k=3)
winners = get_rule("av")(election)
verdict = get_axiom("jr")(election, winners)
cost = price(election, "sw", (constraint("jr"),))
represented = solve(election, satisfy=("jr",), maximize="sw")
print(winners, verdict.satisfied, cost, represented)'''
PAGES = ("README.md", "docs/library.md")  # hand-written pages whose links are checked


def _anchors(markdown):
    """Explicit `<a id>` anchors and GitHub's slugs of the headings outside code blocks."""
    prose = re.sub(r"^```.*?^```", "", markdown, flags=re.DOTALL | re.MULTILINE)
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', prose))
    for heading in re.findall(r"^#{1,6} (.+)$", prose, flags=re.MULTILINE):
        anchors.add(re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-"))
    return anchors


class DocumentationTests(unittest.TestCase):
    def test_quick_start(self):
        markdown = (ROOT / "README.md").read_text(encoding="utf-8")
        example = markdown.split("## Quick start\n", 1)[1].split("```python\n", 1)[1].split("\n```", 1)[0]
        self.assertEqual(example, QUICK_START)
        output = StringIO()
        with redirect_stdout(output):
            exec(example, {})
        # AV gets 12 approvals. The two singleton ballots require candidate 3,
        # leaving at most two four-approval winners and 10 approvals under JR.
        self.assertEqual(output.getvalue().strip(), "(0, 1, 2) False 1.2 (0, 1, 3)")

    def test_experiment_index_and_links(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        index = readme.split("<!-- BEGIN EXPERIMENT TABLE -->", 1)[1].split("<!-- END EXPERIMENT TABLE -->", 1)[0]
        packages = [ROOT / "synthetic_exp", ROOT / "dataset"]
        modules = [p for pkg in packages for p in (pkg / "experiments").glob("*.py")
                   if re.fullmatch(r"[er]\d+_.+\.py", p.name)]
        figures = [p for pkg in packages for p in (pkg / "figures").glob("*.pdf") if p.is_file()]
        linked_modules, linked_figures = [], []
        for line in index.splitlines():
            if not re.match(r"^\| [er]\d+ \|", line):
                continue
            experiment, module, _, _, cell = line.strip("| ").split(" | ")
            module_path = ROOT / re.search(r"\]\(([^)]+)\)", module).group(1)
            self.assertEqual(module_path.stem.partition("_")[0], experiment)
            linked_modules.append(module_path)
            for target in re.findall(r"\]\(([^)]+)\)", cell):
                pdf = ROOT / target
                self.assertEqual(pdf.stem.partition("_")[0], experiment)
                self.assertEqual(pdf.parent, module_path.parents[1] / "figures")
                linked_figures.append(pdf)
        self.assertCountEqual(linked_modules, modules)
        self.assertCountEqual(linked_figures, figures)

    def test_links(self):
        """Local targets exist, anchors resolve on the same page, and external links use https."""
        for page in PAGES:
            source = ROOT / page
            markdown = source.read_text(encoding="utf-8")
            anchors = _anchors(markdown)
            targets = re.findall(r"\]\(([^)]+)\)", markdown)
            self.assertTrue(targets, page)
            for target in targets:
                with self.subTest(page=page, target=target):
                    if target.startswith("#"):
                        self.assertIn(target[1:], anchors)
                    elif "://" in target:
                        self.assertTrue(target.startswith("https://"))
                    else:
                        self.assertTrue((source.parent / target).exists())

    def test_references_are_numbered_consistently(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        entries = re.findall(r'^(\d+)\. <a id="(ref-[^"]+)"></a>', readme, flags=re.MULTILINE)
        self.assertEqual([int(number) for number, _ in entries], list(range(1, len(entries) + 1)))
        numbers = {key: int(number) for number, key in entries}
        self.assertEqual(len(numbers), len(entries))
        cited = re.findall(r"\[\[(\d+)\]\]\(#(ref-[^)]+)\)", readme)
        for number, key in cited:
            self.assertEqual(numbers.get(key), int(number), key)
        # Every listed reference is cited, and nothing else on the page looks like a citation.
        self.assertEqual({key for _, key in cited}, set(numbers))
        self.assertEqual(len(cited), len(re.findall(r"\[\[\d+\]\]", readme)))

    def test_paper_figures(self):
        """The figures shown in the README are committed and can be redrawn from the summaries."""
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        names = {f"{stem}.{suffix}" for stem in FIGURES for suffix in ("pdf", "png")}
        for stem in FIGURES:
            self.assertEqual(readme.count(f"](docs/figures/{stem}.png)"), 1, stem)
        self.assertEqual({p.name for p in (ROOT / "docs/figures").iterdir() if not p.name.startswith(".")}, names)
        with TemporaryDirectory() as temp:
            paths = draw(Path(temp))
            self.assertEqual({p.name for p in paths}, names)
            for path in paths:
                self.assertGreater(path.stat().st_size, 10_000, path.name)

    def test_readme_refresh_is_scoped_and_repeatable(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "synthetic_exp/figures"
            folder.mkdir(parents=True)
            (folder / "e02_first.pdf").touch()
            (folder / "e02_new_plot.pdf").touch()
            (folder / "e02_preview.png").touch()
            readme = root / "README.md"
            prefix = "Keep this paragraph.\r\n<!-- BEGIN EXPERIMENT TABLE -->\r\n"
            cells = "| e02 | Module | The author's question? | 4.1 | "
            suffix = "\r\n<!-- END EXPERIMENT TABLE -->\r\nKeep the ending."
            stale = ("[Original label](synthetic_exp/figures/e02_first.pdf) · "
                     "[Removed](synthetic_exp/figures/e02_removed.pdf)")
            readme.write_bytes((prefix + cells + stale + " |" + suffix).encode())
            refresh_readme(root)
            first = readme.read_bytes()
            self.assertTrue(first.startswith((prefix + cells).encode()))
            self.assertTrue(first.endswith((" |" + suffix).encode()))
            self.assertIn(b"[Original label]", first)
            self.assertNotIn(b"Removed", first)
            def check_index():
                expected = sorted(p.relative_to(root).as_posix() for p in folder.glob("*.pdf"))
                self.assertEqual(re.findall(r"\]\(([^)]+)\)", readme.read_text()), expected)
                snapshot = readme.read_bytes()
                refresh_readme(root)
                self.assertEqual(readme.read_bytes(), snapshot)

            check_index()
            (folder / "e02_first.pdf").unlink()
            refresh_readme(root)
            check_index()

    def test_registry_tables(self):
        load_all()
        with TemporaryDirectory() as temp:
            out = Path(temp)
            subprocess.run([sys.executable, str(ROOT / "scripts/make_tables.py"), "--out-dir", str(out)],
                           cwd=ROOT, check=True, capture_output=True, text=True)
            first = {f.name: f.read_bytes() for f in out.iterdir()}
            write_tables(out)
            self.assertEqual(first, {f.name: f.read_bytes() for f in out.iterdir()})
            for name, content in first.items():
                self.assertEqual(content, (ROOT / "docs" / name).read_bytes(), name)
                if name.endswith(".tex"):
                    for required in (b"\\begin{tabular}", b"\\toprule", b"\\midrule",
                                     b"\\bottomrule", b"\\end{tabular}"):
                        self.assertIn(required, content)
            for kind, names in (("rules", [r["rule"] for r in rule_table()]),
                                ("axioms", [*AXIOMS, *OBJECTIVES])):
                md = (out / f"{kind}.md").read_text()
                tex = (out / f"{kind}.tex").read_text()
                for name in names:
                    self.assertEqual(md.count(f"| `{name}` |"), 1, name)
                    self.assertEqual(tex.count(r"\texttt{" + name.replace("_", r"\_") + "}"), 1, name)
            # The README links the generated tables instead of embedding a copy of them.
            readme = (ROOT / "README.md").read_text(encoding="utf-8")
            for name in first:
                if name.endswith(".md"):
                    self.assertIn(f"](docs/{name})", readme, name)

    def test_optional_guarantee_matrices(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "docs"
            summary = Path(temp) / "summary.csv"
            write_tables(out, summary)
            self.assertFalse((out / "guarantees.md").exists())
            self.assertFalse((out / "guarantees.tex").exists())
            with summary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("model", "rule", "metric", "axiom", "status",
                                                            "count", "satisfied_count", "guaranteed"))
                writer.writeheader()
                for model, other_hits in (("pooled", 7), ("party_list", 5), ("party_list_cohesive", 4)):
                    for axiom in ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr"):
                        hits = 10 if axiom == "jr" else other_hits
                        writer.writerow(dict(model=model, rule="cc", metric="satisfied", axiom=axiom,
                                             status="ok", count=10, satisfied_count=hits, guaranteed=axiom == "jr"))
            write_tables(out, summary)
            md = (out / "guarantees.md").read_text()
            tex = (out / "guarantees.tex").read_text()
            rows = [line.strip("| ").split(" | ") for line in md.splitlines() if line.startswith("| `cc`")]
            self.assertEqual(rows, [["`cc`", "✓ 100%"] + [p] * 6 for p in ("70%", "40%")])
            self.assertEqual(tex.count(r"\begin{tabular}"), 2)
            for title in ("Four models pooled", "Cohesive party lists"):
                self.assertIn(title, md)
                self.assertIn(title, tex)
            for p in (r"70\%", r"40\%"):
                self.assertEqual(tex.count(p), 6)


if __name__ == "__main__":
    unittest.main()
