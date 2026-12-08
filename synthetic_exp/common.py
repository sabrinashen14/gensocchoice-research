"""Output, provenance, and ordered trial execution shared by the experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import platform
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas

REPO_ROOT = Path(__file__).resolve().parents[1]


def results_dir(experiment: str, preset: str, *, root: str = "synthetic_exp") -> Path:
    return REPO_ROOT / root / "results" / experiment / preset


def figures_dir(*, root: str = "synthetic_exp") -> Path:
    return REPO_ROOT / root / "figures"


def fresh_output_dir(out_dir, *, force: bool = False) -> Path:
    """Prepare a run directory. A manifest marks a completed run."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() or manifest.is_symlink():
        if not force:
            raise FileExistsError(f"A run already exists in {out}. Use --force to replace it.")
        for path in out.glob("*.csv"):
            if path.is_file() or path.is_symlink():
                path.unlink()
        figures = out / "figures"
        if figures.is_symlink():
            figures.unlink()
        elif figures.is_dir():
            shutil.rmtree(figures)
        manifest.unlink()
    return out


def run_trials(fn, tasks, *, workers: int = 1, chunksize: int = 1) -> list:
    """Map a single-argument trial function in input order, with a spawn pool if available."""
    if workers > 1:
        tasks = list(tasks)
        if not tasks:
            return []
        results = []
        mapped = None
        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                mapped = pool.map(fn, tasks, chunksize=chunksize)
                results.extend(mapped)
            return results
        except BrokenProcessPool:
            if results:
                raise
        except (OSError, NotImplementedError):
            if mapped is not None:  # Exceptions from a trial belong to the caller.
                raise
    return [fn(task) for task in tasks]


@contextmanager
def _output_file(path):
    """Publish a complete CSV or manifest in one rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_table(path, rows, *, columns=None) -> Path:
    """Write dict rows, preserving the first appearance of each column by default."""
    from numpy import floating

    path = Path(path)
    if columns is None:
        rows = list(rows)
        columns = dict.fromkeys(key for row in rows for key in row)
    with _output_file(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            # CSV writes None as empty and Python floats with round-trip precision.
            # Widen NumPy float16/32 values before formatting their decimal expansions.
            writer.writerow({key: value.item() if isinstance(value, floating) else value
                             for key, value in row.items()})
    return path


def read_table(path) -> pandas.DataFrame:
    import pandas as pd

    try:
        return pd.read_csv(path, encoding="utf-8", float_precision="round_trip",
                           keep_default_na=False, na_values=["", "nan", "NaN"])
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _git_commit(root):
    """Resolve detached HEAD, loose branch refs, and packed refs, including in worktrees."""
    git = root / ".git"
    try:
        if git.is_file():
            prefix, pointer = git.read_text().strip().split(": ", 1)
            if prefix != "gitdir":
                return None
            git = root / pointer
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            common = git
            if (git / "commondir").is_file():
                common = git / (git / "commondir").read_text().strip()
            loose = common / ref
            if loose.is_file():
                head = loose.read_text().strip()
            else:
                for line in (common / "packed-refs").read_text().splitlines():
                    commit, _, name = line.partition(" ")
                    if name == ref:
                        head = commit
                        break
        return head if re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", head) else None
    except (OSError, ValueError):
        return None


def _source_hashes(sources):
    root = REPO_ROOT.resolve()
    files = set()
    for source in sources:
        path = REPO_ROOT / source
        if path.is_dir():
            files.update(p for p in path.rglob("*.py") if p.is_file())
        else:
            files.add(path)
    hashes = {}
    for path in sorted(files):
        resolved = path.resolve()
        key = resolved.relative_to(root) if resolved.is_relative_to(root) else path
        with path.open("rb") as stream:
            hashes[str(key)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def _json_value(value):
    if isinstance(value, (Path, Fraction)):
        return str(value)
    if isinstance(value, range):
        return list(value)
    if hasattr(value, "tolist"):  # NumPy scalars and arrays.
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__} in a manifest")


def write_manifest(out_dir, *, experiment, preset, params, seeds, sources, started, extra=None) -> Path:
    """Record a run started at a Unix timestamp, UTC datetime, or ISO 8601 timestamp."""
    if isinstance(started, str):
        started = datetime.fromisoformat(started)
    if not isinstance(started, datetime):
        started = datetime.fromtimestamp(started, timezone.utc)
    elif started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    started = started.astimezone(timezone.utc)
    ended = datetime.now(timezone.utc)
    manifest = {
        "experiment": experiment, "preset": preset, "params": params, "seeds": seeds,
        "started_utc": started.isoformat(), "ended_utc": ended.isoformat(),
        "wall_seconds": (ended - started).total_seconds(),
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "matplotlib", "pandas")},
        "git_commit": _git_commit(REPO_ROOT), "sources": _source_hashes(sources),
    }
    if extra is not None:
        manifest["extra"] = extra
    path = Path(out_dir) / "manifest.json"
    with _output_file(path) as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, default=_json_value)
        stream.write("\n")
    return path


def experiment_cli(run, plot, *, experiment: str, root: str = "synthetic_exp",
                   description: str = "") -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--preset", choices=("quick", "paper"), default="quick")
    parser.add_argument("--out", type=Path, metavar="DIR")
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 1) - 2)))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    out = args.out or results_dir(experiment, args.preset, root=root)
    run(args.preset, out, args.workers, force=args.force)
    for path in sorted(out.glob("*.csv")):
        if path.is_file():
            print(path)
    manifest = out / "manifest.json"
    if manifest.is_file():
        print(manifest)
    if not args.no_plot:
        fig_dir = figures_dir(root=root) if args.preset == "paper" and args.out is None else None
        for path in plot(out, fig_dir):
            print(path)
    return 0
