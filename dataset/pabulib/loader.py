"""Read Pabulib's semicolon-separated tables and convert approval elections."""

from __future__ import annotations

import csv
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path

from method.core import Instance


@dataclass
class PabulibFile:
    """Source fields as strings, with projects and votes in file order."""

    meta: dict[str, str]
    projects: list[dict[str, str]]
    votes: list[dict[str, str]]
    path: Path


def _until(rows, marker, path):
    for row in rows:
        if row == [marker]:
            return
        yield row
    raise ValueError(f"{path}: missing {marker} section")


def _header(rows, section, path):
    fields = next(rows, [])
    if not fields or not all(fields) or len(set(fields)) != len(fields):
        raise ValueError(f"{path}: missing or invalid {section} header")
    return fields


def _read_tables(path, *, include_votes):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = (row for row in csv.reader(source, delimiter=";") if row)
        if next(rows, None) != ["META"] or next(rows, None) != ["key", "value"]:
            raise ValueError(f"{path}: expected META followed by key;value")
        meta = dict(_until(rows, "PROJECTS", path))
        project_fields = _header(rows, "PROJECTS", path)
        projects = [dict(zip(project_fields, row, strict=True)) for row in _until(rows, "VOTES", path)]
        vote_fields = _header(rows, "VOTES", path)
        votes = [dict(zip(vote_fields, row, strict=True)) for row in rows] if include_votes else []
    return PabulibFile(meta, projects, votes, path), project_fields, vote_fields


def read_pb(path: str | Path) -> PabulibFile:
    """Read META, PROJECTS and VOTES, preserving quoted text and empty fields."""
    pb, _, _ = _read_tables(Path(path), include_votes=True)
    return pb


def _text(value):
    value = value.strip() if value is not None else ""
    return value if value and value.casefold() != "none" else None


def _count(value, default=None):
    value = _text(value)
    return int(value) if value is not None else default


def _election_metadata(pb, *, observed_votes=None):
    meta = pb.meta
    return {
        "country": _text(meta.get("country")),
        "unit": _text(meta.get("unit")),
        "subunit": _text(meta.get("subunit")),
        "year": _text(meta.get("year")) or _text(meta.get("instance")),
        "vote_type": _text(meta.get("vote_type")),
        "num_projects": _count(meta.get("num_projects"), len(pb.projects)),
        "num_votes": _count(meta.get("num_votes"), observed_votes),
    }


def _metadata_record(path):
    pb, project_fields, vote_fields = _read_tables(path, include_votes=False)
    record = {"file": path.name, **_election_metadata(pb)}
    for field in ("age", "sex", "neighborhood"):
        record[f"has_{field}"] = field in vote_fields
    for field in ("category", "target", "beneficiaries"):
        record[f"has_{field}"] = field in project_fields
    return record


def _age_group(raw):
    try:
        age = Decimal(raw)
    except InvalidOperation:
        return None
    if not age.is_finite() or age <= 0:
        return None
    labels = ("0-17", "18-29", "30-44", "45-59", "60+")
    return labels[bisect_right((18, 30, 45, 60), age)]


def _voter_attributes(votes):
    attributes = {
        "sex": tuple(_text(row.get("sex")) for row in votes),
        "age_group": tuple(_age_group(row.get("age", "")) for row in votes),
    }
    for field in ("neighborhood", "voting_method"):
        if votes and field in votes[0]:
            attributes[field] = tuple(_text(row[field]) for row in votes)
    return attributes


def _is_selected(value):
    flag = (_text(value) or "0").casefold()
    if flag in ("0", "false", "no"):
        return False
    if flag in ("1", "true", "yes"):
        return True
    raise ValueError(f"invalid selected flag {value!r}")


def _labels(value):
    return tuple(label for token in value.split(",") if (label := _text(token)) is not None)


def _candidate_attributes(projects):
    categories = [_labels(row.get("category", "")) for row in projects]
    beneficiaries = [_labels(row.get("beneficiaries", row.get("target", ""))) for row in projects]
    attributes = {
        "selected": tuple(_is_selected(row.get("selected")) for row in projects),
        "primary_category": tuple(labels[0] if labels else None for labels in categories),
    }
    for prefix, groups in (("category", categories), ("beneficiaries", beneficiaries)):
        for label in sorted({label for labels in groups for label in labels}):
            attributes[f"{prefix}:{label}"] = tuple(label in labels for labels in groups)
    return attributes


def to_instance(pb: PabulibFile, *, k: str | int = "half") -> Instance:
    """Treat projects as unit-cost candidates and retain each approval voter."""
    if pb.meta.get("vote_type", "").strip().casefold() != "approval":
        raise ValueError(f"{pb.path}: conversion requires vote_type approval")
    names = tuple(row["project_id"].strip() for row in pb.projects)
    indices = {project: i for i, project in enumerate(names)}
    if "" in indices or len(indices) != len(names):
        raise ValueError(f"{pb.path}: project IDs must be nonempty and unique")

    ballots = []
    for row in pb.votes:
        ids = (token.strip() for token in row["vote"].split(","))
        try:
            ballots.append(tuple(indices[project] for project in ids if project))
        except KeyError as exc:
            raise ValueError(f"{pb.path}: voter {row.get('voter_id', '')!r} lists unknown project {exc}") from exc

    candidate_attributes = _candidate_attributes(pb.projects)
    if k == "half":
        k = len(names) // 2
    elif k == "selected":
        k = sum(candidate_attributes["selected"])
    elif isinstance(k, bool) or not isinstance(k, Integral):
        raise ValueError("k must be 'half', 'selected' or an integer")

    meta = {**pb.meta, **_election_metadata(pb, observed_votes=len(ballots))}
    meta.update(
        source_file=Path(pb.path).name,
        instance=_text(pb.meta.get("instance")) or meta["year"],
        budget=_text(pb.meta.get("budget")),
        project_costs=tuple(_text(row.get("cost")) for row in pb.projects),
        official_votes=tuple(_count(row.get("votes")) for row in pb.projects),
        empty_ballots=sum(not ballot for ballot in ballots),
    )
    # Instance freezes each ballot, counting repeated project IDs only once.
    return Instance(
        approvals=tuple(ballots), num_candidates=len(names), k=k,
        voter_attributes=_voter_attributes(pb.votes), candidate_attributes=candidate_attributes,
        candidate_names=names, meta=meta,
    )
