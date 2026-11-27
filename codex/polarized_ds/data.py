"""Read Remesh exports without losing report headers or participant metadata."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import pandas as pd


MISSING = {"", "--"}
DEMOGRAPHIC_QUESTIONS = {
    "What is your gender?": "gender",
    "What is your gender identity?": "gender",
    "What is your age range?": "age_range",
    "What is your age?": "age_range",
    "Which category includes your age?": "age_range",
    "What is your political affiliation?": "political_affiliation",
    "What political party do you most identify with?": "political_affiliation",
    "What is your political viewpoints?": "political_viewpoint",
    "What is your highest level of education?": "education",
    "How would you describe where you live?": "residential_area",
    "What best describes the region you live in?": "residential_area",
    "What is your household income?": "household_income",
    "Have you ever participated in any form of public protest?": "protest_participation",
    "Have you attended or participated in a protest?": "protest_participation",
    "What is your engagement or relationship (current or past) to a college or university?": "university_relationship",
}
MULTISELECT = {
    "What is your religious affiliation? - ": "religion",
    "How would you describe your ethnicity? - ": "ethnicity",
}
DEMOGRAPHIC_FIELDS = list(dict.fromkeys(DEMOGRAPHIC_QUESTIONS.values())) + [
    "religion", "ethnicity"
]
FIRST_OPINION = {
    "campus_protests": "What are your impressions of the campus protests?",
    "foreign_intervention": "Do you believe that defending human rights globally should be a goal of American policy?",
    "right_to_assemble": "What are features or characteristics that make a protest  appropriate?",
}


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def read_export(path: Path, required: set[str]) -> tuple[list[str], list[list[str]]]:
    """The real CSV header follows a variable-length report metadata preamble."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        for row in reader:
            header = [cell.strip() for cell in row]
            if required.issubset(header):
                break
        else:
            raise ValueError(f"No table header containing {required} in {path}")
        records = []
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: malformed row width")
            records.append([cell.strip() for cell in row])
    return header, records


def unique_headers(headers: list[str]) -> list[str]:
    seen: Counter = Counter()
    result = []
    for index, header in enumerate(headers):
        name = header or f"unnamed_{index + 1}"
        seen[name] += 1
        result.append(name if seen[name] == 1 else f"{name}__{seen[name]}")
    return result


def load_issue(directory: Path) -> tuple[pd.DataFrame, dict]:
    participant_path, = directory.glob("*_participants.csv")
    verbatim_path, = directory.glob("*_verbatim_map.csv")
    issue = participant_path.name.removesuffix("_participants.csv")
    headers, rows = read_export(participant_path, {"Participant Id"})
    raw_headers = unique_headers(headers)
    id_index = headers.index("Participant Id")
    first = headers.index(FIRST_OPINION[issue])
    skip = {"Sentiment", "Categories", "Muted"}
    opinion_indices = [
        i for i in range(first, len(headers))
        if headers[i] not in skip and not headers[i].endswith("(%agree)")
    ]
    question_ids = {i: f"Q{n}" for n, i in enumerate(opinion_indices, start=1)}
    records = []
    for cells in rows:
        person = cells[id_index]
        if not person:
            raise ValueError(f"Missing participant ID in {participant_path}")
        record = {
            "personal_id": person,
            "issue": issue,
            "issue_label": directory.name,
            **{field: None for field in DEMOGRAPHIC_FIELDS},
        }
        for i, header in enumerate(headers):
            if header in DEMOGRAPHIC_QUESTIONS:
                record[DEMOGRAPHIC_QUESTIONS[header]] = (
                    cells[i] if cells[i] not in MISSING else None
                )
        for prefix, field in MULTISELECT.items():
            indices = [i for i, h in enumerate(headers) if h.startswith(prefix)]
            selected = [cells[i] for i in indices if cells[i] not in MISSING]
            record[field] = " | ".join(selected) or None
            for i in indices:
                record[f"{field}_{slug(headers[i][len(prefix):])}"] = int(
                    cells[i] not in MISSING
                )
        answers = {
            question_ids[i]: cells[i] for i in opinion_indices
            if cells[i] not in MISSING
        }
        # A yes/no participation or policy poll alone is not substantive text.
        substantive = [
            cells[i] for i in opinion_indices
            if cells[i] not in MISSING and headers[i] not in DEMOGRAPHIC_QUESTIONS
            and not (issue == "foreign_intervention" and i == first)
        ]
        record["has_opinion"] = bool(substantive)
        record["exclusion_reason"] = "" if substantive else "no_open_ended_response"
        record["number_of_responses"] = len(substantive)
        record["opinion_word_count"] = sum(len(s.split()) for s in substantive)
        record["opinion_data"] = "\n".join(
            f"{headers[i]}\nAnswer: {cells[i]}" for i in opinion_indices
            if cells[i] not in MISSING
        ) if substantive else ""
        record["compact_opinion"] = json.dumps(answers, ensure_ascii=False)
        record.update({f"raw::{h}": value for h, value in zip(raw_headers, cells)})
        records.append(record)
    frame = pd.DataFrame(records)
    if frame.personal_id.duplicated().any():
        raise ValueError(f"Duplicate participant ID in {participant_path}")
    vh, verbatims = read_export(
        verbatim_path, {"Participant ID", "Thought ID", "Thought Text"}
    )
    vi = vh.index("Participant ID")
    thought_ids = [r[vh.index("Thought ID")] for r in verbatims]
    if len(thought_ids) != len(set(thought_ids)):
        raise ValueError(f"Duplicate thought IDs in {verbatim_path}")
    unknown = {r[vi] for r in verbatims} - set(frame.personal_id)
    if unknown:
        raise ValueError(f"{len(unknown)} verbatim authors lack participant records")
    counts = Counter(r[vi] for r in verbatims)
    frame["number_of_verbatim_thoughts"] = frame.personal_id.map(counts).fillna(0).astype(int)
    metadata = {
        "issue": issue,
        "label": directory.name,
        "participant_count": len(frame),
        "modeled_count": int(frame.has_opinion.sum()),
        "verbatim_author_count": len(counts),
        "verbatim_thought_count": len(verbatims),
        "questions": {question_ids[i]: headers[i] for i in opinion_indices},
        "source_files": {
            str(p.resolve()): file_hash(p) for p in [participant_path, verbatim_path]
        },
        "raw_column_mapping": dict(zip(raw_headers, headers)),
        "demographic_mapping": {
            h: DEMOGRAPHIC_QUESTIONS[h] for h in headers if h in DEMOGRAPHIC_QUESTIONS
        },
    }
    return frame, metadata


def load_dataset(root: Path) -> tuple[pd.DataFrame, dict[str, dict]]:
    frames, metadata = [], {}
    for directory in sorted(root.iterdir()):
        if directory.is_dir() and list(directory.glob("*_participants.csv")):
            frame, info = load_issue(directory)
            frames.append(frame)
            metadata[info["issue"]] = info
    if len(frames) != 3:
        raise ValueError(f"Expected three issues in {root}, found {len(frames)}")
    return pd.concat(frames, ignore_index=True), metadata
