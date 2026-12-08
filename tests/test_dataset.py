"""Check Pabulib conversion and the bundled data against the source tables."""

import csv
import hashlib
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from dataset.pabulib import PabulibFile, read_pb, to_instance
from dataset.selection import SELECTED, load_selected, scan_metadata, selected_path
from method.core import Instance


DATASET = Path(__file__).resolve().parents[1] / "dataset"
SELECTED_DIR = DATASET / "pabulib" / "selected"
EXPECTED = {
    # Filename suffix and SHA-256 of each original Pabulib file.
    "wysokie_okecie_2017": ("2017_Wysokie_Okecie", "6aad8442242e13f98faf2298101af6845edb74559d441a8251b99206160d57b7"),
    "ursynow_wp_2018": ("2018_Ursynow_Wysoki_Poludniowy",
                        "118aed30cc63a4619344f130eb21892e616b4aab75c801fc018e5df7966dcdc5"),
    "praga_polnoc_2017": ("2017_Praga-Polnoc", "e954d88e0b7e9457e69fac4f3c0b4b4a4c3b0ff0b530cf7c5551a4c6befa6894"),
    "praga_polnoc_2022": ("2022_Praga-Polnoc", "659e808c33d357c39cb653d2ca905ca17699f9444c03e420f77befc092f5d14c"),
    "obszar_3_2019": ("2019_Obszar_3-Marymont-Potok-Zoliborz_Dziennikarski",
                     "012f866eda20110bc061333f0dc0f509145d8eed37ef5030a954a722a4be94b0"),
    "wola_2018": ("2018_Wola", "45eb920a66fcda2a083ffb5fe351b0b39b9b0d35e90379738f9a80af6d469bf7"),
    "srodmiescie_2019": ("2019_Srodmiescie", "71d928832c04f9b360b857f8a72120b0333aae7f4a8c621570cd011250c10416"),
    "wilanow_2018": ("2018_Wilanow", "81232bd30cffbf5e7cbcee08a33a20f3828dbf3737c7c85856ab8592aae526e3"),
    "bemowo_2019": ("2019_Bemowo", "fa75f91b1880f4942b098a4a9b83aa1e2380f1c9710fae82521c1ce67c66efa6"),
    "ochota_2019": ("2019_Ochota", "950860e3f92a6e986d3018109044d131c285991c8ce339d2da7c7e229dc5f4e1"),
}

EXAMPLE = '''META
key;value
country;Poland
unit;Town
subunit;
instance;2019
num_projects;5
num_votes;4
budget;200.10
vote_type;approval
description;"Two lines;
a ""quotation"" on the second"
PROJECTS
project_id;cost;votes;name;category;target;selected
09;1.20;2;"Park; ""North""";sports, parks;families, youth;1
2;10;1;Road;parks,education;None;0
a;2.00;0;Hall;;youth,students;0
01;30;1;Pool;education;;0
10;0;;Museum;None;families;0
VOTES
voter_id;vote;age;sex;neighborhood;voting_method
v3;2,09,09;17;F;"North;East";online
v1;;0;;None;paper
v2;" 01 , 09 ";60;M;South,West;
v4;, ,;unknown;None;;online
'''

MINIMAL = """META
key;value
vote_type;approval
PROJECTS
project_id
001
x
VOTES
voter_id;vote
v1;
v2;001
"""


class TestPabulibLoader(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "example.pb"

    def parse(self, text, *, encoding="utf-8"):
        self.path.write_bytes(text.encode(encoding))
        return read_pb(self.path)

    def test_bom_quotes_newlines_and_empty_fields(self):
        pb = self.parse(EXAMPLE.replace("\n", "\r\n"), encoding="utf-8-sig")
        self.assertIsInstance(pb, PabulibFile)
        self.assertEqual(pb.path, self.path)
        self.assertEqual(pb.meta["description"], 'Two lines;\r\na "quotation" on the second')
        self.assertEqual(pb.meta["subunit"], "")
        self.assertEqual(pb.meta["num_votes"], "4")
        self.assertEqual([row["project_id"] for row in pb.projects], ["09", "2", "a", "01", "10"])
        self.assertEqual(pb.projects[0]["name"], 'Park; "North"')
        self.assertEqual(pb.projects[0]["category"], "sports, parks")
        self.assertEqual([row["vote"] for row in pb.votes], ["2,09,09", "", " 01 , 09 ", ", ,"])
        self.assertEqual(pb.votes[1]["sex"], "")

    def test_ballots_attributes_and_source_metadata(self):
        for field in ("target", "beneficiaries"):
            with self.subTest(field=field):
                instance = to_instance(self.parse(EXAMPLE.replace(";target;", f";{field};")))
                self.assertEqual(instance.candidate_names, ("09", "2", "a", "01", "10"))
                self.assertEqual(instance.approvals, ({0, 1}, set(), {0, 3}, set()))
                self.assertEqual(instance.voter_attributes, {
                    "sex": ("F", None, "M", None), "age_group": ("0-17", None, "60+", None),
                    "neighborhood": ("North;East", None, "South,West", None),
                    "voting_method": ("online", "paper", None, "online"),
                })
                self.assertEqual(instance.candidate_attributes, {
                    "selected": (True, False, False, False, False),
                    "primary_category": ("sports", "parks", None, "education", None),
                    "category:sports": (True, False, False, False, False),
                    "category:parks": (True, True, False, False, False),
                    "category:education": (False, True, False, True, False),
                    "beneficiaries:families": (True, False, False, False, True),
                    "beneficiaries:youth": (True, False, True, False, False),
                    "beneficiaries:students": (False, False, True, False, False),
                })
                expected = {
                    "source_file": "example.pb", "country": "Poland", "unit": "Town", "subunit": None,
                    "instance": "2019", "year": "2019", "num_projects": 5, "num_votes": 4,
                    "budget": "200.10", "project_costs": ("1.20", "10", "2.00", "30", "0"),
                    "official_votes": (2, 1, 0, 1, None), "empty_ballots": 2,
                }
                self.assertEqual({key: instance.meta[key] for key in expected}, expected)

    def test_committee_sizes(self):
        pb = self.parse(EXAMPLE)
        self.assertEqual(to_instance(pb).k, 2)
        self.assertEqual(to_instance(pb, k="half").k, 2)
        self.assertEqual(to_instance(pb, k="selected").k, 1)
        self.assertEqual(to_instance(pb, k=4).k, 4)
        for k in (0, 6, "3", "other", 1.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                to_instance(pb, k=k)
        single = self.parse(MINIMAL.replace("001\nx\n", "001\n"))
        for k in ("half", "selected"):
            with self.subTest(single_project=k), self.assertRaises(ValueError):
                to_instance(single, k=k)
        self.assertEqual(to_instance(single, k=1).k, 1)

    def test_age_boundaries_and_invalid_ages(self):
        ages = ("", "0", "-4", "unknown", "NaN", "1", "17", "17.5", "18", "29", "30", "44",
                "45", "59", "60", "101")
        header = MINIMAL.split("voter_id;vote")[0] + "voter_id;vote;age\n"
        rows = "".join(f"{i};x;{age}\n" for i, age in enumerate(ages))
        groups = to_instance(self.parse(header + rows)).voter_attributes["age_group"]
        self.assertEqual(groups, (None,) * 5 + ("0-17",) * 3 + ("18-29",) * 2 + ("30-44",) * 2
                         + ("45-59",) * 2 + ("60+",) * 2)

    def test_missing_optional_columns(self):
        instance = to_instance(self.parse(MINIMAL))
        self.assertEqual(instance.approvals, (set(), {0}))
        self.assertEqual(instance.voter_attributes, {"sex": (None, None), "age_group": (None, None)})
        self.assertEqual(instance.candidate_attributes, {"selected": (False, False), "primary_category": (None, None)})
        self.assertEqual(instance.meta["project_costs"], (None, None))
        self.assertEqual(instance.meta["official_votes"], (None, None))
        self.assertEqual((instance.meta["num_projects"], instance.meta["num_votes"]), (2, 2))

    def test_nonapproval_and_invalid_references(self):
        pb = self.parse(MINIMAL.replace("approval", "ordinal"))
        self.assertEqual(pb.meta["vote_type"], "ordinal")
        with self.assertRaisesRegex(ValueError, "approval"):
            to_instance(pb)
        with self.assertRaisesRegex(ValueError, "v2.*unknown project.*01"):
            to_instance(self.parse(MINIMAL.replace("v2;001", "v2;001,01")))
        with self.assertRaisesRegex(ValueError, "project IDs"):
            to_instance(self.parse(MINIMAL.replace("001\nx\n", "001\n001\n")))

    def test_discrepant_reported_counts_remain_visible(self):
        text = EXAMPLE.replace("num_votes;4", "num_votes;6").replace("09;1.20;2;", "09;1.20;9;")
        instance = to_instance(self.parse(text))
        self.assertEqual((instance.n, instance.meta["num_votes"]), (4, 6))
        self.assertEqual((instance.approval_scores[0], instance.meta["official_votes"][0]), (2, 9))

    def test_incomplete_sections_and_rows(self):
        for text in (MINIMAL.split("VOTES")[0], MINIMAL.replace("v2;001", "v2;001;extra")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)


def source_tables(path):
    """A separate positional reader for the three tables in the bundled files."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.reader(source, delimiter=";"))
    projects_at = rows.index(["PROJECTS"])
    votes_at = rows.index(["VOTES"])
    projects = [dict(zip(rows[projects_at + 1], row)) for row in rows[projects_at + 2:votes_at]]
    votes = [dict(zip(rows[votes_at + 1], row)) for row in rows[votes_at + 2:]]
    return dict(rows[2:projects_at]), projects, votes


class TestSelectedData(unittest.TestCase):
    def test_catalog_and_bundled_files(self):
        self.assertEqual(list(SELECTED), list(EXPECTED))
        files = {f"Poland_Warszawa_{suffix}.pb" for suffix, _ in EXPECTED.values()}
        self.assertEqual({path.name for path in SELECTED_DIR.glob("*.pb")}, files)
        for key, (suffix, digest) in EXPECTED.items():
            with self.subTest(key=key):
                filename = f"Poland_Warszawa_{suffix}.pb"
                self.assertEqual(selected_path(key), SELECTED_DIR / filename)
                self.assertEqual(SELECTED[key]["file"], filename)
                self.assertEqual(len(SELECTED[key]["reason"].strip().splitlines()), 1)
                self.assertEqual(hashlib.sha256(selected_path(key).read_bytes()).hexdigest(), digest)

    def test_counts_ballot_order_and_official_scores(self):
        for key in EXPECTED:
            with self.subTest(key=key):
                path = selected_path(key)
                meta, projects, votes = source_tables(path)
                pb = read_pb(path)
                declared = int(meta["num_projects"]), int(meta["num_votes"])
                self.assertEqual((len(pb.projects), len(pb.votes)), declared)
                instance = load_selected(key)
                self.assertIsInstance(instance, Instance)
                self.assertEqual((instance.m, instance.n, instance.k), (len(projects), len(votes), len(projects) // 2))
                names = tuple(row["project_id"] for row in projects)
                self.assertEqual(instance.candidate_names, names)
                for ballot, row in zip(instance.approvals, votes, strict=True):
                    self.assertEqual({names[c] for c in ballot}, set(filter(None, row["vote"].split(","))))
                scores = Counter(c for ballot in instance.approvals for c in ballot)
                official = tuple(int(row["votes"]) for row in projects)
                differences = {names[c]: (scores[c], count) for c, count in enumerate(official) if scores[c] != count}
                self.assertFalse(differences, f"{path.name} project ID -> (ballot count, official): {differences}")
                self.assertEqual(instance.meta["official_votes"], official)
                funded = sum(row["selected"] == "1" for row in projects)
                self.assertEqual(load_selected(key, k="selected").k, funded)

    def test_selected_csv_matches_source_rows(self):
        with (DATASET / "selected.csv").open(encoding="utf-8", newline="") as source:
            records = list(csv.DictReader(source))
        self.assertEqual([row["key"] for row in records], list(EXPECTED))
        for record in records:
            key = record["key"]
            with self.subTest(key=key):
                path = selected_path(key)
                _, projects, votes = source_tables(path)
                ballots = [frozenset(filter(None, row["vote"].split(","))) for row in votes]
                expected = {
                    "key": key, "file": path.name, "m": len(projects), "n": len(votes), "k": len(projects) // 2,
                    "num_selected": sum(int(row["selected"]) for row in projects),
                    "distinct_ballots": len(set(ballots)), "mean_ballot_size": sum(map(len, ballots)) / len(votes),
                    "empty_ballots": ballots.count(frozenset()),
                }
                ages = [int(row["age"]) if row["age"].isdigit() else 0 for row in votes]
                columns = {
                    "sex": [row.get("sex") for row in votes],
                    "age_group": [sum(age >= bound for bound in (18, 30, 45, 60)) if age else None for age in ages],
                    "neighborhood": [row.get("neighborhood") for row in votes],
                    "primary_category": [row["category"].split(",")[0] for row in projects],
                }
                for field, values in columns.items():
                    known = [value for value in values if value not in (None, "", "None")]
                    expected[f"{field}_distinct"] = len(set(known))
                    expected[f"{field}_missing_share"] = (len(values) - len(known)) / len(values)
                self.assertEqual(set(record), set(expected))
                for field, value in expected.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(float(record[field]), value, places=12, msg=field)
                    else:
                        self.assertEqual(record[field], str(value), field)

    def test_scan_metadata_stops_at_vote_header(self):
        real_open = Path.open

        @contextmanager
        def guarded_open(path, *args, **kwargs):
            def lines(stream):
                for line in stream:
                    yield line
                    if line.rstrip("\r\n") == "VOTES":
                        yield next(stream)
                        raise AssertionError(f"Metadata scan attempted to read ballots from {path.name}")

            with real_open(path, *args, **kwargs) as stream:
                yield lines(stream)

        with patch.object(Path, "open", guarded_open):
            inventory = scan_metadata(SELECTED_DIR)
        self.assertEqual([row["file"] for row in inventory], sorted(selected_path(key).name for key in EXPECTED))
        for record in inventory:
            with self.subTest(file=record["file"]):
                meta, projects, votes = source_tables(SELECTED_DIR / record["file"])
                expected = {field: meta[field] for field in ("country", "unit", "subunit", "vote_type")}
                expected.update(file=record["file"], year=meta["instance"], num_projects=len(projects),
                                num_votes=len(votes))
                expected.update({f"has_{field}": field in votes[0] for field in ("age", "sex", "neighborhood")})
                project_fields = ("category", "target", "beneficiaries")
                expected.update({f"has_{field}": field in projects[0] for field in project_fields})
                self.assertEqual(record, expected)


if __name__ == "__main__":
    unittest.main()
