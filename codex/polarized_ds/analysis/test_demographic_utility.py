"""Checks for demographic joins, sample quartiles, and invalid result artifacts."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_demographic_utility import analyze, percentile


class DemographicUtilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "results"
        self.output = Path(self.temporary.name) / "analysis"
        self.cell = self.root / "campus_protests" / "budget_50"
        self.cell.mkdir(parents=True)
        (self.root / "column_dictionary.json").write_text(json.dumps({
            "demographics": ["gender", "religion", "ethnicity"],
        }))
        self.participants = [
            self.person("a", "Female", "Christian | Buddhist"),
            self.person("b", "Female", "Christian"),
            self.person("c", "Male", "Buddhist"),
            self.person("d", "Male", "Christian"),
            self.person("missing_attribute", "", "Christian"),
            self.person("declined", "Prefer not to respond", "--"),
            self.person("excluded", "Female", "Christian", has_opinion="False"),
            self.person("unscored_group", "Non-binary", "Jewish", has_opinion="False"),
            # This ID also appears above; the issue must determine its demographics.
            self.person("a", "Male", "Other", issue="another_issue"),
        ]
        self.write_csv(self.root / "participants_prepared.csv", self.participants)
        self.utilities = [
            {"personal_id": person, "issue": "campus_protests", "budget": "50",
             "utility": str(value), "assigned": "True"}
            for person, value in [("a", 1), ("b", 3), ("c", 5), ("d", 6),
                                  ("missing_attribute", 2), ("declined", 1)]
        ]
        self.write_cell()

    @staticmethod
    def person(person, gender, religion, has_opinion="True", issue="campus_protests"):
        return {
            "personal_id": person, "issue": issue, "issue_label": issue,
            "has_opinion": has_opinion,
            "exclusion_reason": "no_open_ended_response" if has_opinion == "False" else "",
            "gender": gender, "religion": religion, "ethnicity": "",
        }

    @staticmethod
    def write_csv(path, rows):
        with path.open("w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def write_cell(self):
        self.write_csv(self.cell / "utilities.csv", self.utilities)
        self.manifest = {
            "status": "complete", "people": len(self.utilities), "word_count": 48,
            "config": {"budget": 50, "method": "prose", "model": "test-model",
                       "specificity_coeff": 0},
            "output_sha256": {"utilities.csv": hashlib.sha256(
                (self.cell / "utilities.csv").read_bytes()).hexdigest()},
        }
        (self.cell / "manifest.json").write_text(json.dumps(self.manifest))

    def report(self, min_group_size=2):
        paths = analyze(self.root, self.output, min_group_size=min_group_size)
        self.assertEqual(paths, [self.output / "campus_protests" / "budget_50.json"])
        return json.loads(paths[0].read_text())

    def test_quartiles_use_linear_interpolation_with_small_samples(self):
        self.assertEqual(percentile([1, 2, 3, 4], .25), 1.75)
        self.assertEqual(percentile([1, 2, 3, 4], .75), 3.25)
        self.assertEqual(percentile([6], .25), 6)
        self.assertIsNone(percentile([], .25))

    def test_join_scopes_ids_to_issue_and_keeps_excluded_counts(self):
        report = self.report()
        self.assertEqual(report["overall"]["n_participants"], 8)
        self.assertEqual(report["overall"]["n_scored"], 6)
        self.assertEqual(report["overall"]["n_excluded"], 2)
        self.assertEqual(report["overall"]["exclusion_reasons"], {"no_open_ended_response": 2})
        female = report["attributes"]["gender"]["Female"]
        self.assertEqual(female["n_participants"], 3)
        self.assertEqual(female["n_scored"], 2)
        self.assertEqual(female["mean_utility"], 2)
        self.assertEqual(female["utility_p25"], 1.5)
        self.assertEqual(female["utility_p75"], 2.5)
        unscored = report["attributes"]["gender"]["Non-binary"]
        self.assertEqual(unscored["n_excluded"], 1)
        self.assertIsNone(unscored["mean_utility"])
        self.assertIsNone(unscored["utility_p25"])
        self.assertTrue(unscored["small_group"])

    def test_multiselect_counts_memberships_without_double_counting_overall(self):
        report = self.report()
        christian = report["attributes"]["religion"]["Christian"]
        self.assertEqual(christian["n_scored"], 4)
        self.assertEqual(christian["mean_utility"], 3)
        buddhist = report["attributes"]["religion"]["Buddhist"]
        self.assertEqual(buddhist["n_scored"], 2)
        self.assertEqual(buddhist["mean_utility"], 3)
        self.assertNotIn("Christian | Buddhist", report["attributes"]["religion"])
        self.assertEqual(report["overall"]["n_scored"], 6)

    def test_missing_attributes_and_nonresponses_are_explicit(self):
        report = self.report()
        self.assertEqual(report["attributes"]["gender"]["(missing)"]["n_scored"], 1)
        self.assertEqual(report["attributes"]["ethnicity"], {})
        metadata = report["attribute_metadata"]["ethnicity"]
        self.assertEqual(metadata["status"], "unavailable_in_prepared_data")
        self.assertEqual(metadata["n_missing_demographic"], 8)
        self.assertEqual(metadata["n_scored_missing_demographic"], 6)
        self.assertIsNone(metadata["comparison"]["mean_utility_gap"])
        comparison = report["attribute_metadata"]["gender"]["comparison"]
        self.assertEqual(comparison["eligible_groups"], ["Female", "Male"])
        self.assertEqual(comparison["mean_utility_gap"], 3.5)
        self.assertEqual(comparison["lowest_mean_group"], "Female")
        # Even at n=1, explicit nonresponse groups do not enter the mean-gap comparison.
        comparison = self.report(min_group_size=1)["attribute_metadata"]["gender"]["comparison"]
        self.assertEqual(comparison["eligible_groups"], ["Female", "Male"])

    def test_small_group_threshold_changes_comparisons_without_dropping_statistics(self):
        report = self.report(min_group_size=3)
        self.assertTrue(report["attributes"]["gender"]["Female"]["small_group"])
        self.assertEqual(report["attributes"]["gender"]["Female"]["mean_utility"], 2)
        comparison = report["attribute_metadata"]["gender"]["comparison"]
        self.assertIsNone(comparison["mean_utility_gap"])

    def test_duplicate_unknown_and_missing_scored_people_are_rejected(self):
        original = list(self.utilities)
        invalid_populations = [
            original + [original[0]],
            original + [{**original[0], "personal_id": "unknown"}],
            original[1:],
            original + [{**original[0], "personal_id": "excluded"}],
        ]
        for rows in invalid_populations:
            with self.subTest(rows=len(rows)):
                self.utilities = rows
                self.write_cell()
                with self.assertRaises(ValueError):
                    analyze(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_nonfinite_out_of_range_and_wrong_cell_scores_are_rejected(self):
        original = self.utilities[0]
        for changes in [{"utility": "nan"}, {"utility": "inf"}, {"utility": "0"},
                        {"utility": "6.1"}, {"utility": ""}, {"budget": "100"},
                        {"issue": "another_issue"}, {"assigned": "False"}]:
            with self.subTest(changes=changes):
                self.utilities[0] = {**original, **changes}
                self.write_cell()
                with self.assertRaises(ValueError):
                    analyze(self.root, self.output)

    def test_tampered_utility_file_is_rejected(self):
        self.utilities[0]["utility"] = "2"
        self.write_csv(self.cell / "utilities.csv", self.utilities)
        with self.assertRaisesRegex(ValueError, "checksum"):
            analyze(self.root, self.output)

    def test_all_budgets_are_validated_before_writing(self):
        incomplete = self.root / "campus_protests" / "budget_100"
        incomplete.mkdir()
        (incomplete / "manifest.json").write_text(json.dumps({
            "status": "running", "config": {"budget": 100},
        }))
        with self.assertRaisesRegex(ValueError, "complete run"):
            analyze(self.root, self.output)
        self.assertFalse(self.output.exists())
        # An explicit completed budget remains analyzable while other cells are running.
        paths = analyze(self.root, self.output, budgets=[50])
        self.assertEqual(len(paths), 1)

    def test_reports_are_reproducible_and_record_input_checksums(self):
        report = self.report()
        target = self.output / "campus_protests" / "budget_50.json"
        original = target.read_bytes()
        self.report()
        self.assertEqual(original, target.read_bytes())
        self.assertEqual(report["source_files"]["utilities"]["sha256"],
                         self.manifest["output_sha256"]["utilities.csv"])


if __name__ == "__main__":
    unittest.main()
