"""Offline checks for ingestion, scoring, proportional support, and matching."""

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_dataset, read_export, unique_headers
from run_experiment import (
    DEFAULT_DATA, assemble_results, atomic_csv, atomic_json, choose_candidate,
    match_utilities, parse_args, parse_rating, parse_slate,
)


class IngestionTests(unittest.TestCase):
    def test_real_dataset_and_demographic_availability(self):
        frame, info = load_dataset(DEFAULT_DATA)
        self.assertEqual(len(frame), 956)
        self.assertEqual(int(frame.has_opinion.sum()), 927)
        self.assertFalse(frame.duplicated(["personal_id", "issue"]).any())
        self.assertEqual(info["campus_protests"]["modeled_count"], 310)
        self.assertEqual(info["right_to_assemble"]["modeled_count"], 307)
        foreign = frame.loc[frame.issue.eq("foreign_intervention")]
        self.assertTrue(foreign.gender.isna().all())
        right = frame.loc[frame.issue.eq("right_to_assemble")]
        self.assertTrue(right.political_affiliation.isna().all())
        self.assertTrue(right.political_viewpoint.notna().all())
        for term in ["What is your gender?", "What is your gender identity?", "What is your religious affiliation?", "How would you describe your ethnicity?"]:
            self.assertFalse(frame.opinion_data.str.contains(term, regex=False).any())
        self.assertEqual(frame.loc[~frame.has_opinion, "exclusion_reason"].unique().tolist(), ["no_open_ended_response"])

    def test_unique_repeated_headers(self):
        self.assertEqual(unique_headers(["", "Sentiment", "Sentiment"]),
                         ["unnamed_1", "Sentiment", "Sentiment__2"])


class RatingTests(unittest.TestCase):
    def test_expected_rating_uses_final_channel(self):
        entries = [
            {"token": "<|channel|>", "top_logprobs": []},
            {"token": "analysis", "top_logprobs": []},
            {"token": "<|message|>", "top_logprobs": []},
            {"token": "1", "top_logprobs": [{"token": "1", "logprob": 0}]},
            {"token": "<|channel|>", "top_logprobs": []},
            {"token": "final", "top_logprobs": []},
            {"token": "<|message|>", "top_logprobs": []},
            {"token": "5", "top_logprobs": [
                {"token": "5", "logprob": math.log(.6)},
                {"token": "4", "logprob": math.log(.3)},
                {"token": "7", "logprob": math.log(.1)},
            ]},
            {"token": "<|return|>", "top_logprobs": []},
        ]
        result = parse_rating("5", {"choices": [{"logprobs": {"content": entries}}]})
        self.assertAlmostEqual(result["score"], 4 + 2 / 3)
        self.assertAlmostEqual(result["valid_probability_mass"], .9)

    def test_bad_ratings_are_rejected(self):
        for value in ["0", "7", "", "analysis", "5 because it agrees"]:
            with self.assertRaises(ValueError):
                parse_rating(value, {})

    def test_slate_limit_and_format(self):
        self.assertEqual(parse_slate("- one two\n- three", 3), ["one two", "three"])
        for text in ["one two", "- one two three four", "- one\n- one"]:
            with self.assertRaises(ValueError):
                parse_slate(text, 3)


class SelectionTests(unittest.TestCase):
    def test_fractional_words_per_person(self):
        # 100 people and 50 words: a two-word statement needs four supporters.
        scores = np.ones((100, 1))
        scores[:3] = 6
        args = (["two words"], scores, list(range(100)), [], 50, 0, 5)
        self.assertIsNone(choose_candidate(*args))
        scores[3] = 6
        selected = choose_candidate(*args)
        self.assertEqual(selected[2], 4)
        self.assertEqual(len(selected[1]), 4)

    def test_matching_respects_capacity_and_maximizes_total(self):
        people = pd.DataFrame({"personal_id": ["a", "b", "c"]})
        statements = ["one", "two three"]
        scores = np.array([[6, 1], [5, 4], [1, 6]])
        pairs = pd.DataFrame([
            {"personal_id": p, "statement_index": j + 1,
             "statement": statements[j], "agreement": scores[i, j],
             "pair_utility": scores[i, j]}
            for i, p in enumerate(people.personal_id) for j in range(2)
        ])
        matched, scored, capacities = match_utilities(people, statements, scores, pairs)
        self.assertEqual(capacities, [1, 2])
        self.assertEqual(matched.utility.sum(), 16)
        self.assertEqual(int(scored.assigned.sum()), 3)
        self.assertEqual(matched.set_index("personal_id").loc["b", "statement_index"], 2)

    def test_final_join_uses_issue_and_preserves_missing_people(self):
        people = pd.DataFrame({
            "personal_id": ["same", "same", "missing"],
            "issue": ["first", "second", "second"],
            "compact_opinion": ["a", "b", ""],
            "gender": ["Female", None, None],
        })
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cells = []
            for issue, value in [("first", 5.), ("second", 2.)]:
                cell = root / issue
                atomic_json(cell / "manifest.json", {
                    "config": {"budget": 50}, "word_count": 2,
                    "statements": 1, "elapsed_seconds": 1,
                })
                atomic_csv(cell / "utilities.csv", pd.DataFrame({
                    "personal_id": ["same"], "issue": [issue], "budget": [50],
                    "utility": [value], "statement": ["a stance"],
                }))
                cells.append(cell)
            from argparse import Namespace
            args = Namespace(output_root=root, budgets=[50], method="prose", specificity_coeff=0)
            final = assemble_results(people, cells, args)
            self.assertEqual(final.utility_budget_50.iloc[:2].tolist(), [5., 2.])
            self.assertTrue(pd.isna(final.utility_budget_50.iloc[2]))
            self.assertEqual(len(pd.read_csv(root / "final_results_long.csv")), 2)


if __name__ == "__main__":
    unittest.main()
