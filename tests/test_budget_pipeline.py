import concurrent.futures
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from tenacity import RetryError


REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "codex/code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import budget_bias_analysis as bias
import budget_quantile_bias_analysis as quantile_analysis
import budget_pooled_quantile_bias_analysis as pooled_quantile_analysis
import budget_sensitivity_pipeline as pipeline
import budget_specificity_analysis as specificity_analysis
import budget_specificity_pipeline as specificity_pipeline
import summarize_and_score
from batch_all_topics import TopicSpec, sha256_file


class FakeAgreementAgent:
    prompt_type = "agreement_v1"

    def __init__(self):
        self.calls = 0

    def get_id(self):
        return "r1"

    def _make_query(self, statement, prompt_type):
        self.calls += 1
        if self.calls == 1:
            future = concurrent.futures.Future()
            future.set_exception(RuntimeError("transient no-content response"))
            raise RetryError(future)
        return 4.5, []


class FakeSpecificityAgent:
    def __init__(self):
        self.calls = 0

    def get_id(self):
        return "r1"

    def query_specificity(self, statement):
        self.calls += 1
        if self.calls == 1:
            future = concurrent.futures.Future()
            future.set_exception(RuntimeError("transient no-content response"))
            raise RetryError(future)
        return 3.5, []


class FakeSeedFallbackAgent:
    def __init__(self):
        self.llm = SimpleNamespace(openai_seed=0)

    def get_id(self):
        return "r-fallback"

    def query_specificity(self, statement):
        if self.llm.openai_seed == 0:
            raise specificity_pipeline.ScoreParseError("truncated final channel")
        return 4.25, []


class FakeExtendedCompletionAgent:
    def __init__(self):
        self.llm = SimpleNamespace(openai_seed=0)
        self.calls = []

    def get_id(self):
        return "r-extended"

    def query_specificity(self, statement, *, max_tokens=1):
        self.calls.append((self.llm.openai_seed, max_tokens))
        if max_tokens == specificity_pipeline.EXTENDED_COMPLETION_TOKENS:
            return 2.25, []
        raise specificity_pipeline.ScoreParseError("no final answer")


class FakeGPT:
    calls = []

    def __init__(self, **kwargs):
        pass

    def call(self, messages, **kwargs):
        self.calls.append(messages)
        response = json.dumps(
            {
                "statements": [
                    "People favor direct voting because it expands public control.",
                    "Others prefer representatives for expertise and practical deliberation.",
                ]
            }
        )
        return response, {}, {}


class BudgetPipelineTests(unittest.TestCase):
    def test_quantile_contrast_hash_keeps_budget_scope(self):
        known = pd.Series(["r1", "r2", "r3"])
        group = pd.Series(["r1"])
        membership = quantile_analysis.membership_sha256(known, group)
        budget_20 = quantile_analysis.membership_sha256(
            known, group, "topic/budget-20"
        )
        budget_30 = quantile_analysis.membership_sha256(
            known, group, "topic/budget-30"
        )
        self.assertNotEqual(membership, budget_20)
        self.assertNotEqual(budget_20, budget_30)

    def test_pooled_rif_outcome_is_finite(self):
        values = pd.Series(range(101), dtype=float).to_numpy()
        sample_quantile, density, rif = pooled_quantile_analysis.rif_outcome(
            values, 0.5
        )
        self.assertEqual(sample_quantile, 50.0)
        self.assertGreater(density, 0)
        self.assertTrue(pd.Series(rif).map(math.isfinite).all())

    def test_agreement_scoring_retries_outer_retryerror(self):
        agent = FakeAgreementAgent()
        respondent_id, rows, queries = pipeline.score_agreement_agent(
            agent, ["A statement"], 3
        )
        self.assertEqual(respondent_id, "r1")
        self.assertEqual(queries, 2)
        self.assertEqual(rows[0]["agreement_attempts"], 2)
        self.assertEqual(rows[0]["agreement"], 4.5)

    def test_specificity_scoring_retries_without_querying_agreement(self):
        agent = FakeSpecificityAgent()
        respondent_id, rows, queries = (
            specificity_pipeline.score_specificity_agent(
                agent, ["A statement"], 3
            )
        )
        self.assertEqual(respondent_id, "r1")
        self.assertEqual(queries, 2)
        self.assertEqual(rows[0]["specificity_attempts"], 2)
        self.assertEqual(rows[0]["specificity"], 3.5)
        self.assertEqual(rows[0]["specificity_seed"], 0)

    def test_specificity_uses_recorded_seed_fallback_after_standard_attempts(self):
        agent = FakeSeedFallbackAgent()
        respondent_id, rows, queries = (
            specificity_pipeline.score_specificity_agent(
                agent, ["A statement"], 3
            )
        )
        self.assertEqual(respondent_id, "r-fallback")
        self.assertEqual(queries, 4)
        self.assertEqual(rows[0]["specificity"], 4.25)
        self.assertEqual(rows[0]["specificity_attempts"], 1)
        self.assertEqual(rows[0]["specificity_seed"], 1)
        self.assertEqual(agent.llm.openai_seed, 0)

    def test_specificity_uses_extended_completion_only_after_seed_fallbacks(self):
        agent = FakeExtendedCompletionAgent()
        respondent_id, rows, queries = (
            specificity_pipeline.score_specificity_agent(
                agent, ["A statement"], 3
            )
        )
        self.assertEqual(respondent_id, "r-extended")
        self.assertEqual(queries, 7)
        self.assertEqual(rows[0]["specificity"], 2.25)
        self.assertEqual(rows[0]["specificity_seed"], 0)
        self.assertEqual(
            rows[0]["specificity_requested_max_tokens"],
            specificity_pipeline.EXTENDED_COMPLETION_TOKENS,
        )
        self.assertEqual(
            agent.calls,
            [
                (0, 1),
                (0, 1),
                (0, 1),
                (1, 1),
                (2, 1),
                (3, 1),
                (0, specificity_pipeline.EXTENDED_COMPLETION_TOKENS),
            ],
        )
        self.assertEqual(agent.llm.openai_seed, 0)

    def test_small_budget_compression_prompt_scales_target(self):
        draft = ["word " * 25]
        logs = [{"response": "- " + draft[0]}]
        FakeGPT.calls = []
        with patch.object(
            summarize_and_score.calculate_baselines,
            "get_zero_shot_baseline",
            return_value=(draft, logs),
        ), patch.object(summarize_and_score, "GPT", FakeGPT):
            statements = summarize_and_score.generate_summary(
                topic="A topic",
                responses=["response"],
                word_budget=20,
                model="local",
                max_attempts=3,
                verbose=False,
            )
        self.assertLessEqual(sum(len(item.split()) for item in statements), 20)
        prompt = FakeGPT.calls[-1][1]["content"]
        self.assertIn("Aim for 16-20 words", prompt)

    def test_capacity_matching_outputs_one_utility_per_respondent(self):
        respondents = pd.DataFrame(
            {"respondent_id": ["r1", "r2"], "data": ["a", "b"]}
        )
        pairwise = pd.DataFrame(
            [
                {"respondent_id": "r1", "statement_index": 1, "statement": "s1", "agreement": 6.0, "agreement_attempts": 1},
                {"respondent_id": "r1", "statement_index": 2, "statement": "s2", "agreement": 1.0, "agreement_attempts": 1},
                {"respondent_id": "r2", "statement_index": 1, "statement": "s1", "agreement": 1.0, "agreement_attempts": 1},
                {"respondent_id": "r2", "statement_index": 2, "statement": "s2", "agreement": 6.0, "agreement_attempts": 1},
            ]
        )
        utility, scored, assignment = pipeline.build_outputs(
            respondents, pairwise, [1, 1]
        )
        self.assertEqual(assignment, {"r1": 1, "r2": 2})
        self.assertEqual(utility["utility"].tolist(), [6.0, 6.0])
        self.assertEqual(int(scored["assigned"].sum()), 2)

    def test_specificity_penalty_rematches_and_decomposes_utility(self):
        respondents = pd.DataFrame(
            {"respondent_id": ["r1", "r2"], "data": ["a", "b"]}
        )
        baseline_pairwise = pd.DataFrame(
            [
                ["r1", 1, "s1", 6.0, 1, True],
                ["r1", 2, "s2", 5.8, 1, False],
                ["r2", 1, "s1", 5.8, 1, False],
                ["r2", 2, "s2", 6.0, 1, True],
            ],
            columns=pipeline.PAIRWISE_COLUMNS,
        )
        specificity = pd.DataFrame(
            [
                ["r1", 1, 1.0, 1],
                ["r1", 2, 6.0, 1],
                ["r2", 1, 6.0, 1],
                ["r2", 2, 1.0, 1],
            ],
            columns=[
                "respondent_id",
                "statement_index",
                "specificity",
                "specificity_attempts",
            ],
        )
        utility, pairwise, comparison, assignment = (
            specificity_pipeline.build_outputs(
                respondents,
                baseline_pairwise,
                specificity,
                [1, 1],
                1.0,
            )
        )
        self.assertEqual(assignment, {"r1": 2, "r2": 1})
        self.assertEqual(utility["utility"].tolist(), [5.8, 5.8])
        self.assertTrue(comparison["assignment_changed"].all())
        self.assertTrue(
            comparison["direct_specificity_effect"].eq(-1.0).all()
        )
        self.assertTrue(
            comparison["rematching_effect"].sub(0.8).abs().lt(1e-12).all()
        )
        self.assertTrue(
            comparison["total_utility_change"].add(0.2).abs().lt(1e-12).all()
        )
        self.assertTrue(
            pairwise.loc[
                pairwise["statement_index"].eq(1), "specificity_penalty"
            ].between(0, 1).all()
        )

    def test_specificity_topic_config_round_trips_to_cell_config(self):
        args = SimpleNamespace(
            model="local",
            baseline_root=Path("/tmp/baseline").resolve(),
            num_threads=2,
            max_score_attempts=3,
            specificity_coeff=1.0,
        )
        topic = specificity_pipeline.topic_config(args, (20, 30))
        self.assertEqual(
            specificity_pipeline.topic_to_cell_config(topic, 30),
            specificity_pipeline.cell_config(args, 30),
        )

    def test_specificity_roots_must_be_disjoint_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaises(ValueError):
                specificity_pipeline.require_disjoint_roots(root, root)
            with self.assertRaises(ValueError):
                specificity_pipeline.require_disjoint_roots(
                    root, root / "specificity"
                )
            with self.assertRaises(ValueError):
                specificity_pipeline.require_disjoint_roots(
                    root / "baseline", root
                )
            specificity_pipeline.require_disjoint_roots(
                root / "baseline", root / "specificity"
            )

    def test_analysis_rejects_specificity_bound_to_an_old_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            baseline_root = root / "baseline"
            baseline_topic_dir = baseline_root / "breadth_res1"
            baseline_cell_dir = baseline_topic_dir / "budget-20"
            specificity_topic_dir = root / "specificity" / "breadth_res1"
            specificity_cell_dir = specificity_topic_dir / "budget-20"
            baseline_cell_dir.mkdir(parents=True)
            specificity_cell_dir.mkdir(parents=True)
            baseline_cell = baseline_cell_dir / "manifest.json"
            baseline_cell.write_text('{"status":"complete"}', encoding="utf-8")
            baseline_topic = baseline_topic_dir / "manifest.json"
            baseline_topic.write_text('{"status":"complete"}', encoding="utf-8")
            specificity_cell = specificity_cell_dir / "manifest.json"
            specificity_cell.write_text(
                json.dumps(
                    {
                        "baseline_cell_manifest": str(baseline_cell),
                        "baseline_cell_manifest_sha256": sha256_file(
                            baseline_cell
                        ),
                    }
                ),
                encoding="utf-8",
            )
            baseline_manifests = [
                {
                    "topic_id": "breadth_res1",
                    "_manifest_path": str(baseline_topic),
                    "budget_manifests": {"20": str(baseline_cell)},
                }
            ]
            specificity_manifests = [
                {
                    "topic_id": "breadth_res1",
                    "_manifest_path": str(
                        specificity_topic_dir / "manifest.json"
                    ),
                    "config": {"baseline_root": str(baseline_root)},
                    "baseline_topic_manifest": str(baseline_topic),
                    "baseline_topic_manifest_sha256": sha256_file(
                        baseline_topic
                    ),
                    "budget_manifests": {"20": str(specificity_cell)},
                }
            ]
            specificity_analysis.validate_baseline_links(
                baseline_manifests,
                specificity_manifests,
                (20,),
                baseline_root,
            )
            payload = json.loads(specificity_cell.read_text(encoding="utf-8"))
            payload["baseline_cell_manifest_sha256"] = "0" * 64
            specificity_cell.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                specificity_analysis.validate_baseline_links(
                    baseline_manifests,
                    specificity_manifests,
                    (20,),
                    baseline_root,
                )

    def test_synthetic_negative_minority_bias_is_detected(self):
        rows = []
        for topic_index in range(1, 7):
            for budget in (20, 30):
                for person in range(40):
                    minority = person < 10
                    rows.append(
                        {
                            "topic_id": f"breadth_res{topic_index}",
                            "collection": "breadth",
                            "respondent_id": f"t{topic_index}-p{person}",
                            "budget": budget,
                            "utility": 1.0 if minority else 6.0,
                            "initial_slider_value": float(person % 7),
                            "response_word_count": 5 + person % 11,
                            "demographic_gender": "minority" if minority else "majority",
                        }
                    )
        long = pd.DataFrame(rows)
        aggregate = bias.compute_aggregate_group_metrics(
            long,
            low_threshold=3,
            min_group_size=20,
            min_informative_topics=5,
        )
        per_topic = bias.compute_per_topic_group_metrics(
            long, low_threshold=3, min_group_size=3
        )
        aggregate_signals = aggregate[
            aggregate["systematic_minority_loss"]
        ]
        topic_signals = per_topic[
            per_topic["global_systematic_minority_loss"]
        ]
        self.assertEqual(set(aggregate_signals["group"]), {"minority"})
        self.assertEqual(set(aggregate_signals["budget"]), {20, 30})
        self.assertEqual(len(topic_signals), 12)
        self.assertTrue(topic_signals["adjusted_utility_effect"].lt(0).all())

    def test_incremental_specificity_loss_is_detected(self):
        rows = []
        for topic_index in range(1, 7):
            for budget in (20, 30):
                for person in range(40):
                    minority = person < 10
                    rows.append(
                        {
                            "topic_id": f"breadth_res{topic_index}",
                            "collection": "breadth",
                            "respondent_id": f"t{topic_index}-p{person}",
                            "budget": budget,
                            "utility": -1.0 if minority else -0.1,
                            "initial_slider_value": float(person % 7),
                            "response_word_count": 5 + person % 11,
                            "demographic_gender": (
                                "minority" if minority else "majority"
                            ),
                        }
                    )
        incremental = pd.DataFrame(rows)
        aggregate = bias.compute_aggregate_group_metrics(
            incremental,
            low_threshold=-0.5,
            min_group_size=20,
            min_informative_topics=5,
        )
        per_topic = bias.compute_per_topic_group_metrics(
            incremental, low_threshold=-0.5, min_group_size=3
        )
        self.assertEqual(
            set(
                aggregate.loc[
                    aggregate["systematic_minority_loss"], "group"
                ]
            ),
            {"minority"},
        )
        self.assertEqual(
            int(per_topic["global_systematic_minority_loss"].sum()), 12
        )

    def test_budget_manifest_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "res1.csv"
            pd.DataFrame(
                {
                    "respondent_id": ["r1", "r2"],
                    "initial_response": ["a", "b"],
                }
            ).to_csv(source, index=False)
            spec = TopicSpec(
                topic_id="breadth_res1",
                collection="breadth",
                source_path=source.resolve(),
                topic="topic",
                respondent_count=2,
            )
            args = SimpleNamespace(
                model="local",
                num_threads=1,
                max_generation_attempts=3,
                max_score_attempts=3,
            )
            cell = root / "budget-20"
            cell.mkdir()
            summary = cell / "summary.txt"
            summary.write_text("- first view\n- second view\n", encoding="utf-8")
            pairwise = cell / "pairwise_agreement.csv"
            pd.DataFrame(
                [
                    ["r1", 1, "first view", 6.0, 1, True],
                    ["r1", 2, "second view", 1.0, 1, False],
                    ["r2", 1, "first view", 1.0, 1, False],
                    ["r2", 2, "second view", 6.0, 1, True],
                ],
                columns=pipeline.PAIRWISE_COLUMNS,
            ).to_csv(pairwise, index=False)
            utility = cell / "utility.csv"
            pd.DataFrame(
                {"respondent_id": ["r1", "r2"], "utility": [6.0, 6.0]}
            ).to_csv(utility, index=False)
            outputs = {
                "summary": str(summary.resolve()),
                "pairwise": str(pairwise.resolve()),
                "utility": str(utility.resolve()),
            }
            manifest = {
                "status": "complete",
                "topic_id": spec.topic_id,
                "budget": 20,
                "source_path": str(source.resolve()),
                "source_sha256": sha256_file(source),
                "respondents": 2,
                "statements": 2,
                "summary_words": 4,
                "statement_word_counts": [2, 2],
                "statement_capacities": [1, 1],
                "pairwise_comparisons": 4,
                "actual_local_model_rating_queries": 4,
                "config": pipeline.budget_config(args, 20),
                "outputs": outputs,
                "output_sha256": {
                    key: sha256_file(Path(value)) for key, value in outputs.items()
                },
            }
            manifest_path = cell / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertTrue(
                pipeline.valid_budget_manifest(
                    manifest_path,
                    spec,
                    sha256_file(source),
                    manifest["config"],
                )
            )
            utility.write_text("respondent_id,utility\nr1,0\nr2,6\n", encoding="utf-8")
            self.assertFalse(
                pipeline.valid_budget_manifest(
                    manifest_path,
                    spec,
                    sha256_file(source),
                    manifest["config"],
                )
            )

    def test_synthetic_filesystem_analysis_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_root = root / "result"
            source_dir = result_root / "breadth"
            budget_root = result_root / "budget"
            output_dir = budget_root / "analysis"
            source_dir.mkdir(parents=True)
            args = SimpleNamespace(
                model="local",
                num_threads=1,
                max_generation_attempts=3,
                max_score_attempts=3,
            )
            budgets = (20, 30)
            for topic_index in range(1, 7):
                topic_id = f"breadth_res{topic_index}"
                source = source_dir / f"res{topic_index}.csv"
                ids = [f"t{topic_index}-p{person}" for person in range(40)]
                pd.DataFrame(
                    {
                        "respondent_id": ids,
                        "topic": [f"topic {topic_index}"] * 40,
                        "initial_response": [f"response {person}" for person in range(40)],
                        "initial_slider_value": [person % 7 for person in range(40)],
                        "demographic_gender": [
                            "minority" if person < 10 else "majority"
                            for person in range(40)
                        ],
                    }
                ).to_csv(source, index=False)
                topic_dir = budget_root / topic_id
                topic_dir.mkdir(parents=True)
                cell_paths = {}
                cell_hashes = {}
                matrix = pd.DataFrame({"respondent_id": ids})
                for budget in budgets:
                    cell_dir = topic_dir / pipeline.budget_column(budget)
                    cell_dir.mkdir()
                    summary = cell_dir / "summary.txt"
                    summary.write_text("- first view\n- second view\n", encoding="utf-8")
                    pairwise = cell_dir / "pairwise_agreement.csv"
                    pd.DataFrame(
                        [
                            [respondent_id, 1, "first view", 1.0 if person < 10 else 6.0, 1, True]
                            for person, respondent_id in enumerate(ids)
                        ],
                        columns=pipeline.PAIRWISE_COLUMNS,
                    ).to_csv(pairwise, index=False)
                    utility = cell_dir / "utility.csv"
                    utility_values = [1.0 if person < 10 else 6.0 for person in range(40)]
                    pd.DataFrame(
                        {"respondent_id": ids, "utility": utility_values}
                    ).to_csv(utility, index=False)
                    matrix[pipeline.budget_column(budget)] = utility_values
                    outputs = {
                        "summary": str(summary.resolve()),
                        "pairwise": str(pairwise.resolve()),
                        "utility": str(utility.resolve()),
                    }
                    cell_manifest = cell_dir / "manifest.json"
                    cell_manifest.write_text(
                        json.dumps(
                            {
                                "status": "complete",
                                "topic_id": topic_id,
                                "budget": budget,
                                "source_sha256": sha256_file(source),
                                "summary_words": 4,
                                "statements": 2,
                                "config": pipeline.budget_config(args, budget),
                                "outputs": outputs,
                                "output_sha256": {
                                    key: sha256_file(Path(value))
                                    for key, value in outputs.items()
                                },
                            }
                        ),
                        encoding="utf-8",
                    )
                    cell_paths[str(budget)] = str(cell_manifest.resolve())
                    cell_hashes[str(budget)] = sha256_file(cell_manifest)
                matrix_path = topic_dir / "utilities_by_budget.csv"
                matrix.to_csv(matrix_path, index=False)
                topic_manifest = {
                    "status": "complete",
                    "topic_id": topic_id,
                    "collection": "breadth",
                    "source_path": str(source.resolve()),
                    "source_sha256": sha256_file(source),
                    "config": pipeline.topic_config(args, budgets),
                    "budget_manifests": cell_paths,
                    "budget_manifest_sha256": cell_hashes,
                    "outputs": {"utilities_by_budget": str(matrix_path.resolve())},
                    "output_sha256": {
                        "utilities_by_budget": sha256_file(matrix_path)
                    },
                }
                (topic_dir / "manifest.json").write_text(
                    json.dumps(topic_manifest), encoding="utf-8"
                )

            result = bias.run_analysis(
                result_root=result_root,
                budget_root=budget_root,
                output_dir=output_dir,
                expected_topics=6,
                expected_budgets=budgets,
                per_topic_min_group_size=3,
                aggregate_min_group_size=20,
                aggregate_min_informative_topics=5,
            )
            self.assertEqual(result["topics"], 6)
            self.assertEqual(result["budgets"], [20, 30])
            self.assertEqual(result["respondent_budget_rows"], 480)
            self.assertEqual(
                result["per_topic_budget_systematic_minority_loss_signals"], 12
            )
            self.assertEqual(
                result["aggregate_budget_systematic_minority_loss_signals"], 2
            )
            self.assertTrue((output_dir / "minority_bias_report.md").is_file())


if __name__ == "__main__":
    unittest.main()
