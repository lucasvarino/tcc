"""Ablação genérica: protocolo compartilhado, extensibilidade e ausência de leakage."""

from copy import deepcopy
from dataclasses import replace
import csv
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import yaml

from mirfusion.domain.models import ScoreTable
from mirfusion.experiments.ablation_builder import AblationBuilder
from mirfusion.experiments.ablation_config import AblationConfig
from mirfusion.fusion import FUSION_REGISTRY, MeanFusion
from mirfusion.matching import CosineConfig, CosineSimilarityMatcher
from mirfusion.matching.registry import MATCHER_REGISTRY, MATCHER_CONFIG_REGISTRY
from mirfusion.representations.registry import EXTRACTOR_REGISTRY, EXTRACTOR_CONFIG_REGISTRY
from mirfusion.storage import ParquetScoreRepository
from test_experiment_pipeline import FakeConfig, FakeExtractor
from test_logistic_fusion import table_fixture


def three_branches():
    table = table_fixture()
    records = []
    for record in table.records:
        records.append(record)
        records.append(replace(record, branch="b", score=replace(record.score,
            raw_score=1 - record.score.raw_score, higher_is_better=False, matcher="distance")))
        records.append(replace(record, branch="custom_feature", score=replace(record.score,
            raw_score=record.score.raw_score**2, matcher="squared")))
    return replace(table, records=tuple(records))


def study_document(branches=("a", "b", "custom_feature")):
    return {"study": {"name": "test_ablation"}, "source": {"scores": "source.parquet"},
        "ablation": {"representations": list(branches), "combinations": {"min_size": 1, "max_size": len(branches)},
            "fusion_strategies": ["mean", {"strategy": "weighted_mean", "subset_weights": dict.fromkeys(branches, 1.)},
                {"strategy": "logistic_regression", "params": {"random_state": 42},
                 "selection": {"n_splits": 2, "seed": 42, "param_grid": {"C": [.1, 1.]}}}]},
        "storage": {"results_dir": "results"}}


class AblationPlanTest(unittest.TestCase):
    def test_all_combinations_have_stable_unique_ids_and_single_baselines_are_not_fused(self):
        doc = study_document(("x", "y", "z", "future_feature"))
        doc["ablation"]["fusion_strategies"] = ["mean", "logistic_regression"]
        config = AblationConfig.from_dict(doc, Path("/tmp"))
        conditions = config.plan()
        self.assertEqual(len(conditions), 26)
        self.assertEqual(conditions, config.plan())
        self.assertEqual(len({c.condition_id for c in conditions}), 26)
        self.assertEqual(sum(c.strategy is None for c in conditions), 4)
        expected = {subset for size in range(1, 5) for subset in itertools.combinations(config.representations, size)}
        self.assertEqual({c.branches for c in conditions}, expected)
        self.assertTrue(all(c.strategy is None and c.normalization == "raw" for c in conditions if len(c.branches) == 1))

    def test_named_weights_are_projected_and_renormalized_per_subset(self):
        doc = study_document()
        doc["ablation"]["fusion_strategies"] = [{"strategy": "weighted_mean", "subset_weights": {"a": 6., "b": 3., "custom_feature": 1.}}]
        config = AblationConfig.from_dict(doc, Path("/tmp"))
        pair = next(c for c in config.plan() if c.branches == ("a", "b"))
        self.assertAlmostEqual(pair.params["weights"]["a"], 2 / 3)
        self.assertAlmostEqual(pair.params["weights"]["b"], 1 / 3)
        self.assertEqual(set(pair.params["weights"]), {"a", "b"})
        self.assertEqual(doc["ablation"]["fusion_strategies"][0]["subset_weights"]["a"], 6.)

    def test_invalid_plans_fail_before_loading_source(self):
        candidates = []
        for overrides in ({"representations": ["a", "a"]}, {"representations": []},
                          {"combinations": {"min_size": 0}}, {"combinations": {"max_size": 4}},
                          {"combinations": {"min_size": True}}, {"fusion_strategies": []},
                          {"fusion_strategies": ["unknown"]}, {"fusion_strategies": ["mean", "mean"]},
                          {"fusion_strategies": [{"strategy": "logistic_regression", "params": {"C": -1}}]},
                          {"fusion_strategies": [{"strategy": "weighted_mean", "subset_weights": {"a": 1}}]},
                          {"fusion_strategies": [{"strategy": "weighted_mean", "subset_weights": {"a": 0., "b": 0., "custom_feature": 1.}}]}):
            doc = study_document()
            doc["ablation"].update(overrides)
            candidates.append(doc)
        candidates += [{**study_document(), "source": {"scores": "x", "experiment": "y"}},
                       {**study_document(), "unknown": True}]
        for doc in candidates:
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                AblationConfig.from_dict(doc, Path("/source-does-not-exist"))

    def test_baselines_only_require_no_fusion_strategy(self):
        doc = study_document()
        doc["ablation"]["combinations"] = {"min_size": 1, "max_size": 1}
        doc["ablation"]["fusion_strategies"] = []
        conditions = AblationConfig.from_dict(doc, Path("/tmp")).plan()
        self.assertEqual(len(conditions), 3)
        self.assertTrue(all(c.strategy is None for c in conditions))


class AblationExecutionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.table = three_branches()
        self.repository = ParquetScoreRepository()
        self.repository.save(self.table, self.root / "source.parquet")

    def build(self, document=None):
        return AblationBuilder(AblationConfig.from_dict(document or study_document(), self.root)).build()

    def test_scores_are_reused_with_identical_galleries_and_models_match_each_subset(self):
        original_bytes = (self.root / "source.parquet").read_bytes()
        with patch("mirfusion.preprocessing.AudioLoader.load", side_effect=AssertionError("unexpected audio")):
            runner = self.build()
            result = runner.run(self.root / "study")
        self.assertEqual(result.condition_count, 15)
        self.assertEqual(original_bytes, (self.root / "source.parquet").read_bytes())
        source = self.repository.load(result.source_scores_path)
        self.assertEqual(source.records, self.table.records)
        summary = json.loads(result.summary_path.read_text())["conditions"]
        plan = json.loads((result.output_directory / "plan.json").read_text())
        self.assertEqual([r["condition_id"] for r in summary], [c["condition_id"] for c in plan["conditions"]])
        expected_gallery = {(r.fold_id, r.score.query_id, r.score.candidate_id, r.label)
                            for r in source.records if r.branch == "a" and r.split == "test"}
        for row in summary:
            directory = result.output_directory / row["result_directory"]
            table = self.repository.load(directory / "scores.parquet")
            self.assertEqual(table.folds, source.folds)
            if row["strategy"] == "single":
                self.assertFalse((directory / "models").exists())
                target = row["branches"][0]
                self.assertTrue(all(r.branch == target for r in table.records))
            else:
                target = "fusion:" + row["strategy"]
                states = table.metadata["fusion_models"]
                for state in states.values():
                    self.assertEqual(state["fusion"]["feature_order"], row["branches"])
                    self.assertEqual(set(state["normalizers"]), set(row["branches"]))
                    self.assertFalse(set(state["train_work_ids"]) & set(state["test_work_ids"]))
                    if row["strategy"] == "weighted_mean":
                        self.assertEqual(set(state["fusion"]["parameters"]["weights"]), set(row["branches"]))
                    if row["strategy"] == "logistic_regression":
                        self.assertIn("selection", state)
                        self.assertTrue((directory / "models/fold_0.joblib").is_file())
            rankings = pq.read_table(directory / "evaluation/rankings.parquet").to_pylist()
            gallery = {(r["fold_id"], r["query_id"], r["candidate_id"], r["label"]) for r in rankings if r["branch"] == target}
            self.assertEqual(gallery, expected_gallery)
        with result.fold_metrics_path.open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 30)
        with result.query_metrics_path.open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 240)
        with (result.output_directory / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
            self.assertIn("map", rows[0])
            self.assertEqual(len(rows), 15)
        for name in ("summary.tex", "fold_metrics.tex", "query_metrics.tex"):
            latex = (result.output_directory / name).read_text()
            self.assertIn(r"\begin{longtable}", latex)
            self.assertIn(r"\bottomrule", latex)
        with self.assertRaises(FileExistsError):
            runner.run(result.output_directory)

    def test_outer_test_extremes_cannot_change_fitted_models_or_internal_selection(self):
        doc = study_document(("a", "b"))
        doc["ablation"]["combinations"] = {"min_size": 2, "max_size": 2}
        doc["ablation"]["fusion_strategies"] = [doc["ablation"]["fusion_strategies"][-1]]
        first = self.build(doc).run(self.root / "first")
        changed = replace(self.table, records=tuple(replace(r, score=replace(r.score, raw_score=r.score.raw_score + 100))
            if r.fold_id == 0 and r.split == "test" else r for r in self.table.records))
        self.repository.save(changed, self.root / "changed.parquet")
        doc["source"] = {"scores": "changed.parquet"}
        second = self.build(doc).run(self.root / "second")
        def models(result):
            paths = sorted((result.output_directory / "conditions").glob("*/models/*.json"))
            states = [json.loads(path.read_text()) for path in paths]
            for state in states:
                state.pop("training_experiment")
            return states
        self.assertEqual(models(first), models(second))

    def test_custom_strategy_needs_only_registry_entry(self):
        class CustomFusion(MeanFusion):
            name = "custom"
        doc = study_document(("a", "b"))
        doc["ablation"]["fusion_strategies"] = ["custom"]
        with patch.dict(FUSION_REGISTRY, {"custom": CustomFusion}):
            result = self.build(doc).run(self.root / "custom")
        rows = json.loads(result.summary_path.read_text())["conditions"]
        self.assertEqual([r["strategy"] for r in rows], ["single", "single", "custom"])

    def test_source_missing_branch_prefitted_fusion_and_insufficient_inner_training_are_rejected(self):
        doc = study_document(("a", "missing"))
        with self.assertRaisesRegex(ValueError, "Branches ausentes"):
            self.build(doc)
        invalid = replace(self.table, records=tuple(replace(r, score=replace(r.score, representation="score_fusion")) for r in self.table.records))
        self.repository.save(invalid, self.root / "fitted.parquet")
        doc = study_document()
        doc["source"] = {"scores": "fitted.parquet"}
        with self.assertRaisesRegex(ValueError, "brutos"):
            self.build(doc)
        from test_evaluation import score_table
        self.repository.save(score_table(), self.root / "small.parquet")
        doc = study_document(("similarity", "distance"))
        doc["source"] = {"scores": "small.parquet"}
        with self.assertRaisesRegex(ValueError, "duas obras"):
            self.build(doc)

    def test_failure_rolls_back_only_study_output(self):
        runner = self.build()
        class FailingModels:
            def save_fold(self, *args):
                raise RuntimeError("model write failed")
        runner.model_repository = FailingModels()
        with self.assertRaisesRegex(RuntimeError, "model write failed"):
            runner.run(self.root / "failed")
        self.assertFalse((self.root / "failed").exists())
        self.assertEqual(self.repository.load(self.root / "source.parquet").records, self.table.records)

    def test_metric_subset_and_config_replay(self):
        doc = study_document(("a", "b"))
        doc["ablation"]["fusion_strategies"] = ["mean"]
        doc["evaluation"] = {"metrics": ["map"]}
        result = self.build(doc).run(self.root / "metric-subset")
        rows = json.loads(result.summary_path.read_text())["conditions"]
        self.assertTrue(all(set(r["metrics"]) == {"map"} for r in rows))
        replay = AblationConfig.load(result.output_directory / "config.yaml")
        self.assertEqual(replay.plan(), self.build(doc).conditions)
        self.assertEqual(replay.source_path, (self.root / "source.parquet").resolve())

    def test_base_experiment_extracts_and_matches_union_once_and_plan_precedes_extraction(self):
        audio_dir = self.root / "audio"
        audio_dir.mkdir()
        tracks = []
        for w in range(8):
            for v in range(2):
                track = f"w{w}-v{v}"
                sf.write(audio_dir / f"{track}.wav", .2 * np.sin(np.arange(512) * (.03 + w * .001)), 8000)
                tracks.append({"track_id": track, "work_id": f"w{w}", "path": f"{track}.wav"})
        (self.root / "manifest.json").write_text(json.dumps({"tracks": tracks}))
        output = self.root / "experiment-study"
        class PlanAwareExtractor(FakeExtractor):
            calls = 0
            def extract(self, audio):
                assert (output / "plan.json").is_file()
                return super().extract(audio)
        class CountingMatcher(CosineSimilarityMatcher):
            name = "counting"
            calls = 0
            def score(self, query, candidate):
                type(self).calls += 1
                return super().score(query, candidate)
        base = {"experiment": {"name": "base"}, "dataset": {"name": "manifest", "root": "audio",
                "params": {"manifest_path": "manifest.json"}}, "protocol": {"n_splits": 2},
                "representations": {name: {"extractor": {"type": "fake", "params": {"scale": scale}},
                    "matcher": {"type": "counting", "params": {"pooling": "mean"}}} for name, scale in (("a", 1.), ("b", 2.))},
                "fusion": {"strategy": "unused-base-fusion"}, "storage": {"cache_dir": "cache"}}
        base["representations"]["unused"] = {"extractor": {"type": "not-loaded"}, "matcher": {"type": "not-loaded"}}
        (self.root / "base.yaml").write_text(yaml.safe_dump(base))
        doc = study_document(("a", "b"))
        doc["source"] = {"experiment": "base.yaml"}
        with patch.dict(EXTRACTOR_REGISTRY, {"fake": PlanAwareExtractor}), patch.dict(EXTRACTOR_CONFIG_REGISTRY, {"fake": FakeConfig}), \
             patch.dict(MATCHER_REGISTRY, {"counting": CountingMatcher}), patch.dict(MATCHER_CONFIG_REGISTRY, {"counting": CosineConfig}):
            result = self.build(doc).run(output)
        self.assertEqual(result.condition_count, 5)
        self.assertEqual(PlanAwareExtractor.calls, 32)
        raw = self.repository.load(result.source_scores_path)
        unique_pairs = {(r.branch, r.score.query_id, r.score.candidate_id) for r in raw.records}
        self.assertEqual(CountingMatcher.calls, len(unique_pairs))
        self.assertEqual({r.branch for r in raw.records}, {"a", "b"})
        self.assertFalse((output / "source/models").exists())
