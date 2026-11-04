from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mirfusion.domain.models import FusionInput, CrossListProtocol, ScoreTable
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments.fusion import FusionExperimentRunner
from mirfusion.experiments.fusion_config import FusionExperimentConfig
from mirfusion.fusion import MeanFusion, WeightedMeanFusion, ScoreNormalizer, FUSION_REGISTRY
from mirfusion.fusion.persistence import load_fusion, load_fold_model
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import ParquetScoreRepository
from test_evaluation import score_table


class FusionComponentsTest(unittest.TestCase):
    def test_input_copies_mapping_and_rejects_invalid_values(self):
        scores = {"a": 1.0}
        input = FusionInput("q", "c", scores)
        scores["a"] = 9
        self.assertEqual(input.scores["a"], 1)
        with self.assertRaises(TypeError):
            input.scores["a"] = 3
        for invalid in ({}, {"": 1}, {"a": np.nan}, {"a": True}):
            with self.assertRaises(ValueError):
                FusionInput("q", "c", invalid)

    def test_mean_and_weighted_are_named_and_match_analytical_results(self):
        input = FusionInput("q", "c", {"b": 0.8, "a": 0.2})
        self.assertAlmostEqual(MeanFusion(["a", "b"]).predict_score(input), .5)
        self.assertAlmostEqual(WeightedMeanFusion(["a", "b"], {"a": .25, "b": .75}).predict_score(input), .65)
        for strategy in (MeanFusion(["a"]), WeightedMeanFusion(["a"], {"a": 1})):
            with self.assertRaises(ValueError):
                strategy.predict_score(input)
        for weights in ({"a": 1}, {"a": -.2, "b": 1.2}, {"a": 0, "b": 0}, {"a": 1, "b": 1}, {"a": True, "b": 0}):
            with self.assertRaises(ValueError):
                WeightedMeanFusion(["a", "b"], weights)

    def test_strategy_persistence_checks_features_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fusion.json"
            strategy = WeightedMeanFusion(["a", "b"], {"a": .2, "b": .8})
            strategy.save(path)
            restored = load_fusion(path, ["b", "a"])
            self.assertEqual(restored.state(), strategy.state())
            with self.assertRaises(ValueError):
                load_fusion(path, ["a"])
            with self.assertRaises(FileExistsError):
                strategy.save(path)

    def test_normalizers_have_analytical_scales_and_orient_distances(self):
        normalizer = ScoreNormalizer("standard")
        normalizer.fit([1, 3], higher_is_better=True)
        self.assertEqual(normalizer.transform(1), -1)
        self.assertEqual(normalizer.transform(3), 1)
        normalizer.fit([1, 3], higher_is_better=False)
        self.assertEqual(normalizer.transform(1), 1)
        self.assertEqual(normalizer.transform(3), -1)
        self.assertEqual(ScoreNormalizer.from_state(normalizer.state()).transform(1), 1)
        normalizer = ScoreNormalizer("minmax")
        normalizer.fit([1, 3], higher_is_better=False)
        self.assertEqual(normalizer.transform(1), 1)
        self.assertEqual(normalizer.transform(3), 0)
        self.assertEqual(normalizer.transform(5), -1)  # Não ajusta nem recorta pelo teste.
        normalizer = ScoreNormalizer("identity")
        normalizer.fit([1, 3], higher_is_better=False)
        self.assertEqual(normalizer.transform(5), -5)

    def test_constant_training_branch_is_neutral_even_for_extreme_test(self):
        for method in ("standard", "minmax"):
            normalizer = ScoreNormalizer(method)
            normalizer.fit([7, 7], higher_is_better=True)
            self.assertEqual(normalizer.transform(1e100), 0)
            self.assertTrue(normalizer.state()["constant"])

    def test_invalid_normalization_and_use_before_fit(self):
        normalizer = ScoreNormalizer()
        with self.assertRaises(ValueError):
            normalizer.transform(1)
        for scores in ([], [np.inf], [True]):
            with self.assertRaises(ValueError):
                normalizer.fit(scores, higher_is_better=True)
        with self.assertRaises(ValueError):
            ScoreNormalizer("unknown")


class FusionRunnerTest(unittest.TestCase):
    def runner(self, features=("similarity", "distance"), strategy=None):
        return FusionExperimentRunner(features, strategy or (lambda: MeanFusion(features)), lambda: ScoreNormalizer("standard"))

    def test_fusion_preserves_baselines_protocol_and_analytical_perfect_rankings(self):
        table = score_table()
        result = self.runner().run(table, "fused")
        self.assertEqual(result.table.folds, table.folds)
        self.assertEqual(result.table.records[:len(table.records)], table.records)
        for fold_id, state in result.models.items():
            self.assertFalse(set(state["train_work_ids"]) & set(state["test_work_ids"]))
            self.assertEqual(state["fusion"]["feature_order"], ["similarity", "distance"])
        report = RetrievalEvaluator().evaluate(RankingBuilder().build(result.table))
        fused = next(summary for summary in report.summaries if summary.branch == "fusion:mean")
        self.assertEqual(fused.metrics["map"], 1)
        self.assertEqual(fused.query_count, 8)

    def test_test_extremes_never_change_training_normalizer_or_training_fusion(self):
        table = score_table()
        before = self.runner().run(table, "before")
        changed = tuple(replace(record, score=replace(record.score, raw_score=1e9 + record.score.raw_score))
                        if record.fold_id == 0 and record.split == "test" else record for record in table.records)
        after = self.runner().run(replace(table, records=changed), "after")
        # Somente o identificador administrativo da execução muda.
        for state in before.models.values():
            state["training_experiment"] = "after"
        self.assertEqual(before.models, after.models)
        for first, second in zip(before.table.records, after.table.records):
            if first.fold_id == 0 and first.split == "train":
                self.assertEqual(first, second)

    def test_disabled_branch_is_removed_and_single_branch_is_supported(self):
        result = self.runner(("distance",)).run(score_table(), "single")
        self.assertEqual({record.branch for record in result.table.records}, {"distance", "fusion:mean"})
        for state in result.models.values():
            self.assertEqual(set(state["normalizers"]), {"distance"})
        with self.assertRaises(ValueError):
            self.runner(("missing",)).run(score_table(), "bad")

    def test_fused_values_match_independent_train_only_formula_for_all_pairs(self):
        table = score_table()
        records = tuple(replace(record, score=replace(record.score, raw_score=float(
            (index % 17) ** 2 + (100 if record.split == "test" else 0))))
                        for index, record in enumerate(table.records))
        table = replace(table, records=records)
        weights = {"similarity": .3, "distance": .7}
        result = self.runner(strategy=lambda: WeightedMeanFusion(tuple(weights), weights)).run(table, "independent")
        lookup = {(r.fold_id, r.split, r.branch, r.score.query_id, r.score.candidate_id): r for r in records}
        for fused in result.table.records:
            if fused.branch != "fusion:weighted_mean":
                continue
            expected = 0.0
            for name, weight in weights.items():
                direction = 1 if name == "similarity" else -1
                train = [direction * r.score.raw_score for r in records
                         if r.fold_id == fused.fold_id and r.split == "train" and r.branch == name]
                mean = sum(train) / len(train)
                std = (sum((value - mean) ** 2 for value in train) / len(train)) ** .5
                raw = lookup[fused.fold_id, fused.split, name, fused.score.query_id, fused.score.candidate_id].score.raw_score
                expected += weight * (direction * raw - mean) / std
            self.assertAlmostEqual(fused.score.raw_score, expected, places=12)

    def test_cross_list_without_training_is_rejected(self):
        table = score_table()
        tracks = sorted(table.folds[0].track_work_ids)
        queries, candidates = tuple(tracks[::2]), tuple(tracks[1::2])
        protocol = CrossListProtocol(queries, candidates, dict(table.folds[0].track_work_ids))
        # Folds originais não incluem pares entre partições; completar produto cartesiano explicitamente.
        template = table.records[0]
        records = []
        for query in queries:
            for candidate in candidates:
                qw, cw = protocol.track_work_ids[query], protocol.track_work_ids[candidate]
                records.append(replace(template, fold_id=0, split="test", query_work_id=qw, candidate_work_id=cw,
                                       label=int(qw == cw), gallery_size=4,
                                       score=replace(template.score, query_id=query, candidate_id=candidate)))
        cross = ScoreTable("cross", (), tuple(records), {}, protocol)
        with self.assertRaisesRegex(ValueError, "cross-list"):
            self.runner((template.branch,)).run(cross, "bad")

    def test_registry_extension_requires_no_runner_change(self):
        class CustomFusion(MeanFusion):
            name = "custom"
        with patch.dict(FUSION_REGISTRY, {"custom": CustomFusion}):
            config = FusionExperimentConfig("custom-exp", ("distance",), "identity", "custom", {})
            result = config.build().run(score_table(), "custom-exp")
            self.assertIn("fusion:custom", {record.branch for record in result.table.records})

    def test_weighted_equal_weights_matches_mean_and_input_order_is_irrelevant(self):
        table = score_table()
        mean = self.runner().run(table, "mean")
        features = ("similarity", "distance")
        weighted = self.runner(strategy=lambda: WeightedMeanFusion(features, dict.fromkeys(features, .5))).run(
            replace(table, records=tuple(reversed(table.records))), "weighted")
        def scores(result):
            return {(r.fold_id, r.split, r.score.query_id, r.score.candidate_id): r.score.raw_score
                    for r in result.table.records if r.branch.startswith("fusion:")}
        self.assertEqual(scores(mean), scores(weighted))


class FusionCLITest(unittest.TestCase):
    def test_yaml_validation_and_end_to_end_artifacts_without_audio(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source, config, output = directory / "source.parquet", directory / "config.yaml", directory / "output"
            ParquetScoreRepository().save(score_table(), source)
            original = source.read_bytes()
            config.write_text("experiment_id: integration\nbranches: [similarity, distance]\nnormalization: standard\nfusion:\n  strategy: mean\n")
            command = [sys.executable, str(root / "scripts/run_fusion.py"), str(source), str(config), "--output", str(output)]
            run = subprocess.run(command, capture_output=True, text=True, cwd=root)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(source.read_bytes(), original)
            table = ParquetScoreRepository().load(output / "scores.parquet")
            self.assertEqual(table.experiment_id, "integration")
            state = json.loads((output / "models/fold_0.json").read_text())
            self.assertEqual(state, table.metadata["fusion_models"]["0"])
            model = load_fold_model(output / "models/fold_0.json", ["similarity", "distance"])
            fused = next(r for r in table.records if r.fold_id == 0 and r.branch == "fusion:mean")
            self.assertAlmostEqual(model.predict_score(FusionInput(fused.score.query_id, fused.score.candidate_id,
                                                                 fused.score.metadata["raw_scores"])), fused.score.raw_score)
            with self.assertRaises(ValueError):
                load_fold_model(output / "models/fold_0.json", ["similarity"])
            self.assertTrue((output / "evaluation/rankings.parquet").exists())
            self.assertEqual(len(json.loads((output / "evaluation/metrics.json").read_text())["summaries"]), 3)
            again = subprocess.run(command, capture_output=True, text=True, cwd=root)
            self.assertNotEqual(again.returncode, 0)
            config.write_text(config.read_text().replace("strategy: mean", "strategy: unknown"))
            with self.assertRaisesRegex(ValueError, "desconhecida"):
                FusionExperimentConfig.load(config)


if __name__ == "__main__":
    unittest.main()
