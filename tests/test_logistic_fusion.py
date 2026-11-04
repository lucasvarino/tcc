from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from mirfusion.domain.models import FusionInput, SimilarityScore, Track
from mirfusion.experiments.scores import ScoreDatasetBuilder
from mirfusion.experiments.splitting import grouped_kfold
from mirfusion.experiments.fusion_config import FusionExperimentConfig
from mirfusion.fusion import LogisticRegressionFusion, load_fold_model, load_fusion
from mirfusion.storage import ParquetScoreRepository


def table_fixture():
    tracks = [Track(f"w{w}-v{v}", Path("unused"), f"w{w}") for w in range(8) for v in range(2)]
    works = {t.track_id: t.work_id for t in tracks}
    def loader(q, c):
        positive = works[q] == works[c]
        noise = ((int(q[1]) * 7 + int(c[1]) * 3) % 11) / 11
        return SimilarityScore(q, c, "fixed", "cosine", .7 * positive + noise, True)
    return ScoreDatasetBuilder().build_from_scores("fixture", grouped_kfold(tracks, 2), {"a": loader})


def config():
    return FusionExperimentConfig("nested", ("a",), "standard", "logistic_regression", {"random_state": 7},
                                  {"n_splits": 2, "seed": 9, "param_grid": {"C": [.1, 1.]}})


class LogisticTest(unittest.TestCase):
    def test_matches_sklearn_and_sigmoid_and_roundtrips_both_formats(self):
        inputs = [FusionInput(str(i), "candidate", {"b": y, "a": x})
                  for i, (x, y) in enumerate([(-2, 1), (-1, 2), (1, 1), (2, 2)])]
        labels = np.array([0, 0, 1, 1])
        strategy = LogisticRegressionFusion(["a", "b"], C=.5)
        strategy.fit(inputs, labels)
        reference = LogisticRegression(C=.5, max_iter=1000, random_state=42).fit(
            [[input.scores["a"], input.scores["b"]] for input in inputs], labels)
        expected = reference.predict_proba([[1, 1]])[0, 1]
        self.assertAlmostEqual(strategy.predict_score(inputs[2]), expected, places=14)
        state = strategy.state()
        self.assertAlmostEqual(expected, expit(sum(state["fitted"]["coefficients"]) + state["fitted"]["intercept"]), places=14)
        with tempfile.TemporaryDirectory() as temp:
            binary, metadata = Path(temp) / "model.joblib", Path(temp) / "model.json"
            strategy.save(binary)
            metadata.write_text(json.dumps(state))
            for path in (binary, metadata):
                self.assertEqual(load_fusion(path, ["b", "a"]).predict_score(inputs[2]), strategy.predict_score(inputs[2]))
                with self.assertRaises(ValueError):
                    load_fusion(path, ["a"])
            with self.assertRaises(FileExistsError):
                strategy.save(binary)
        corrupted = strategy.state()
        corrupted["fitted"]["coefficients"] = [np.nan, 1]
        with self.assertRaises(ValueError):
            LogisticRegressionFusion.from_state(corrupted)

    def test_invalid_parameters_classes_features_and_unfitted(self):
        for params in ({"C": 0}, {"C": True}, {"C": np.inf}, {"max_iter": 0}, {"random_state": -1}, {"class_weight": "bad"}):
            with self.assertRaises(ValueError):
                LogisticRegressionFusion(["a"], **params)
        strategy = LogisticRegressionFusion(["a"])
        inputs = [FusionInput("q", "c", {"a": 1})]
        for labels in ([0], [2], [], [0, 1]):
            with self.assertRaises(ValueError):
                strategy.fit(inputs, np.array(labels))
        with self.assertRaises(ValueError):
            strategy.predict_score(inputs[0])
        with self.assertRaises(ValueError):
            strategy.state()
        with self.assertRaises(ValueError):
            strategy.fit(inputs + [FusionInput("q", "d", {"b": 0})], np.array([0, 1]))

    def test_nonconvergence_fails_before_model_can_be_persisted(self):
        from sklearn.exceptions import ConvergenceWarning
        strategy = LogisticRegressionFusion(["a"], max_iter=1)
        inputs = [FusionInput(str(i), "candidate", {"a": float(i)}) for i in range(20)]
        with self.assertRaises(ConvergenceWarning):
            strategy.fit(inputs, np.array([0] * 10 + [1] * 10))
        with self.assertRaises(ValueError):
            strategy.state()


class NestedTest(unittest.TestCase):
    def test_outer_test_changes_cannot_change_selection_or_any_fitted_state(self):
        table = table_fixture()
        before = config().build().run(table, "nested")
        changed = tuple(replace(r, score=replace(r.score, raw_score=r.score.raw_score + 1000))
                        if r.fold_id == 0 and r.split == "test" else r for r in table.records)
        after = config().build().run(replace(table, records=changed), "nested")
        self.assertEqual(before.models, after.models)
        self.assertEqual([r for r in before.table.records if r.fold_id == 0 and r.split == "train"],
                         [r for r in after.table.records if r.fold_id == 0 and r.split == "train"])

    def test_inner_protocol_normalizers_and_predictions_are_independently_reproduced(self):
        table = table_fixture()
        result = config().build().run(table, "nested")
        for outer in table.folds:
            state = result.models[str(outer.fold_id)]
            outer_test_works = {outer.track_work_ids[t] for t in outer.test.track_ids}
            selection = state["selection"]
            self.assertEqual(selection["selected_index"], max(range(2), key=lambda i: selection["trials"][i]["map"]))
            for trial in selection["trials"]:
                total_ap, count = 0, 0
                for inner in trial["folds"]:
                    protocol = inner["protocol"]
                    train, validation = set(protocol["train"]), set(protocol["test"])
                    self.assertEqual(train | validation, set(outer.train.track_ids))
                    train_works = {outer.track_work_ids[t] for t in train}
                    val_works = {outer.track_work_ids[t] for t in validation}
                    self.assertFalse(train_works & val_works)
                    self.assertFalse((train_works | val_works) & outer_test_works)
                    rows = [r for r in table.records if r.fold_id == outer.fold_id and r.split == "train"
                            and r.score.query_id in train and r.score.candidate_id in train]
                    values = np.array([r.score.raw_score for r in rows])
                    normalizer = inner["normalizers"]["a"]
                    self.assertAlmostEqual(normalizer["offset"], values.mean())
                    self.assertAlmostEqual(normalizer["scale"], values.std())
                    self.assertEqual(normalizer["training_count"], len(train) * (len(train) - 1))
                    model = LogisticRegression(C=trial["parameters"]["C"], random_state=7, max_iter=1000).fit(
                        ((values - values.mean()) / values.std()).reshape(-1, 1), [r.label for r in rows])
                    aps = []
                    for q in sorted(validation):
                        candidates = sorted([r for r in table.records if r.fold_id == outer.fold_id and r.split == "train"
                                             and r.score.query_id == q and r.score.candidate_id in validation], key=lambda r: r.score.candidate_id)
                        predictions = model.predict_proba(np.array([(r.score.raw_score - values.mean()) / values.std()
                                                                    for r in candidates]).reshape(-1, 1))[:, 1]
                        ranking = sorted(zip(predictions, candidates), key=lambda item: (-item[0], item[1].score.candidate_id))
                        relevant = [i for i, (_, r) in enumerate(ranking, 1) if r.label]
                        aps.append(sum(i / rank for i, rank in enumerate(relevant, 1)) / len(relevant))
                    self.assertAlmostEqual(inner["map"], np.mean(aps))
                    self.assertEqual(inner["gallery_size"], len(validation) - 1)
                    total_ap += sum(aps)
                    count += len(aps)
                self.assertAlmostEqual(trial["map"], total_ap / count)

    def test_selection_chooses_better_retrieval_candidate_and_rejects_prefitted_fusion_scores(self):
        table = table_fixture()
        records = []
        for record in table.records:
            records.append(replace(record, score=replace(record.score, raw_score=float(record.label))))
            records.append(replace(record, branch="b", score=replace(record.score, raw_score=float(1 - record.label))))
        table = replace(table, records=tuple(records))
        selection = {"n_splits": 2, "seed": 9,
                     "param_grid": {"weights": [{"a": 0., "b": 1.}, {"a": 1., "b": 0.}]}}
        configuration = FusionExperimentConfig("weighted-selection", ("a", "b"), "standard", "weighted_mean",
                                               {"weights": {"a": .5, "b": .5}}, selection)
        result = configuration.build().run(table, "selected")
        for state in result.models.values():
            self.assertEqual(state["selection"]["selected_index"], 1)
            self.assertLess(state["selection"]["trials"][0]["map"], 1.)
            self.assertEqual(state["selection"]["trials"][1]["map"], 1.)
        invalid = replace(table, records=tuple(replace(r, score=replace(r.score, representation="score_fusion"))
                                               for r in table.records))
        with self.assertRaisesRegex(ValueError, "componentes fixos"):
            configuration.build().run(invalid, "bad")

    def test_fixed_logistic_parameters_need_no_inner_selection(self):
        result = replace(config(), selection=None).build().run(table_fixture(), "fixed")
        self.assertTrue(all("selection" not in state for state in result.models.values()))
        self.assertEqual(result.table.metadata["weight_selection"], "fixed_configuration_no_test_tuning")

    def test_invalid_grid_and_insufficient_training_works_fail_before_fit(self):
        from test_evaluation import score_table
        with self.assertRaisesRegex(ValueError, "duas obras"):
            replace(config(), branches=("similarity",)).build().run(score_table(), "bad")
        for selection in ({}, {"n_splits": 2, "seed": 1, "param_grid": {"C": []}},
                          {"n_splits": 2, "seed": 1, "param_grid": {"C": [-1]}},
                          {"n_splits": 2, "seed": 1, "param_grid": {"unknown": [1]}}):
            with self.assertRaises(ValueError):
                replace(config(), selection=selection).build()

    def test_cli_persists_and_reloads_learned_models_and_same_gallery(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            ParquetScoreRepository().save(table_fixture(), temp / "scores.parquet")
            (temp / "config.yaml").write_text('experiment_id: cli\nbranches: [a]\nnormalization: standard\nfusion:\n  strategy: logistic_regression\nselection:\n  n_splits: 2\n  seed: 9\n  param_grid:\n    C: [0.1, 1.0]\n')
            run = subprocess.run([sys.executable, str(root / "scripts/run_fusion.py"), str(temp / "scores.parquet"),
                                  str(temp / "config.yaml"), "--output", str(temp / "output")], cwd=root, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            table = ParquetScoreRepository().load(temp / "output/scores.parquet")
            for fold in table.folds:
                binary = load_fold_model(temp / f"output/models/fold_{fold.fold_id}.joblib", ["a"])
                metadata = load_fold_model(temp / f"output/models/fold_{fold.fold_id}.json", ["a"])
                for record in table.records:
                    if record.fold_id == fold.fold_id and record.branch == "fusion:logistic_regression":
                        input = FusionInput(record.score.query_id, record.score.candidate_id, record.score.metadata["raw_scores"])
                        self.assertEqual(binary.predict_score(input), record.score.raw_score)
                        self.assertEqual(metadata.predict_score(input), record.score.raw_score)
                        self.assertEqual(record.gallery_size, len(getattr(fold, record.split).track_ids) - 1)
            provenance = json.loads((temp / "output/metadata.json").read_text())
            self.assertIn("scikit-learn", provenance["versions"])
