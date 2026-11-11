"""Integração do composition root com componentes pequenos e áudio sintético."""

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import yaml

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments.builder import PipelineBuilder
from mirfusion.experiments.config import ExperimentConfig
from mirfusion.fusion import FUSION_REGISTRY, MeanFusion
from mirfusion.matching import CosineConfig, CosineSimilarityMatcher
from mirfusion.matching.registry import MATCHER_REGISTRY, MATCHER_CONFIG_REGISTRY
from mirfusion.preprocessing import AudioLoader
from mirfusion.preprocessing.experiment import ExperimentPreprocessor
from mirfusion.representations.registry import EXTRACTOR_REGISTRY, EXTRACTOR_CONFIG_REGISTRY
from mirfusion.storage import ParquetScoreRepository


@dataclass(frozen=True)
class FakeConfig:
    scale: float = 1.


class FakeExtractor:
    name = "fake_sequence"
    version = "1.0.0"
    calls = 0

    def __init__(self, config: FakeConfig) -> None:
        self.config = config

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact:
        type(self).calls += 1
        mean, std = float(np.abs(audio.samples).mean()), float(audio.samples.std())
        values = np.array([[1 + mean, 2 + std], [2 + std, 3 + mean]]) * self.config.scale
        return RepresentationArtifact(audio.track_id, self.name, self.version, values,
            hashlib.sha256(audio.samples.tobytes()).hexdigest(), audio.checksum,
            {"configuration": {"scale": self.config.scale}, "axes": ["coefficient", "frame"]})


class CountingReader:
    def __init__(self):
        self.calls = 0

    def load(self, track):
        self.calls += 1
        return AudioLoader().load(track)


class ExperimentPipelineTest(unittest.TestCase):
    def test_neural_branch_uses_registry_resolves_paths_and_invalidates_cache_on_model_change(self):
        from test_neural import FakeBackend
        config = deepcopy(self.document)
        config["representations"]["neural"] = {"extractor": {"type": "move_embedding",
            "params": {"model_dir": "weights"}}, "matcher": {"type": "squared_euclidean"}}
        backend = FakeBackend()
        with patch("mirfusion.representations.neural.move.MOVEBackend", return_value=backend) as factory:
            runner = self.build(config)
            self.assertEqual(factory.call_args.args[0].model_dir, str((self.root / "weights").resolve()))
            first = runner.run(self.root / "neural-first")
            self.assertIn("neural", first.metrics)
            self.assertIn("fusion:mean", first.metrics)
            second = self.build(config).run(self.root / "neural-cached")
            self.assertEqual(first.metrics, second.metrics)
            meta = json.loads((second.output_directory / "metadata.json").read_text())
            self.assertEqual(meta["extraction"], {"cache_hits": 48, "extracted": 0})
            backend.provenance = {**backend.provenance, "weights_sha256": "b" * 64}
            third = self.build(config).run(self.root / "neural-changed")
            meta = json.loads((third.output_directory / "metadata.json").read_text())
            self.assertEqual(meta["extraction"], {"cache_hits": 32, "extracted": 16})

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "audio"
        self.audio.mkdir()
        rows = []
        for work in range(8):
            for version in range(2):
                track_id = f"w{work}-v{version}"
                time = np.arange(512) / 8000
                signal = (.1 + .01 * work) * np.sin(2 * np.pi * (220 + 10 * work + version) * time)
                sf.write(self.audio / f"{track_id}.wav", signal, 8000)
                rows.append({"track_id": track_id, "work_id": f"w{work}", "path": f"{track_id}.wav"})
        (self.root / "manifest.json").write_text(json.dumps({"tracks": rows, "source": "synthetic", "dataset_version": "fixture-v1"}))
        component = {"enabled": True, "extractor": {"type": "fake", "params": {"scale": 1.}},
                     "matcher": {"type": "cosine", "params": {"pooling": "mean"}}}
        self.document = {"experiment": {"name": "fixture", "seed": 42},
            "dataset": {"name": "manifest", "root": "audio", "params": {"manifest_path": "manifest.json"}},
            "representations": {"first": component, "second": deepcopy(component), "disabled": {"enabled": False}},
            "protocol": {"n_splits": 2}, "storage": {"cache_dir": "cache", "results_dir": "results"},
            "fusion": {"strategy": "mean"}}
        self.document["representations"]["second"]["extractor"]["params"]["scale"] = 2.
        self.patches = [patch.dict(EXTRACTOR_REGISTRY, {"fake": FakeExtractor}),
                        patch.dict(EXTRACTOR_CONFIG_REGISTRY, {"fake": FakeConfig})]
        for patched in self.patches:
            patched.start()
            self.addCleanup(patched.stop)
        FakeExtractor.calls = 0

    def build(self, document=None):
        return PipelineBuilder(ExperimentConfig.from_dict(document or self.document, self.root)).build()

    def test_yaml_builds_complete_pipeline_and_persists_replayable_configuration(self):
        config = self.root / "experiment.yaml"
        config.write_text(yaml.safe_dump(self.document))
        runner = PipelineBuilder(ExperimentConfig.load(config)).build()
        self.assertEqual([b.name for b in runner.pipeline.branches], ["first", "second"])
        self.assertEqual(runner.pipeline.dependencies["fusion"], ["match:first", "match:second"])
        result = runner.run(self.root / "run")
        self.assertEqual(FakeExtractor.calls, 32)
        self.assertEqual(set(result.metrics), {"first", "second", "fusion:mean"})
        for name in ("config.yaml", "metadata.json", "manifest.json", "representation_manifest.json", "raw_scores.parquet",
                     "scores.parquet", "models/fold_0.json", "evaluation/rankings.parquet", "evaluation/metrics.json"):
            self.assertTrue((result.output_directory / name).is_file(), name)
        saved = json.loads((result.output_directory / "manifest.json").read_text())
        self.assertEqual(saved["source"], "synthetic")
        self.assertEqual(saved["dataset_version"], "fixture-v1")
        self.assertTrue(all(len(t["checksum"]) == 64 for t in saved["tracks"]))
        replay = PipelineBuilder(ExperimentConfig.load(result.output_directory / "config.yaml")).build()
        self.assertEqual(replay.pipeline.manifest, runner.pipeline.manifest)
        self.assertEqual(replay.pipeline.configuration, runner.pipeline.configuration)
        with self.assertRaises(FileExistsError):
            runner.run(result.output_directory)

    def test_cache_reuses_features_across_fusion_and_matcher_changes_but_not_preprocessing_or_audio(self):
        first = self.build().run(self.root / "first")
        config = deepcopy(self.document)
        config["fusion"] = {"strategy": "weighted_mean", "params": {"weights": {"first": .3, "second": .7}}}
        config["representations"]["first"]["matcher"] = {"type": "dtw"}
        runner = self.build(config)
        reader = CountingReader()
        runner = type(runner)(replace(runner.pipeline, audio_reader=reader))
        second = runner.run(self.root / "second")
        self.assertEqual(reader.calls, 0)
        self.assertEqual(FakeExtractor.calls, 32)
        second_meta = json.loads((second.output_directory / "metadata.json").read_text())
        self.assertEqual(second_meta["extraction"], {"cache_hits": 32, "extracted": 0})
        config["preprocessing"] = {"normalize_amplitude": True}
        self.build(config).run(self.root / "changed-preprocessing")
        self.assertEqual(FakeExtractor.calls, 64)
        sf.write(self.audio / "w0-v0.wav", np.linspace(-.1, .2, 512), 8000)
        self.build().run(self.root / "changed-audio")
        self.assertEqual(FakeExtractor.calls, 66)
        self.assertTrue(first.score_artifact_path.is_file())

    def test_disabled_branches_and_no_fusion_evaluate_single_representation_and_requested_metrics(self):
        config = deepcopy(self.document)
        config["representations"]["second"] = {"enabled": False}
        config["fusion"] = None
        config["evaluation"] = {"metrics": ["map", "recall_at_1"]}
        result = self.build(config).run(self.root / "single")
        self.assertEqual(set(result.metrics), {"first"})
        self.assertEqual(set(result.metrics["first"]), {"map", "recall_at_1"})
        self.assertIsNone(result.model_artifact_path)
        self.assertEqual(FakeExtractor.calls, 16)
        self.assertFalse((result.output_directory / "models").exists())
        config["representations"]["first"]["enabled"] = False
        with self.assertRaises(ValueError):
            self.build(config)

    def test_registry_extensions_require_no_builder_or_runner_modifications(self):
        class AnotherExtractor(FakeExtractor):
            name = "another"
        class AnotherMatcher(CosineSimilarityMatcher):
            name = "another-matcher"
        class AnotherFusion(MeanFusion):
            name = "another-fusion"
        config = deepcopy(self.document)
        config["representations"] = {"custom": {"extractor": {"type": "another"},
            "matcher": {"type": "another-matcher", "params": {"pooling": "mean"}}}}
        config["fusion"] = {"strategy": "another-fusion"}
        with patch.dict(EXTRACTOR_REGISTRY, {"another": AnotherExtractor}), patch.dict(EXTRACTOR_CONFIG_REGISTRY, {"another": FakeConfig}), \
             patch.dict(MATCHER_REGISTRY, {"another-matcher": AnotherMatcher}), patch.dict(MATCHER_CONFIG_REGISTRY, {"another-matcher": CosineConfig}), \
             patch.dict(FUSION_REGISTRY, {"another-fusion": AnotherFusion}):
            result = self.build(config).run(self.root / "custom")
        self.assertEqual(set(result.metrics), {"custom", "fusion:another-fusion"})

    def test_builder_constructs_all_traditional_branches_and_nested_beat_chroma_parameters(self):
        config = deepcopy(self.document)
        config["fusion"] = None
        config["representations"] = {
            "mfcc": {"extractor": {"type": "mfcc"}, "matcher": {"type": "cosine", "params": {"pooling": "mean"}}},
            "chroma": {"extractor": {"type": "chroma_cqt"}, "matcher": {"type": "dtw"}},
            "ssm": {"extractor": {"type": "mfcc_ssm", "params": {"tempo_biases": [120.]}},
                    "matcher": {"type": "ssm_local_alignment"}},
            "temporal": {"extractor": {"type": "beat_chroma_cqt", "params": {
                "chroma": {"n_octaves": 2}, "tempo_biases": [120.]}}, "matcher": {"type": "chroma_local_alignment"}},
        }
        runner = self.build(config)
        self.assertEqual(len(runner.pipeline.branches), 4)
        temporal = runner.pipeline.branches[-1]
        self.assertEqual(temporal.extractor.config.chroma.n_octaves, 2)
        self.assertEqual(temporal.extractor.config.tempo_biases, (120.,))
        self.assertEqual(runner.pipeline.configuration["representations"]["mfcc"]["extractor"]["params"]["n_fft"], 2048)
        self.assertEqual(FakeExtractor.calls, 0)

    def test_invalid_components_and_parameters_fail_before_dataset_or_extraction(self):
        documents = []
        for part, key, value in (("extractor", "type", "unknown"), ("matcher", "type", "unknown"),
                                 ("extractor", "params", {"unknown": 1}), ("matcher", "params", {"unknown": 1})):
            config = deepcopy(self.document)
            config["representations"]["first"][part][key] = value
            documents.append(config)
        for overrides in ({"fusion": {"strategy": "unknown"}}, {"evaluation": {"metrics": ["accuracy"]}},
                          {"score_processing": {"normalization": {"type": "unknown"}}}):
            documents.append({**deepcopy(self.document), **overrides})
        for document in documents:
            document["dataset"]["root"] = "does-not-exist"
            with self.subTest(document=document), self.assertRaises(ValueError):
                self.build(document)
        self.assertEqual(FakeExtractor.calls, 0)

    def test_failure_cleans_only_new_run_and_keeps_valid_cache(self):
        class FailingScoreRepository:
            def save(self, *args):
                raise RuntimeError("write failed")
        runner = self.build()
        runner = type(runner)(replace(runner.pipeline, score_repository=FailingScoreRepository()))
        output = self.root / "failed"
        with self.assertRaisesRegex(RuntimeError, "write failed"):
            runner.run(output)
        self.assertFalse(output.exists())
        self.assertEqual(FakeExtractor.calls, 32)
        self.build().run(self.root / "retry")
        self.assertEqual(FakeExtractor.calls, 32)
        self.assertTrue((self.root / "retry/metadata.json").exists())

    def test_logistic_selection_and_separate_raw_scores_preserve_external_protocol(self):
        config = deepcopy(self.document)
        config["fusion"] = {"strategy": "logistic_regression", "params": {"random_state": 42},
            "selection": {"n_splits": 2, "seed": 42, "param_grid": {"C": [.1, 1.]}}}
        result = self.build(config).run(self.root / "logistic")
        self.assertIn("fusion:logistic_regression", result.metrics)
        self.assertTrue((result.model_artifact_path / "fold_0.joblib").exists())
        repo = ParquetScoreRepository()
        raw = repo.load(result.output_directory / "raw_scores.parquet")
        fused = repo.load(result.score_artifact_path)
        self.assertEqual(raw.folds, fused.folds)
        self.assertEqual({r.branch for r in raw.records}, {"first", "second"})
        for state in fused.metadata["fusion_models"].values():
            outer_test = set(state["test_work_ids"])
            for trial in state["selection"]["trials"]:
                for inner in trial["folds"]:
                    assignments = inner["protocol"]["track_work_ids"]
                    self.assertFalse(outer_test & set(assignments.values()))

    def test_corrupt_cache_fails_without_silent_recomputation(self):
        result = self.build().run(self.root / "valid")
        manifest = json.loads((result.output_directory / "representation_manifest.json").read_text())
        key = manifest["first"]["w0-v0"]["cache_key"]
        path = self.root / "cache" / key / "values.npy"
        with path.open("ab") as stream:
            stream.write(b"corrupted")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            self.build().run(self.root / "bad-cache")
        self.assertFalse((self.root / "bad-cache").exists())
        self.assertEqual(FakeExtractor.calls, 32)

    def test_audio_changed_after_build_is_rejected_even_with_populated_cache(self):
        self.build().run(self.root / "previous")
        runner = self.build()
        sf.write(self.audio / "w0-v0.wav", np.linspace(-.2, .3, 512), 8000)
        with self.assertRaisesRegex(ValueError, "Áudio alterado"):
            runner.run(self.root / "stale-plan")
        self.assertFalse((self.root / "stale-plan").exists())
        self.assertEqual(FakeExtractor.calls, 32)

    def test_wrong_extractor_identity_is_rejected_before_caching(self):
        class WrongExtractor(FakeExtractor):
            def extract(self, audio):
                return replace(super().extract(audio), track_id="wrong-track")
        with patch.dict(EXTRACTOR_REGISTRY, {"fake": WrongExtractor}):
            with self.assertRaisesRegex(ValueError, "Identidade"):
                self.build().run(self.root / "wrong-identity")
        self.assertFalse((self.root / "wrong-identity").exists())
        self.assertFalse((self.root / "cache").exists())

    def test_general_cli_executes_real_mfcc_and_chroma_on_small_wavs(self):
        config = deepcopy(self.document)
        for name in ("first", "second"):
            config["representations"][name] = {"extractor": {"type": "mfcc", "params": {
                "n_mfcc": 4, "n_mels": 8, "n_fft": 128, "hop_length": 64}},
                "matcher": {"type": "cosine", "params": {"pooling": "mean"}}}
        # Longer signals support a CQT with two octaves at the native 8 kHz.
        for path in self.audio.glob("*.wav"):
            signal, sr = sf.read(path)
            sf.write(path, np.tile(signal, 8), sr)
        config["representations"]["second"]["extractor"] = {"type": "chroma_cqt", "params": {"n_octaves": 2}}
        path = self.root / "experiment.yaml"
        path.write_text(yaml.safe_dump(config))
        root = Path(__file__).resolve().parents[1]
        run = subprocess.run([sys.executable, str(root / "scripts/run_experiment.py"), str(path),
                              "--output", str(self.root / "cli")], cwd=root, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue((self.root / "cli/evaluation/metrics.json").exists())


class ExperimentConfigurationTest(unittest.TestCase):
    def test_strict_types_unknown_keys_and_paths(self):
        minimal = {"experiment": {"name": "test"}, "dataset": {"name": "covers80", "root": "data"},
                   "representations": {"mfcc": {"extractor": {"type": "mfcc"}, "matcher": {"type": "dtw"}}}}
        for overrides in ({"unknown": True}, {"protocol": {"n_splits": True}},
                          {"preprocessing": {"sample_rate": True}}, {"preprocessing": {"duration_seconds": float('nan')}},
                          {"preprocessing": {"mono": 1}}, {"evaluation": {"metrics": ["map", "map"]}},
                          {"experiment": {"name": "../outside"}}, {"dataset": {"name": "covers80", "root": "data", "max_works": 1}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                ExperimentConfig.from_dict({**minimal, **overrides}, Path("/tmp/configs"))
        parsed = ExperimentConfig.from_dict(minimal, Path("/tmp/configs"))
        self.assertEqual(parsed.dataset_root, Path("/tmp/configs/data").resolve())

    def test_resampling_preserves_frequency_and_channels_and_crops_before_processing(self):
        sr = 8000
        signal = np.sin(2 * np.pi * 500 * np.arange(sr) / sr)
        audio = AudioArtifact("t", np.column_stack([signal, signal * .5]), sr, Path("audio"), "checksum")
        prepared = ExperimentPreprocessor(mono=False, sample_rate=12000, duration_seconds=.5).process(audio)
        self.assertEqual(prepared.sample_rate, 12000)
        self.assertEqual(prepared.samples.shape, (6000, 2))
        frequencies = np.fft.rfftfreq(6000, 1 / 12000)
        self.assertEqual(frequencies[np.argmax(np.abs(np.fft.rfft(prepared.samples[:, 0])))], 500)
        self.assertTrue(np.allclose(prepared.samples[:, 1], .5 * prepared.samples[:, 0]))
        self.assertEqual(prepared.checksum, audio.checksum)
        self.assertEqual(audio.samples.shape, (8000, 2))
        with self.assertRaises(ValueError):
            ExperimentPreprocessor(duration_seconds=1e-9).process(audio)

    def test_duplicate_yaml_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.yaml"
            path.write_text("experiment:\n  name: first\n  name: second\n")
            with self.assertRaisesRegex(ValueError, "duplicada"):
                ExperimentConfig.load(path)

    def test_metric_selection_does_not_accept_unsupported_names(self):
        with self.assertRaises(ValueError):
            RetrievalEvaluator(metrics=["accuracy"])
