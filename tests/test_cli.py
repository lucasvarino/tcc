"""Interface unificada, compatibilidade e execução fora do checkout."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
import yaml

from mirfusion.experiments.fusion_config import FusionExperimentConfig
from mirfusion.storage import ParquetScoreRepository
from test_evaluation import score_table


class UnifiedCLITest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = Path(__file__).resolve().parents[1]
        self.scores = self.root / "scores.parquet"
        ParquetScoreRepository().save(score_table(), self.scores)
        self.fusion_config = self.root / "fusion.yaml"
        self.fusion_config.write_text("experiment_id: cli-test\nbranches: [similarity, distance]\nnormalization: standard\nfusion:\n  strategy: mean\n")

    def cli(self, *arguments, environment=None):
        return subprocess.run([sys.executable, "-m", "mirfusion", *map(str, arguments)], cwd=self.root,
                              env=environment, capture_output=True, text=True)

    def experiment_config(self):
        audio = self.root / "audio"
        audio.mkdir()
        tracks = []
        for work in range(4):
            for variant in range(2):
                track = f"w{work}-v{variant}"
                time = np.arange(4096) / 8000
                sf.write(audio / f"{track}.wav", .2 * np.sin(2 * np.pi * (69 + work * 4 + variant) * time), 8000)
                tracks.append({"track_id": track, "work_id": str(work), "path": f"{track}.wav"})
        (self.root / "manifest.json").write_text(json.dumps({"tracks": tracks}))
        document = {"experiment": {"name": "cli-experiment"},
            "dataset": {"name": "manifest", "root": "audio", "params": {"manifest_path": "manifest.json"}},
            "protocol": {"n_splits": 2}, "storage": {"cache_dir": "cache", "results_dir": "results"},
            "representations": {
                "mfcc": {"extractor": {"type": "mfcc", "params": {"n_mfcc": 4, "n_mels": 8, "n_fft": 128, "hop_length": 64}},
                         "matcher": {"type": "cosine", "params": {"pooling": "mean"}}},
                "chroma": {"extractor": {"type": "chroma_cqt", "params": {"n_octaves": 2}},
                           "matcher": {"type": "cosine", "params": {"pooling": "mean"}}}}}
        config = self.root / "experiment.yaml"
        config.write_text(yaml.safe_dump(document))
        return config

    def test_help_version_and_parser_failures(self):
        for args in (("--help",), ("experiment", "run", "--help"), ("fusion", "run", "--help"),
                     ("ablation", "run", "--help"), ("evaluate", "--help")):
            with self.subTest(args=args):
                run = self.cli(*args)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("usage: mirfusion", run.stdout)
        version = self.cli("--version")
        self.assertEqual(version.returncode, 0)
        self.assertTrue(version.stdout.startswith("mirfusion "))
        for args in ((), ("experiment",), ("fusion", "run", self.scores, self.fusion_config),
                     ("evaluate", self.scores, "--output", self.root / "out", "--split", "invalid")):
            self.assertEqual(self.cli(*args).returncode, 2)
        probe = 'import sys\nfrom mirfusion.cli.main import main\ntry: main(["--help"])\nexcept SystemExit: pass\nassert "numpy" not in sys.modules and "librosa" not in sys.modules\n'
        run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=self.root)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_fusion_command_preserves_legacy_scores_and_saved_config_is_replayable(self):
        output = self.root / "fusion"
        before = self.scores.read_bytes()
        run = self.cli("fusion", "run", self.scores, self.fusion_config, "--output", output)
        self.assertEqual(run.returncode, 0, run.stderr)
        legacy = self.root / "legacy-fusion"
        old = subprocess.run([sys.executable, str(self.project / "scripts/run_fusion.py"), str(self.scores),
            str(self.fusion_config), "--output", str(legacy)], capture_output=True, text=True, cwd=self.root)
        self.assertEqual(old.returncode, 0, old.stderr)
        repo = ParquetScoreRepository()
        self.assertEqual(repo.load(output / "scores.parquet").records, repo.load(legacy / "scores.parquet").records)
        self.assertEqual(self.scores.read_bytes(), before)
        self.assertEqual(FusionExperimentConfig.load(output / "config.yaml"), FusionExperimentConfig.load(self.fusion_config))
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(metadata["source_scores_sha256"], hashlib.sha256(before).hexdigest())
        self.assertTrue((output / "source_snapshot/src/mirfusion/cli/fusion.py").is_file())
        unchanged = (output / "metadata.json").read_bytes()
        again = self.cli("fusion", "run", self.scores, self.fusion_config, "--output", output)
        self.assertEqual(again.returncode, 2)
        self.assertEqual((output / "metadata.json").read_bytes(), unchanged)

    def test_evaluation_supports_explicit_split_and_defaults_to_test(self):
        for split in (None, "train"):
            output = self.root / (split or "default")
            arguments = ["evaluate", self.scores, "--output", output]
            if split is not None:
                arguments.extend(["--split", split])
            run = self.cli(*arguments)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads((output / "metrics.json").read_text())
            self.assertEqual({s["split"] for s in report["summaries"]}, {split or "test"})
            self.assertEqual(report["provenance"]["source_scores_sha256"], hashlib.sha256(self.scores.read_bytes()).hexdigest())

    def test_configuration_errors_are_readable_and_debug_preserves_tracebacks(self):
        invalid = self.root / "invalid.yaml"
        invalid.write_text("experiment: [unterminated\n")
        run = self.cli("experiment", "run", invalid)
        self.assertEqual(run.returncode, 2)
        self.assertNotIn("Traceback", run.stderr)
        self.assertIn("--debug", run.stderr)
        debug = self.cli("--debug", "experiment", "run", invalid)
        self.assertNotEqual(debug.returncode, 0)
        self.assertIn("Traceback", debug.stderr)
        missing = self.cli("evaluate", self.root / "missing.parquet", "--output", self.root / "absent")
        self.assertEqual(missing.returncode, 2)
        self.assertFalse((self.root / "absent").exists())

    def test_installed_layout_runs_experiment_ablation_and_fusion_without_checkout_scripts(self):
        # Simula o conteúdo do wheel: somente o pacote, sem src/, scripts/ ou pyproject.
        installed = self.root / "installed"
        shutil.copytree(self.project / "src/mirfusion", installed / "mirfusion", ignore=shutil.ignore_patterns("__pycache__"))
        environment = {**os.environ, "PYTHONPATH": str(installed)}
        config = self.experiment_config()
        experiment = self.root / "installed-experiment"
        run = self.cli("experiment", "run", config, "--output", experiment, environment=environment)
        self.assertEqual(run.returncode, 0, run.stderr)
        metadata = json.loads((experiment / "metadata.json").read_text())
        self.assertEqual(metadata["status"], "completed")
        self.assertTrue((experiment / "source_snapshot/mirfusion/cli/main.py").is_file())
        self.assertIsNone(metadata["git_commit"])
        study = {"study": {"name": "cli-ablation"}, "source": {"experiment": str(config)},
            "ablation": {"representations": ["mfcc", "chroma"], "fusion_strategies": ["mean"]}}
        study_config = self.root / "study.yaml"
        study_config.write_text(yaml.safe_dump(study))
        ablation = self.root / "installed-ablation"
        run = self.cli("ablation", "run", study_config, "--output", ablation, environment=environment)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads((ablation / "metadata.json").read_text())["condition_count"], 3)
        source_meta = json.loads((ablation / "source/metadata.json").read_text())
        self.assertEqual(source_meta["extraction"], {"cache_hits": 16, "extracted": 0})
        run = self.cli("fusion", "run", self.scores, self.fusion_config, "--output", self.root / "installed-fusion", environment=environment)
        self.assertEqual(run.returncode, 0, run.stderr)
