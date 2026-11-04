"""Normaliza e funde scores em CV agrupada, preservando os baselines."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import joblib
import sklearn
import numpy as np
import pyarrow
import yaml

from mirfusion.domain.models import FusionInput
from mirfusion.fusion import load_fold_model
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments.fusion_config import FusionExperimentConfig
from mirfusion.orchestration.checkpoints import file_hash
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import FilesystemEvaluationRepository, ParquetScoreRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Escolha um diretório de saída novo.")
    config = FusionExperimentConfig.load(args.config)
    runner = config.build()
    root = Path(__file__).resolve().parents[1]
    source_files = [*sorted((root / "src/mirfusion").rglob("*.py")), Path(__file__).resolve(), root / "pyproject.toml"]
    source_hashes = {str(path.relative_to(root)): file_hash(path) for path in source_files}
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Hash e leitura do mesmo snapshot; alterações da origem não trocam o input.
    with tempfile.TemporaryDirectory() as temporary:
        snapshot = Path(temporary) / "scores.parquet"
        shutil.copyfile(args.scores, snapshot)
        checksum = file_hash(snapshot)
        table = ParquetScoreRepository().load(snapshot)
    result = runner.run(table, config.experiment_id)
    report = RetrievalEvaluator().evaluate(RankingBuilder().build(result.table))
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False).stdout.strip())
    provenance = {"source_scores": str(args.scores.resolve()), "source_scores_sha256": checksum,
                  "configuration": asdict(config), "source_metadata": table.metadata,
                  "folds": [fold.to_dict() for fold in table.folds], "git_commit": revision,
                  "git_dirty": dirty, "source_hashes": source_hashes,
                  "versions": {"python": sys.version, "numpy": np.__version__, "pyarrow": pyarrow.__version__, "pyyaml": yaml.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
                  "created_at": datetime.now(timezone.utc).isoformat()}
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        for source in source_files:
            relative = str(source.relative_to(root))
            target = args.output / "source_snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if file_hash(target) != source_hashes[relative]:
                raise RuntimeError("Código alterado durante a execução; repita em saída nova.")
        (args.output / "config.json").write_text(json.dumps(asdict(config), indent=2, allow_nan=False) + "\n")
        (args.output / "metadata.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
        models = args.output / "models"
        models.mkdir()
        for fold, state in result.models.items():
            (models / f"fold_{fold}.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
            if "fitted" in state["fusion"]:
                with (models / f"fold_{fold}.joblib").open("xb") as stream:
                    joblib.dump(state, stream)
                restored_model = load_fold_model(models / f"fold_{fold}.joblib", config.branches)
                for record in result.table.records:
                    if str(record.fold_id) == fold and record.branch.startswith("fusion:"):
                        raw = FusionInput(record.score.query_id, record.score.candidate_id, record.score.metadata["raw_scores"])
                        if restored_model.predict_score(raw) != record.score.raw_score:
                            raise RuntimeError("Modelo recarregado diverge dos scores persistidos.")
        ParquetScoreRepository().save(result.table, args.output / "scores.parquet")
        restored = ParquetScoreRepository().load(args.output / "scores.parquet")
        if restored.records != result.table.records:
            raise RuntimeError("Scores relidos divergem da fusão.")
        FilesystemEvaluationRepository().save(report, args.output / "evaluation", provenance)
    except BaseException:
        shutil.rmtree(args.output)
        raise
    logging.info("fusion_completed experiment=%s queries=%d output=%s", config.experiment_id, len(report.queries), args.output)


if __name__ == "__main__":
    main()
