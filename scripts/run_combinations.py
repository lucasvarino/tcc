"""Compara quatro branches tradicionais e todas as fusões de scores.

Consome os scores temporais com o protocolo alvo e os scores brutos históricos
de MFCC/Chroma (cosseno de médias), que são determinísticos e independem do fold.
Os pesos são declarados antes da avaliação: média e 70% para cada branch por
vez, dividindo os 30% restantes entre as demais. Não seleciona pesos no teste.
"""

import argparse
import itertools
import json
import logging
from pathlib import Path
import subprocess
import sys

import yaml

from mirfusion.domain.models import ScoreTable
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments.score_projection import project_frozen_scores
from mirfusion.orchestration.checkpoints import file_hash, save_json
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import ParquetScoreRepository, FilesystemEvaluationRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traditional-scores", type=Path, required=True)
    parser.add_argument("--temporal-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Escolha diretório novo.")
    run_id = args.output.resolve().name
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    repository = ParquetScoreRepository()
    traditional = repository.load(args.traditional_scores)
    temporal = repository.load(args.temporal_scores)
    checksums = temporal.metadata["audio_checksums"]
    original_tracks = {track["track_id"]: track for track in traditional.metadata["tracks"]}
    for track_id, checksum in checksums.items():
        track = original_tracks[track_id]
        if (checksum != track["audio_checksum"]
                or track["processed_duration_seconds"] != track["original_duration_seconds"]):
            raise ValueError("Áudio de origem diverge ou foi recortado.")
    if any(record.score.matcher != "cosine" for record in traditional.records):
        raise ValueError("A origem tradicional deve conter o baseline congelado de cosseno.")
    projected = project_frozen_scores(traditional, temporal.folds, ("mfcc", "chroma"), "projected_traditional")
    for record in projected.records:
        score = record.score
        if (score.metadata["query_audio_checksum"] != checksums[score.query_id]
                or score.metadata["candidate_audio_checksum"] != checksums[score.candidate_id]):
            raise ValueError("Proveniência do score diverge dos áudios selecionados.")
    branches = ("mfcc", "chroma", "mfcc_ssm", "beat_chroma")
    if {record.branch for record in temporal.records} != set(branches[2:]):
        raise ValueError("Tabela temporal deve conter mfcc_ssm e beat_chroma.")
    combined = ScoreTable(f"{run_id}:scores", temporal.folds, projected.records + temporal.records, {
        "traditional_source": {"path": str(args.traditional_scores.resolve()), "sha256": file_hash(args.traditional_scores),
                               "metadata": traditional.metadata},
        "temporal_source": {"path": str(args.temporal_scores.resolve()), "sha256": file_hash(args.temporal_scores),
                            "metadata": temporal.metadata},
        "audio_checksums": checksums, "full_audio": True,
        "purpose": "full_covers80_comparison" if len(checksums) == 160 else "exploratory_subset_comparison", "prior_development_exposure": True,
        "traditional_matching": "cosine on temporal mean; no sequence alignment",
        "temporal_matching": "self-similarity/local alignment and beat chroma/OTI/local alignment",
    })
    del traditional, projected
    args.output.mkdir(parents=True, exist_ok=False)
    combined_path = args.output / "scores.parquet"
    repository.save(combined, combined_path)
    baseline = RetrievalEvaluator().evaluate(RankingBuilder().build(combined))
    FilesystemEvaluationRepository().save(baseline, args.output / "baselines", {"source_scores_sha256": file_hash(combined_path)})
    jobs = []
    for size in range(2, len(branches) + 1):
        for subset in itertools.combinations(branches, size):
            jobs.append((subset, "mean", None))
            for emphasized in subset:
                weights = {name: .7 if name == emphasized else .3 / (size - 1) for name in subset}
                jobs.append((subset, "weighted_mean", weights))
    plan = [{"branches": list(subset), "strategy": strategy, "weights": weights} for subset, strategy, weights in jobs]
    # Salva o plano completo antes de executar qualquer fusão.
    save_json(args.output / "plan.json", {"seed": temporal.folds[0].seed, "normalization": "standard",
        "run_id": run_id,
        "folds": [fold.to_dict() for fold in temporal.folds], "jobs": plan,
        "selection": "all combinations; weights predefined, not tuned on test",
        "script_sha256": file_hash(Path(__file__)), "combined_scores_sha256": file_hash(combined_path)})
    configs = args.output / "configs"
    configs.mkdir()
    summaries = [{"condition": summary.branch, "branches": [summary.branch], "strategy": "single",
                  "weights": None, "query_count": summary.query_count, **summary.metrics,
                  "result_directory": "baselines"} for summary in baseline.summaries]
    works_count = len(set(temporal.folds[0].track_work_ids.values()))
    fold_count, gallery_size = len(temporal.folds), temporal.folds[0].test.gallery_size
    del combined, baseline, temporal
    script = Path(__file__).with_name("run_fusion.py")
    for index, (subset, strategy, weights) in enumerate(jobs, 1):
        condition = f"{index:02d}-{'-'.join(subset)}-{strategy}"
        config = {"experiment_id": f"{run_id}:{condition}", "branches": list(subset), "normalization": "standard",
                  "fusion": {"strategy": strategy, "params": {"weights": weights} if weights else {}}}
        path = configs / f"{condition}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        target = args.output / condition
        subprocess.run([sys.executable, str(script), str(combined_path), str(path), "--output", str(target)], check=True)
        report = json.loads((target / "evaluation/metrics.json").read_text())
        summary = next(item for item in report["summaries"] if item["branch"] == f"fusion:{strategy}")
        summaries.append({"condition": condition, "branches": list(subset), "strategy": strategy,
                          "weights": weights, "query_count": summary["query_count"], **summary["metrics"],
                          "result_directory": condition})
        logging.info("combination_completed index=%d total=%d", index, len(jobs))
    save_json(args.output / "summary.json", {"status": "completed", "run_id": run_id, "works": works_count,
        "tracks": len(checksums), "folds": fold_count, "gallery_size": gallery_size,
        "normalization": "standard_train_only_per_fold", "conditions": summaries,
        "caveat": "Prior Covers80 development exposure; highest test result is descriptive, not validated weight selection."})


if __name__ == "__main__":
    main()
