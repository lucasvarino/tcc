"""Chroma CQT temporal com OTI e alinhamento local; parâmetros fixos.

Adaptação das ideias de blocos tonais de Tralie 2017: CQT substitui HPCP.
--max-works serve apenas para smoke test de custo, não para escolher parâmetros.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import librosa
import numba
import numpy as np
import scipy
import soundfile

from mirfusion.datasets import Covers80Dataset
from mirfusion.domain.models import CrossListProtocol
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder
from mirfusion.matching import ChromaAlignmentConfig, ChromaAlignmentMatcher
from mirfusion.orchestration.checkpoints import CheckpointMatcher, digest, file_hash, save_json
from mirfusion.preprocessing import AudioLoader
from mirfusion.ranking import RankingBuilder
from mirfusion.representations import BeatChromaConfig, BeatChromaExtractor
from mirfusion.storage import CachedRepresentationMapping, FilesystemEvaluationRepository, NumpyRepresentationRepository, ParquetScoreRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/covers80/covers32k"))
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/chroma_alignment"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-works", type=int)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1 or not args.experiment_id.strip():
        parser.error("Use saída nova, workers positivo e experiment-id não vazio.")
    if args.max_works is not None and not 1 <= args.max_works <= 80:
        parser.error("max-works deve estar em [1,80].")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = perf_counter()
    dataset = Covers80Dataset(args.dataset_root)
    official = dataset.reference_protocol()
    works = set(sorted(dataset.groups())[:args.max_works])
    tracks = tuple(track for track in dataset.tracks() if track.work_id in works)
    ids = {track.track_id for track in tracks}
    protocol = CrossListProtocol(tuple(track for track in official.query_ids if track in ids),
                                 tuple(track for track in official.candidate_ids if track in ids),
                                 {track.track_id: track.work_id for track in tracks})
    config, matcher_config = BeatChromaConfig(), ChromaAlignmentConfig()
    extractor = BeatChromaExtractor(config)
    project = Path(__file__).resolve().parents[1]
    extraction_files = [*sorted((project / "src/mirfusion/representations/beat_chroma").glob("*.py")),
                        *sorted((project / "src/mirfusion/representations/chroma").glob("*.py")),
                        project / "src/mirfusion/preprocessing/pipeline.py", project / "src/mirfusion/preprocessing/loader.py"]
    sources = {str(path.relative_to(project)): file_hash(path) for path in extraction_files}
    versions = {"numpy": np.__version__, "scipy": scipy.__version__, "librosa": librosa.__version__,
                "numba": numba.__version__, "soundfile": soundfile.__version__}
    repository = NumpyRepresentationRepository(args.cache_root / "representations")
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "config.json", {"extractor": asdict(config), "matcher": asdict(matcher_config),
        "protocol": protocol.to_dict(), "versions": versions, "source_hashes": sources,
        "max_works": args.max_works, "purpose": "full_evaluation" if args.max_works is None else "integration_cost_smoke",
        "created_at": datetime.now(timezone.utc).isoformat()})
    for source in [*list((project / "src/mirfusion").rglob("*.py")), Path(__file__).resolve(), project / "pyproject.toml"]:
        target = args.output / "source_snapshot" / source.relative_to(project)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def extract(track):
        checksum = file_hash(track.path)
        key = digest({"audio_checksum": checksum, "track_id": track.track_id, "name": extractor.name,
                      "version": extractor.version, "config": asdict(config), "versions": versions, "implementation": sources})
        if repository.exists(key):
            artifact = repository.load(key)
            if artifact.track_id != track.track_id or artifact.audio_checksum != checksum:
                raise ValueError("Cache diverge do áudio/faixa.")
            hit = True
        else:
            audio = AudioLoader().load(track)
            if audio.checksum != checksum:
                raise ValueError("Arquivo mudou entre hashing e decodificação.")
            artifact = extractor.extract(audio)
            repository.save(key, artifact)
            hit = False
        logging.info("representation_ready track=%s blocks=%d cache_hit=%s", track.track_id, len(artifact.values), hit)
        return {"track_id": track.track_id, "work_id": track.work_id,
                "relative_path": track.path.relative_to(args.dataset_root.resolve()).as_posix(),
                "audio_checksum": checksum, "cache_key": key, "shape": list(artifact.values.shape),
                "extractor_config_hash": artifact.extractor_config_hash, "cache_hit": hit}

    if args.workers == 1:
        manifest = [extract(track) for track in tracks]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            manifest = list(executor.map(extract, tracks))
    extraction_seconds = perf_counter() - started
    save_json(args.output / "representation_manifest.json", {"tracks": manifest, "source_lists": dataset.source_lists,
                                                            "extraction_seconds": extraction_seconds})
    keys = {row["track_id"]: row["cache_key"] for row in manifest}
    mapping = CachedRepresentationMapping(keys, repository)
    matcher_files = [project / "src/mirfusion/matching/chroma_alignment.py", project / "src/mirfusion/matching/local_alignment.py"]
    signature = {"name": "chroma_local_alignment", "version": "1.0.0", "config": asdict(matcher_config),
                 "versions": versions, "implementation": {str(path.relative_to(project)): file_hash(path) for path in matcher_files}}
    matcher = CheckpointMatcher(ChromaAlignmentMatcher(matcher_config), keys, args.cache_root / "scores", signature,
                                len(protocol.candidate_ids))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, check=False).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project, capture_output=True, text=True, check=False).stdout.strip())
    except OSError:
        commit, dirty = None, None
    table = ScoreDatasetBuilder().build_cross_list(args.experiment_id, protocol,
        [ScoreBranch("beat_chroma", matcher, mapping)], metadata={
            "dataset": "covers80", "dataset_version": "covers32k", "source_lists": dataset.source_lists,
            "configuration": {"extractor": asdict(config), "matcher": asdict(matcher_config)},
            "tracks": manifest, "source_audio_limitations": "MP3 mono 16kHz 32kbps", "full_audio": True,
            "max_works": args.max_works, "versions": versions, "git_commit": commit, "git_dirty": dirty,
            "reference": "https://arxiv.org/abs/1707.04680", "adaptation": "CQT Chroma replaces HPCP; no fusion",
            "evaluation_status": "full_protocol" if args.max_works is None else "smoke_not_benchmark"})
    ParquetScoreRepository().save(table, args.output / "scores.parquet")
    restored = ParquetScoreRepository().load(args.output / "scores.parquet")
    if table.records != restored.records or digest(table.metadata) != digest(restored.metadata) or table.cross_list != restored.cross_list:
        raise RuntimeError("Parquet relido diverge do experimento.")
    report = RetrievalEvaluator().evaluate(RankingBuilder().build(restored))
    report.metadata.update({"protocol": protocol.to_dict(), "fold_id_semantics": "evaluation_unit_0_no_cross_validation_no_training"})
    FilesystemEvaluationRepository().save(report, args.output / "evaluation", provenance={
        "source_scores": str((args.output / "scores.parquet").resolve()), "source_scores_sha256": file_hash(args.output / "scores.parquet"),
        "source_metadata": restored.metadata, "cross_list_protocol": protocol.to_dict(), "folds": [], "split": "test"})
    save_json(args.output / "execution.json", {"status": "completed", "elapsed_seconds": perf_counter() - started,
        "extraction_seconds": extraction_seconds, "score_count": len(table.records), "query_count": len(report.queries),
        "score_cache_hits": matcher.hits, "summary": [asdict(item) for item in report.summaries]})
    logging.info("experiment_completed id=%s elapsed_seconds=%.1f", args.experiment_id, perf_counter() - started)


if __name__ == "__main__":
    main()
