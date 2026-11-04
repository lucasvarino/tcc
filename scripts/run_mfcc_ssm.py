"""Executa o método baseado em Tralie/Bendich 2015 no Covers80, em Python.

Parâmetros publicados fixos, cache persistente e checkpoints de scores. Não
seleciona configurações pelo resultado de teste e não promete igualdade ao artigo.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import librosa
import numba
import numpy as np
import scipy
import soundfile

from mirfusion.orchestration.checkpoints import CheckpointMatcher, digest, file_hash, save_json
from mirfusion.datasets import Covers80Dataset
from mirfusion.domain.models import SimilarityScore
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder
from mirfusion.matching import LocalAlignmentConfig, LocalAlignmentMatcher
from mirfusion.preprocessing import AudioLoader
from mirfusion.ranking import RankingBuilder
from mirfusion.representations import MFCCSSMConfig, MFCCSSMExtractor
from mirfusion.storage import CachedRepresentationMapping, FilesystemEvaluationRepository, NumpyRepresentationRepository, ParquetScoreRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/covers80/covers32k"))
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/mfcc_ssm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--workers", type=int, default=1, help="Paralelismo externo aos extractors, somente na extração")
    parser.add_argument("--max-cells", type=int, default=8_000_000)
    parser.add_argument("--memory-mb", type=int, default=256, help="Limite LRU das representações carregadas")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Diretório de saída já existe; cache pode ser reutilizado em uma saída nova.")
    if args.workers < 1 or args.memory_mb < 1 or not args.experiment_id.strip():
        parser.error("workers/memory-mb devem ser positivos e experiment-id não vazio.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = perf_counter()
    config, matcher_config = MFCCSSMConfig(), LocalAlignmentConfig(max_cells=args.max_cells)
    dataset = Covers80Dataset(args.dataset_root)
    protocol = dataset.reference_protocol()
    project = Path(__file__).resolve().parents[1]
    extraction_sources = [*sorted((project / "src/mirfusion/representations/mfcc_ssm").glob("*.py")),
                          project / "src/mirfusion/representations/mfcc/spectral.py",
                          project / "src/mirfusion/representations/mfcc/config.py",
                          project / "src/mirfusion/preprocessing/pipeline.py",
                          project / "src/mirfusion/preprocessing/loader.py"]
    source_hashes = {path.relative_to(project).as_posix(): file_hash(path) for path in extraction_sources}
    versions = {"numpy": np.__version__, "scipy": scipy.__version__, "librosa": librosa.__version__,
                "numba": numba.__version__, "soundfile": soundfile.__version__}
    extractor = MFCCSSMExtractor(config)
    repository = NumpyRepresentationRepository(args.cache_root / "representations")
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "config.json", {"extractor": asdict(config), "matcher": asdict(matcher_config),
                                           "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                                           "versions": versions, "source_hashes": source_hashes,
                                           "protocol": protocol.to_dict(), "created_at": datetime.now(timezone.utc).isoformat()})
    # Snapshot do código concreto que será executado, inclusive adaptações locais.
    snapshot_files = list((project / "src/mirfusion").rglob("*.py")) + [Path(__file__).resolve(), project / "pyproject.toml"]
    for source in snapshot_files:
        target = args.output / "source_snapshot" / source.relative_to(project)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def extract(track):
        checksum = file_hash(track.path)
        key = digest({"audio_checksum": checksum, "track_id": track.track_id, "name": extractor.name,
                      "version": extractor.version, "config": asdict(config),
                      "versions": versions, "implementation": source_hashes})
        if repository.exists(key):
            artifact = repository.load(key)
            if artifact.audio_checksum != checksum or artifact.track_id != track.track_id:
                raise ValueError("Cache de extração incompatível com o dataset.")
            cached = True
        else:
            audio = AudioLoader().load(track)
            if audio.checksum != checksum:
                raise ValueError("Áudio mudou entre hashing e leitura.")
            artifact = extractor.extract(audio)
            repository.save(key, artifact)
            cached = False
        logging.info("representation_ready track=%s blocks=%d cache_hit=%s", track.track_id, len(artifact.values), cached)
        return {"track_id": track.track_id, "work_id": track.work_id,
                "relative_path": track.path.relative_to(args.dataset_root.resolve()).as_posix(),
                "audio_checksum": checksum, "cache_key": key, "extractor_config_hash": artifact.extractor_config_hash,
                "shape": list(artifact.values.shape), "cache_hit": cached}

    if args.workers == 1:
        manifest = [extract(track) for track in dataset.tracks()]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            manifest = list(executor.map(extract, dataset.tracks()))
    save_json(args.output / "representation_manifest.json", {"tracks": manifest, "source_lists": dataset.source_lists})
    keys = {item["track_id"]: item["cache_key"] for item in manifest}
    mapping = CachedRepresentationMapping(keys, repository, max_bytes=args.memory_mb * 1024 ** 2)
    signature = {"name": "ssm_local_alignment", "version": "1.0.0", "config": asdict(matcher_config),
                 "versions": versions, "implementation_sha256": file_hash(project / "src/mirfusion/matching/local_alignment.py")}
    matcher = CheckpointMatcher(LocalAlignmentMatcher(matcher_config), keys, args.cache_root / "scores", signature, len(protocol.candidate_ids))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, check=False).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project, capture_output=True, text=True, check=False).stdout.strip())
    except OSError:
        commit, dirty = None, None
    logging.info("matching_started queries=%d candidates=%d", len(protocol.query_ids), len(protocol.candidate_ids))
    table = ScoreDatasetBuilder().build_cross_list(args.experiment_id, protocol, [ScoreBranch("mfcc_ssm", matcher, mapping)],
        metadata={"method": "paper_based_Tralie_Bendich_2015", "paper": "https://arxiv.org/abs/1507.05143",
                  "dataset": "covers80", "dataset_version": "covers32k", "source_lists": dataset.source_lists,
                  "source_audio_limitations": "MP3 mono 16kHz 32kbps", "full_audio": True,
                  "tracks": manifest, "versions": versions, "git_commit": commit, "git_dirty": dirty,
                  "configuration": {"extractor": asdict(config), "matcher": asdict(matcher_config)},
                  "implementation_choices": ["librosa beat tracker with start_bpm prior, not original Ellis runtime",
                    "manual NumPy/SciPy MFCC with Hann/Slaney/128 Mel bands/C0/next-power-of-two FFT",
                    "globally anchored analysis frames fully inside each beat block",
                    "bilinear SSM resize with aligned corners, no antialiasing",
                    "float32 packed SSMs and CSM; float64 normalization and Smith-Waterman",
                    "ceil k-neighbor thresholds including ties; zero boundary and local restart"],
                  "status": "paper_based_implementation_not_verified_exact_replication"})
    ParquetScoreRepository().save(table, args.output / "scores.parquet")
    restored = ParquetScoreRepository().load(args.output / "scores.parquet")
    if table != restored:
        # JSON transforma tuples em listas; metadados são canonicalizados abaixo
        # para comparação sem exigir identidade de tipos não expressáveis em JSON.
        if digest(table.metadata) != digest(restored.metadata) or table.records != restored.records or table.cross_list != restored.cross_list:
            raise RuntimeError("Parquet relido diverge dos scores gerados.")
    report = RetrievalEvaluator().evaluate(RankingBuilder().build(restored))
    report.metadata.update({"protocol": protocol.to_dict(), "fold_id_semantics": "evaluation_unit_0_no_cross_validation_no_training"})
    FilesystemEvaluationRepository().save(report, args.output / "evaluation", provenance={
        "source_scores": str((args.output / "scores.parquet").resolve()), "source_scores_sha256": file_hash(args.output / "scores.parquet"),
        "source_metadata": restored.metadata, "cross_list_protocol": protocol.to_dict(), "folds": [], "split": "test"})
    save_json(args.output / "execution.json", {"status": "completed", "elapsed_seconds": perf_counter() - started,
                                             "score_count": len(table.records), "query_count": len(report.queries),
                                             "score_cache_hits": matcher.hits, "summary": [asdict(item) for item in report.summaries]})
    logging.info("experiment_completed id=%s elapsed_seconds=%.1f", args.experiment_id, perf_counter() - started)


if __name__ == "__main__":
    main()
