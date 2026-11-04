"""Gera scores agrupados reutilizando manifestos e representações temporais.

Não decodifica nem extrai áudio. Confere checksums dos áudios e artefatos.
As duas direções de cada par são computadas independentemente.
"""

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import shutil

import librosa
import numba
import numpy as np
import scipy
import yaml

from mirfusion.datasets import Covers80Dataset
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder, grouped_kfold
from mirfusion.matching import LocalAlignmentConfig, ChromaAlignmentConfig
from mirfusion.matching.registry import MATCHER_REGISTRY
from mirfusion.orchestration.checkpoints import CheckpointMatcher, file_hash, save_json
from mirfusion.orchestration.score_warmup import warm_score_cache
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import CachedRepresentationMapping, NumpyRepresentationRepository, ParquetScoreRepository, FilesystemEvaluationRepository


# Este adaptador aceita os matchers temporais dos manifestos já existentes.
MATCHER_CONFIGS = {"ssm_local_alignment": LocalAlignmentConfig, "chroma_local_alignment": ChromaAlignmentConfig}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-works", type=int, help="Somente integração; não constitui benchmark.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or set(config) != {"experiment_id", "seed", "n_splits", "dataset_root", "branches"}
            or not isinstance(config["branches"], dict) or not config["branches"]):
        parser.error("Configuração de scores inválida.")
    if args.output.exists():
        parser.error("Escolha diretório de saída novo.")
    if args.workers < 1:
        parser.error("workers deve ser positivo.")
    if not isinstance(config["experiment_id"], str) or not config["experiment_id"].strip():
        parser.error("experiment_id inválido.")
    for name, branch in config["branches"].items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(branch, dict)
                or set(branch) != {"source_run", "cache_root", "matcher"}
                or branch["matcher"] not in MATCHER_CONFIGS):
            parser.error("Branch ou matcher inválido.")
    resolve = lambda value: (args.config.resolve().parent / value).resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dataset = Covers80Dataset(resolve(config["dataset_root"]))
    if args.max_works is not None and not 2 <= args.max_works <= len(dataset.groups()):
        parser.error("max-works deve estar entre 2 e o total de obras.")
    works = set(sorted(dataset.groups())[:args.max_works])
    tracks = tuple(track for track in dataset.tracks() if track.work_id in works)
    folds = grouped_kfold(tracks, config["n_splits"], config["seed"])
    checksums = {track.track_id: file_hash(track.path) for track in tracks}
    versions = {"numpy": np.__version__, "scipy": scipy.__version__, "librosa": librosa.__version__, "numba": numba.__version__}
    project = Path(__file__).resolve().parents[1]
    implementation = {str(path.relative_to(project)): file_hash(path) for path in sorted((project / "src/mirfusion/matching").rglob("*.py"))}
    branches, provenance = [], {}
    matching_dependencies = {
        "ssm_local_alignment": ("local_alignment.py", "_validation.py"),
        "chroma_local_alignment": ("chroma_alignment.py", "local_alignment.py", "_validation.py"),
    }
    # Validação completa antes de computar qualquer par.
    for name, branch in config["branches"].items():
        source = resolve(branch["source_run"])
        cache = resolve(branch["cache_root"])
        manifest_path = source / "representation_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        source_config = json.loads((source / "config.json").read_text())
        rows = manifest["tracks"]
        by_id = {row["track_id"]: row for row in rows}
        if len(by_id) != len(rows) or manifest["source_lists"] != dataset.source_lists:
            raise ValueError("Manifesto duplicado ou listas divergentes.")
        repository = NumpyRepresentationRepository(cache / "representations")
        keys = {}
        for track in tracks:
            row = by_id[track.track_id]
            if row["audio_checksum"] != checksums[track.track_id] or row["work_id"] != track.work_id:
                raise ValueError("Áudio ou work_id diverge do manifesto.")
            artifact = repository.load(row["cache_key"])
            if (artifact.track_id != track.track_id or artifact.audio_checksum != checksums[track.track_id]
                    or artifact.extractor_config_hash != row["extractor_config_hash"]):
                raise ValueError("Artefato diverge do manifesto.")
            keys[track.track_id] = row["cache_key"]
        matcher_config = MATCHER_CONFIGS[branch["matcher"]](**source_config["matcher"])
        matcher = MATCHER_REGISTRY[branch["matcher"]](matcher_config)
        signature = {"name": matcher.name, "config": asdict(matcher_config), "versions": versions, "implementation": implementation}
        checkpoint = CheckpointMatcher(matcher, keys, cache / "grouped_scores", signature, len(tracks) - 1)
        # Reutiliza a avaliação anterior apenas com código, versões e inputs iguais.
        source_scores = source / "scores.parquet"
        same_code = all((source / "source_snapshot/src/mirfusion/matching" / filename).is_file()
                        and file_hash(source / "source_snapshot/src/mirfusion/matching" / filename)
                        == file_hash(project / "src/mirfusion/matching" / filename)
                        for filename in matching_dependencies[matcher.name])
        same_versions = all(source_config.get("versions", {}).get(key) == value for key, value in versions.items())
        seeded = 0
        if source_scores.is_file() and same_code and same_versions:
            previous = ParquetScoreRepository().load(source_scores)
            for record in previous.records:
                score = record.score
                if score.query_id not in keys or score.candidate_id not in keys:
                    continue
                if (score.matcher != matcher.name or score.metadata.get("configuration") != asdict(matcher_config)
                        or score.metadata.get("query_audio_checksum") != checksums[score.query_id]
                        or score.metadata.get("candidate_audio_checksum") != checksums[score.candidate_id]
                        or score.metadata.get("query_extractor_config_hash") != by_id[score.query_id]["extractor_config_hash"]
                        or score.metadata.get("candidate_extractor_config_hash") != by_id[score.candidate_id]["extractor_config_hash"]):
                    raise ValueError("Score anterior diverge de configuração ou proveniência.")
                path = checkpoint.path_for(score.query_id, score.candidate_id)
                if not path.exists():
                    save_json(path, asdict(score))
                    seeded += 1
            del previous
        logging.info("prior_scores_reused branch=%s count=%d", name, seeded)
        branches.append(ScoreBranch(name, checkpoint, CachedRepresentationMapping(keys, repository, max_bytes=192 * 1024 ** 2)))
        provenance[name] = {"source_run": str(source), "manifest_sha256": file_hash(manifest_path),
                            "source_config": source_config, "matcher": signature, "cache_keys": keys,
                            "seeded_scores": seeded, "matching_code_verified": same_code, "versions_verified": same_versions}
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        warmup = warm_score_cache(branches, folds, args.workers)
        metadata = {"configuration": config, "branches": provenance, "audio_checksums": checksums,
                    "source_lists": dataset.source_lists, "max_works": args.max_works,
                    "execution": warmup,
                    "purpose": "integration_smoke" if args.max_works is not None else "grouped_evaluation",
                    "source_audio_limitations": "MP3 mono 16kHz 32kbps",
                    "selection_caveat": "Traditional algorithms previously inspected on Covers80; CV does not remove prior development exposure."}
        table = ScoreDatasetBuilder().build_from_scores(config["experiment_id"], folds,
            {branch.name: branch.matcher.load_score for branch in branches}, metadata)
        ParquetScoreRepository().save(table, args.output / "scores.parquet")
        restored = ParquetScoreRepository().load(args.output / "scores.parquet")
        if restored.records != table.records:
            raise RuntimeError("Scores relidos divergem.")
        report = RetrievalEvaluator().evaluate(RankingBuilder().build(restored))
        FilesystemEvaluationRepository().save(report, args.output / "evaluation", {"source_metadata": metadata})
        save_json(args.output / "execution.json", {"status": "completed", "record_count": len(table.records),
                  "tracks": len(tracks), "folds": len(folds), "max_works": args.max_works})
    except BaseException:
        shutil.rmtree(args.output)
        raise
    logging.info("scores_completed records=%d output=%s", len(table.records), args.output)


if __name__ == "__main__":
    main()
