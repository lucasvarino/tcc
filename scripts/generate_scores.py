"""Composição sequencial explícita para gerar scores do Covers80.

Não é o futuro runner de experimentos YAML. Use --max-works e
--duration-seconds somente para testes de integração, não como benchmark.
"""

import argparse
from dataclasses import replace
import logging
import math
from pathlib import Path
import subprocess

from mirfusion.domain.models.cross_list import CrossListProtocol
from mirfusion.datasets import Covers80Dataset
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder, grouped_kfold
from mirfusion.matching import CosineConfig, CosineSimilarityMatcher, DTWMatcher
from mirfusion.preprocessing import AudioLoader
from mirfusion.representations import ChromaExtractor, MFCCExtractor
from mirfusion.storage import ParquetScoreRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/covers80/covers32k"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--protocol", choices=("grouped_kfold", "list1_to_list2", "list2_to_list1"),
                        default="grouped_kfold")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-works", type=int)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--matcher", choices=("cosine_mean", "dtw"), required=True,
                        help="Escolha explícita: cosine_mean descarta a ordem temporal; dtw alinha sequências.")
    factories = {"mfcc": MFCCExtractor, "chroma": ChromaExtractor}
    parser.add_argument("--representations", nargs="+", choices=tuple(factories), default=list(factories))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("O arquivo de saída já existe; escolha outro caminho.")
    if not args.experiment_id.strip():
        parser.error("experiment-id não pode estar vazio.")
    if args.max_works is not None and args.max_works < 1:
        parser.error("max-works deve ser positivo.")
    if args.duration_seconds is not None and (not math.isfinite(args.duration_seconds) or args.duration_seconds <= 0):
        parser.error("duration-seconds deve ser finito e positivo.")
    if len(set(args.representations)) != len(args.representations):
        parser.error("Representações duplicadas.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset = Covers80Dataset(args.dataset_root)
    selected_works = sorted(dataset.groups())
    if args.max_works is not None:
        if args.max_works > len(selected_works):
            parser.error("max-works excede o número de obras do dataset.")
        selected_works = selected_works[:args.max_works]
    selected_works = set(selected_works)
    tracks = tuple(track for track in dataset.tracks() if track.work_id in selected_works)
    cross_list = None
    if args.protocol == "grouped_kfold":
        folds = grouped_kfold(tracks, args.n_splits, args.seed)
    else:
        folds = ()
        official = dataset.reference_protocol(args.protocol)
        selected_ids = {track.track_id for track in tracks}
        cross_list = CrossListProtocol(tuple(item for item in official.query_ids if item in selected_ids),
                                       tuple(item for item in official.candidate_ids if item in selected_ids),
                                       {track.track_id: track.work_id for track in tracks}, args.protocol)
    extractors = {name: factories[name]() for name in args.representations}
    artifacts = {name: {} for name in extractors}
    track_manifest = []
    for track in tracks:
        audio = AudioLoader().load(track)
        original_duration = audio.duration_seconds
        if args.duration_seconds is not None:
            frames = int(args.duration_seconds * audio.sample_rate)
            if frames < 1:
                parser.error("duration-seconds deve abranger pelo menos um sample.")
            audio = replace(audio, samples=audio.samples[:frames])
        for name, extractor in extractors.items():
            artifacts[name][track.track_id] = extractor.extract(audio)
        track_manifest.append({
            "track_id": track.track_id, "work_id": track.work_id,
            "relative_path": track.path.relative_to(args.dataset_root.resolve()).as_posix(),
            "audio_checksum": audio.checksum, "original_duration_seconds": original_duration,
            "processed_duration_seconds": audio.duration_seconds, "sample_rate": audio.sample_rate,
        })
        logging.info("representations_extracted track=%s", track.track_id)
    matcher = (DTWMatcher() if args.matcher == "dtw" else
               CosineSimilarityMatcher(CosineConfig(pooling="mean")))
    project_root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root,
                                  capture_output=True, text=True, check=False).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project_root,
                                    capture_output=True, text=True, check=False).stdout.strip())
    except OSError:
        revision, dirty = None, None
    builder = ScoreDatasetBuilder()
    build = builder.build if cross_list is None else builder.build_cross_list
    table = build(
        args.experiment_id, folds if cross_list is None else cross_list,
        [ScoreBranch(name, matcher, artifacts[name]) for name in extractors],
        metadata={
            "dataset": "covers80", "dataset_version": "covers32k",
            "source": "https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/",
            "source_audio_limitations": "MP3 mono 16 kHz 32 kbps",
            "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "git_commit": revision, "git_dirty": dirty, "tracks": track_manifest,
            "exclusions": [{"track_id": track.track_id, "reason": "outside_selected_works"}
                           for track in dataset.tracks() if track.work_id not in selected_works],
            "source_lists": dataset.source_lists,
            "protocol": args.protocol, "has_training_partition": cross_list is None,
            "crop_start_seconds": 0, "group_ordering": "sorted_work_ids_then_numpy_default_rng_permutation",
        },
    )
    repository = ParquetScoreRepository()
    repository.save(table, args.output)
    restored = repository.load(args.output)
    if restored != table:
        raise RuntimeError("A tabela relida diverge da tabela produzida.")
    logging.info("scores_saved rows=%d folds=%d path=%s", len(table.records), len(folds), args.output)


if __name__ == "__main__":
    main()
