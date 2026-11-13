"""Benchmark controlado de extração, cache e matching no Covers80.

Cada invocação mede uma branch em processo isolado. A seleção usa as obras
mais próximas dos quantis 10%, 50% e 90% da duração média, preservando as duas
gravações de cada obra. Não persiste novos artefatos.
"""

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import librosa
import numba
import numpy as np
import scipy
import soundfile as sf

from mirfusion.datasets import Covers80Dataset
from mirfusion.matching.registry import MATCHER_CONFIG_REGISTRY, MATCHER_REGISTRY
from mirfusion.preprocessing import AudioLoader
from mirfusion.representations.beat_chroma import BeatChromaExtractor
from mirfusion.representations.mfcc_ssm import MFCCSSMExtractor
from mirfusion.representations.neural import MOVEConfig, NeuralEmbeddingExtractor
from mirfusion.storage import NumpyRepresentationRepository


ROOT = Path(__file__).resolve().parents[1]
BRANCHES = {
    "mfcc_ssm": {
        "source": ROOT / "results/mfcc-ssm-tralie2015-2026-11-04-resume",
        "repository": ROOT / "artifacts/mfcc_ssm/representations",
        "matcher": "ssm_local_alignment",
    },
    "beat_chroma": {
        "source": ROOT / "results/chroma-alignment-full-2026-11-04",
        "repository": ROOT / "artifacts/chroma_alignment/representations",
        "matcher": "chroma_local_alignment",
    },
    "neural": {
        "source": ROOT / "results/covers80-move-full-2026-11-12",
        "repository": ROOT / "artifacts/experiment-representations",
        "matcher": "squared_euclidean",
    },
}


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def selected_tracks(dataset_root: Path) -> tuple[tuple, list[dict]]:
    dataset = Covers80Dataset(dataset_root)
    groups = dataset.groups()
    tracks = {track.track_id: track for track in dataset.tracks()}
    works = []
    for work_id, track_ids in groups.items():
        durations = [float(sf.info(tracks[track_id].path).duration) for track_id in track_ids]
        works.append((statistics.mean(durations), work_id, track_ids, durations))
    works.sort()
    indices = [round(quantile * (len(works) - 1)) for quantile in (0.1, 0.5, 0.9)]
    chosen = [works[index] for index in indices]
    selected = tuple(tracks[track_id] for _, _, ids, _ in chosen for track_id in ids)
    description = [{"work_id": work_id, "mean_duration_seconds": mean,
                    "track_ids": list(ids), "durations_seconds": durations}
                   for mean, work_id, ids, durations in chosen]
    return selected, description


def extractor(branch: str):
    if branch == "mfcc_ssm":
        return MFCCSSMExtractor()
    if branch == "beat_chroma":
        return BeatChromaExtractor()
    config = MOVEConfig(model_dir=str(ROOT / "artifacts/pretrained/move"), device="cpu", short_audio="reject")
    return NeuralEmbeddingExtractor(config)


def artifact_keys(branch: str) -> dict[str, str]:
    manifest = json.loads((BRANCHES[branch]["source"] / "representation_manifest.json").read_text())
    if branch == "neural":
        return {track_id: row["cache_key"] for track_id, row in manifest["neural"].items()}
    return {row["track_id"]: row["cache_key"] for row in manifest["tracks"]}


def matcher(branch: str):
    name = BRANCHES[branch]["matcher"]
    if branch == "neural":
        params = {"divide_by_dimension": True}
    else:
        params = json.loads((BRANCHES[branch]["source"] / "config.json").read_text())["matcher"]
    config = MATCHER_CONFIG_REGISTRY[name](**params)
    return MATCHER_REGISTRY[name](config), params


def percentile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def summarize(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "minimum": min(values), "maximum": max(values), "p95": percentile(values, .95)}


def extraction_benchmark(branch: str, tracks: tuple, passes: int) -> dict:
    initialization_started = time.perf_counter()
    component = extractor(branch)
    initialization_seconds = time.perf_counter() - initialization_started
    loader = AudioLoader()
    rows, pass_rows = [], []
    for pass_index in range(passes):
        started = time.perf_counter()
        for track in tracks:
            load_started = time.perf_counter()
            audio = loader.load(track)
            load_seconds = time.perf_counter() - load_started
            extract_started = time.perf_counter()
            artifact = component.extract(audio)
            extract_seconds = time.perf_counter() - extract_started
            rows.append({"pass": pass_index, "track_id": track.track_id,
                         "duration_seconds": audio.duration_seconds, "load_seconds": load_seconds,
                         "extract_seconds": extract_seconds, "artifact_bytes": int(artifact.values.nbytes),
                         "artifact_shape": list(artifact.values.shape)})
            del artifact, audio
            gc.collect()
        pass_rows.append({"pass": pass_index, "wall_seconds": time.perf_counter() - started,
                          "extract_seconds": sum(row["extract_seconds"] for row in rows if row["pass"] == pass_index),
                          "load_seconds": sum(row["load_seconds"] for row in rows if row["pass"] == pass_index)})
    extraction_times = [row["extract_seconds"] for row in rows]
    audio_seconds = sum(row["duration_seconds"] for row in rows if row["pass"] == 0)
    return {"initialization_seconds": initialization_seconds, "passes": pass_rows, "tracks": rows,
            "extract_seconds_per_track": summarize(extraction_times),
            "audio_seconds_per_pass": audio_seconds,
            "artifact_bytes_per_pass": sum(row["artifact_bytes"] for row in rows if row["pass"] == 0),
            "real_time_factor_by_pass": [row["extract_seconds"] / audio_seconds for row in pass_rows]}


def matching_benchmark(branch: str, tracks: tuple, passes: int) -> dict:
    keys = artifact_keys(branch)
    repository = NumpyRepresentationRepository(BRANCHES[branch]["repository"])
    load_rows, artifacts = [], {}
    for track in tracks:
        started = time.perf_counter()
        artifact = repository.load(keys[track.track_id])
        load_rows.append({"track_id": track.track_id, "seconds": time.perf_counter() - started,
                          "artifact_bytes": int(artifact.values.nbytes), "shape": list(artifact.values.shape)})
        artifacts[track.track_id] = artifact
    component, params = matcher(branch)
    pairs = [(query, candidate) for query in tracks for candidate in tracks if query.track_id != candidate.track_id]
    pass_rows, score_rows = [], []
    for pass_index in range(passes):
        started = time.perf_counter()
        for query, candidate in pairs:
            score_started = time.perf_counter()
            score = component.score(artifacts[query.track_id], artifacts[candidate.track_id])
            score_rows.append({"pass": pass_index, "query_id": query.track_id,
                               "candidate_id": candidate.track_id,
                               "seconds": time.perf_counter() - score_started,
                               "score": score.raw_score})
        pass_rows.append({"pass": pass_index, "wall_seconds": time.perf_counter() - started,
                          "pair_count": len(pairs)})
    times = [row["seconds"] for row in score_rows]
    return {"matcher": BRANCHES[branch]["matcher"], "matcher_parameters": params,
            "cache_loads": load_rows, "cache_load_seconds": summarize([row["seconds"] for row in load_rows]),
            "artifact_bytes_loaded": sum(row["artifact_bytes"] for row in load_rows),
            "passes": pass_rows, "scores": score_rows, "score_seconds": summarize(times),
            "pairs_per_pass": len(pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("extract", "match"))
    parser.add_argument("branch", choices=tuple(BRANCHES))
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/covers80/covers32k")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.passes < 1 or args.output.exists():
        parser.error("passes deve ser positivo e output deve ser novo.")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    tracks, selection = selected_tracks(args.dataset_root.resolve())
    wall_started, cpu_started = time.perf_counter(), time.process_time()
    result = (extraction_benchmark(args.branch, tracks, args.passes) if args.phase == "extract"
              else matching_benchmark(args.branch, tracks, args.passes))
    output = {"status": "completed", "phase": args.phase, "branch": args.branch,
              "passes": args.passes, "selection_method": "work_mean_duration_quantiles_0.1_0.5_0.9",
              "selected_works": selection, "track_count": len(tracks),
              "thread_limits": {name: os.environ.get(name) for name in
                                ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "machine": platform.machine(), "numpy": np.__version__, "scipy": scipy.__version__,
                              "librosa": librosa.__version__, "numba": numba.__version__, "soundfile": sf.__version__},
              "wall_seconds": time.perf_counter() - wall_started,
              "cpu_seconds": time.process_time() - cpu_started,
              "peak_rss_bytes": peak_rss_bytes(), "result": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in
                      ("status", "phase", "branch", "track_count", "wall_seconds", "cpu_seconds", "peak_rss_bytes")},
                     indent=2))


if __name__ == "__main__":
    main()
