"""Diagnóstico exploratório reproduzível do MFCC, sem alterar o benchmark.

Consome features do validate_mfcc.py verificadas por hash e os scores 80×80.
Os controles usam o teste já observado: não são seleção válida de hiperparâmetros
nem reprodução de artigo. Nenhum parâmetro é aprendido entre gravações.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil

import librosa
import numpy as np
import scipy
from scipy.spatial.distance import cdist

from mirfusion.datasets import Covers80Dataset
from mirfusion.domain.models import RepresentationArtifact
from mirfusion.matching import DTWConfig, DTWMatcher
from mirfusion.preprocessing import AudioLoader, CanonicalPreprocessingConfig
from mirfusion.representations import MFCCConfig, MFCCExtractor
from mirfusion.storage import ParquetScoreRepository


def checksum(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_features(directory: Path, tracks) -> tuple[dict[str, RepresentationArtifact], list[dict]]:
    directory = directory.resolve()
    rows = [json.loads(line) for line in (directory / "tracks.jsonl").read_text().splitlines()]
    expected = {track.track_id: track for track in tracks}
    if len(rows) != len(expected) or {row["track_id"] for row in rows} != set(expected):
        raise ValueError("Features não correspondem exatamente às faixas do dataset.")
    features, audit = {}, []
    for row in rows:
        track = expected[row["track_id"]]
        if track.work_id != row["work_id"] or checksum(track.path) != row["audio_checksum"]:
            raise ValueError("Obra ou checksum do áudio diverge do registro de features.")
        path = (directory / row["feature_path"]).resolve()
        if not path.is_relative_to(directory) or checksum(path) != row["feature_sha256"]:
            raise ValueError("Arquivo de features fora da raiz ou checksum divergente.")
        with np.load(path, allow_pickle=False) as stored:
            artifact = RepresentationArtifact(
                str(stored["track_id"]), str(stored["representation_name"]), str(stored["representation_version"]),
                stored["values"], str(stored["extractor_config_hash"]), str(stored["audio_checksum"]),
                json.loads(str(stored["metadata"])),
            )
        configuration = artifact.metadata["configuration"]
        if (artifact.track_id != track.track_id or artifact.audio_checksum != row["audio_checksum"]
                or artifact.representation_name != "mfcc" or artifact.representation_version != MFCCExtractor().version
                or configuration["extractor"] != asdict(MFCCConfig())
                or configuration["canonical_preprocessing"] != asdict(CanonicalPreprocessingConfig())
                or artifact.metadata["axes"] != ["coefficient", "frame"] or artifact.values.shape[0] != 20):
            raise ValueError("Identidade, configuração ou eixos da feature divergem do baseline investigado.")
        features[track.track_id] = artifact
        audit.append({"track_id": track.track_id, "audio_checksum": artifact.audio_checksum,
                      "feature_path": str(path), "feature_sha256": row["feature_sha256"],
                      "extractor_config_hash": artifact.extractor_config_hash})
    return features, audit


def cosine_matrix(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    if (query.ndim != 2 or candidates.ndim != 2 or query.shape[1] != candidates.shape[1]
            or not np.isfinite(query).all() or not np.isfinite(candidates).all()):
        raise ValueError("Descritores devem ser matrizes finitas com mesma dimensão.")
    qnorm, cnorm = np.linalg.norm(query, axis=1, keepdims=True), np.linalg.norm(candidates, axis=1, keepdims=True)
    if np.any(qnorm == 0) or np.any(cnorm == 0):
        raise ValueError("Cosseno indefinido para vetor nulo.")
    return np.clip((query / qnorm) @ (candidates / cnorm).T, -1, 1)


def summarize(scores: np.ndarray, candidate_ids: tuple[str, ...]) -> dict:
    # Independente de RankingBuilder, ScoreTable e RetrievalEvaluator. O positivo
    # está na diagonal pela correspondência validada das listas oficiais.
    if scores.shape != (len(candidate_ids), len(candidate_ids)) or not np.isfinite(scores).all():
        raise ValueError("Scores devem ser matriz quadrada finita, correspondente às listas pareadas.")
    ranks = []
    for row_index, row in enumerate(scores):
        order = sorted(range(len(candidate_ids)), key=lambda j: (-float(row[j]), candidate_ids[j]))
        ranks.append(order.index(row_index) + 1)
    ranks = np.asarray(ranks)
    return {"top1_count": int(np.sum(ranks == 1)), "query_count": len(ranks),
            "mrr": float(np.mean(1 / ranks)), "recall_at_1": float(np.mean(ranks == 1)),
            "recall_at_5": float(np.mean(ranks <= 5)), "recall_at_10": float(np.mean(ranks <= 10)),
            "median_rank": float(np.median(ranks)), "relevant_ranks": ranks.tolist()}


def temporal_blocks(values: np.ndarray, count: int) -> np.ndarray:
    if type(count) is not int or count < 2 or values.ndim != 2 or count > values.shape[1]:
        raise ValueError("Blocos devem ser >=2 e não exceder frames de uma matriz.")
    boundaries = np.linspace(0, values.shape[1], count + 1, dtype=int)
    return np.stack([values[:, start:end].mean(axis=1)
                     for start, end in zip(boundaries[:-1], boundaries[1:])], axis=1)


def per_recording_zscore(values: np.ndarray) -> np.ndarray:
    """Normalização independente de cada gravação; não ajusta estatísticas de corpus."""
    return (values - values.mean(axis=1, keepdims=True)) / np.maximum(values.std(axis=1, keepdims=True), 1e-10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/covers80/covers32k"))
    parser.add_argument("--feature-run", type=Path, default=Path("results/mfcc-validation-2026-10-06"))
    parser.add_argument("--scores", type=Path, default=Path("results/baseline-list1-to-list2-2026-11-03/scores.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Diretório de saída já existe.")
    if args.blocks < 2 or args.seed < 0:
        parser.error("blocks deve ser >=2 e seed não negativo.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset = Covers80Dataset(args.dataset_root)
    protocol = dataset.reference_protocol()
    ids = protocol.query_ids + protocol.candidate_ids
    size = len(protocol.query_ids)
    artifacts, feature_audit = load_features(args.feature_run, dataset.tracks())
    values = {track: artifacts[track].values for track in ids}
    table = ParquetScoreRepository().load(args.scores)
    if table.cross_list != protocol:
        raise ValueError("A tabela de scores deve usar as listas oficiais completas list1_to_list2.")
    query_index = {track: i for i, track in enumerate(protocol.query_ids)}
    candidate_index = {track: i for i, track in enumerate(protocol.candidate_ids)}
    stored_scores = np.zeros((size, size))
    matched_records = 0
    for record in table.records:
        if record.branch != "mfcc":
            continue
        score = record.score
        if (score.matcher != "cosine" or not score.higher_is_better or score.representation != "mfcc"
                or score.metadata.get("configuration") != {"pooling": "mean", "time_axis": 1}):
            raise ValueError("A branch mfcc não usa o matcher/configuração esperados.")
        for role, track in (("query", score.query_id), ("candidate", score.candidate_id)):
            if (score.metadata[f"{role}_audio_checksum"] != artifacts[track].audio_checksum
                    or score.metadata[f"{role}_extractor_config_hash"] != artifacts[track].extractor_config_hash):
                raise ValueError("Proveniência do score diverge da feature verificada.")
        stored_scores[query_index[score.query_id], candidate_index[score.candidate_id]] = score.raw_score
        matched_records += 1
    if matched_records != size * size:
        raise ValueError("Branch mfcc ausente ou incompleta.")
    means = np.stack([values[track].mean(axis=1) for track in ids])
    deviations = np.stack([values[track].std(axis=1) for track in ids])
    matrices = {"original_mean_cosine": cosine_matrix(means[:size], means[size:]),
                "mean_cosine_without_c0": cosine_matrix(means[:size, 1:], means[size:, 1:]),
                "mean_euclidean": -cdist(means[:size], means[size:]),
                "mean_euclidean_without_c0": -cdist(means[:size, 1:], means[size:, 1:])}
    combined = np.concatenate([means[:, 1:], deviations[:, 1:]], axis=1)
    matrices["mean_std_cosine_without_c0"] = cosine_matrix(combined[:size], combined[size:])
    max_score_error = float(np.max(np.abs(stored_scores - matrices["original_mean_cosine"])))
    if max_score_error > 1e-12:
        raise ValueError("Scores persistidos divergem do cálculo independente.")
    published_metrics_path = args.scores.parent / "evaluation" / "metrics.json"
    published_metrics = json.loads(published_metrics_path.read_text())
    diagnostic = summarize(matrices["original_mean_cosine"], protocol.candidate_ids)
    actual_ranks = {query["query_id"]: query["metrics"]["rr"] for query in published_metrics["queries"]
                    if query["branch"] == "mfcc"}
    if set(actual_ranks) != set(protocol.query_ids) or any(
        actual_ranks[query] != 1 / diagnostic["relevant_ranks"][i] for i, query in enumerate(protocol.query_ids)
    ):
        raise ValueError("Ranking/métricas persistidos divergem da avaliação independente.")
    controls = {"same_recording": summarize(cosine_matrix(means[:size], means[:size]), protocol.query_ids),
                "reverse_direction": summarize(cosine_matrix(means[size:], means[:size]), protocol.query_ids)}
    first_half = np.stack([values[t][:, :values[t].shape[1] // 2].mean(axis=1) for t in protocol.query_ids])
    second_half = np.stack([values[t][:, values[t].shape[1] // 2:].mean(axis=1) for t in protocol.query_ids])
    controls["same_recording_first_half_vs_second_half"] = summarize(cosine_matrix(first_half, second_half), protocol.query_ids)
    # Um embaralhamento por gravação, independente dos labels e do parceiro.
    shuffled_means = np.stack([values[t][:, np.random.default_rng(args.seed + i).permutation(values[t].shape[1])].mean(axis=1)
                               for i, t in enumerate(ids)])
    controls["shuffled_frames_mean_cosine"] = summarize(cosine_matrix(shuffled_means[:size], shuffled_means[size:]), protocol.candidate_ids)
    shuffle_mean_error = float(np.max(np.abs(means - shuffled_means)))
    blocks = {track: temporal_blocks(values[track][1:], args.blocks) for track in ids}
    dtw = DTWMatcher(DTWConfig(max_cells=args.blocks ** 2))
    for variant in ("raw", "per_recording_zscore", "per_recording_zscore_shuffled"):
        sequences = {}
        for i, track in enumerate(ids):
            sequence = blocks[track]
            if variant != "raw":
                sequence = per_recording_zscore(sequence)
            if variant.endswith("shuffled"):
                sequence = sequence[:, np.random.default_rng(args.seed + i).permutation(args.blocks)]
            sequences[track] = RepresentationArtifact(track, "mfcc_diagnostic_blocks", "1", sequence,
                                                       "diagnostic", artifacts[track].audio_checksum,
                                                       {"axes": ["coefficient", "frame"]})
        scores = np.zeros((size, size))
        for i, query in enumerate(protocol.query_ids):
            for j, candidate in enumerate(protocol.candidate_ids):
                scores[i, j] = -dtw.score(sequences[query], sequences[candidate]).raw_score
        name = f"dtw_{args.blocks}_{variant}"
        matrices[name] = scores
        logging.info("diagnostic_completed variant=%s top1=%s", name, summarize(scores, protocol.candidate_ids)["top1_count"])
    # Reextração atual e referência librosa em três faixas pré-definidas.
    native_checks = []
    tracks = {track.track_id: track for track in dataset.tracks()}
    for index in (0, size // 2, size - 1):
        track = protocol.query_ids[index]
        audio = AudioLoader().load(tracks[track])
        fresh = MFCCExtractor().extract(audio)
        reference = librosa.feature.mfcc(y=audio.samples[:, 0].astype(np.float64), sr=audio.sample_rate,
                                         n_mfcc=20, n_fft=2048, hop_length=512, n_mels=128, dtype=np.float64)
        cache_error = float(np.max(np.abs(fresh.values - values[track])))
        reference_error = float(np.max(np.abs(fresh.values - reference)))
        if cache_error > 1e-9 or reference_error > 1e-9:
            raise ValueError("Reextração atual ou comparação librosa falhou.")
        native_checks.append({"track_id": track, "cache_max_absolute_error": cache_error,
                              "librosa_max_absolute_error": reference_error})
    c0_energy = means[:, 0] ** 2 / np.sum(means ** 2, axis=1)
    positive = stored_scores.diagonal()
    incorrect_scores = stored_scores.copy()
    np.fill_diagonal(incorrect_scores, -np.inf)
    ranking_margins = positive - incorrect_scores.max(axis=1)
    negative = stored_scores[~np.eye(size, dtype=bool)]
    report = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
              "scope": "exploratory_diagnosis_on_observed_test_not_hyperparameter_validation",
              "seed": args.seed, "blocks_per_recording": args.blocks,
              "protocol": protocol.to_dict(), "feature_audit": feature_audit,
              "source_scores": str(args.scores.resolve()), "source_scores_sha256": checksum(args.scores),
              "source_metrics_sha256": checksum(published_metrics_path), "script_sha256": checksum(Path(__file__)),
              "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "librosa": librosa.__version__},
              "checks": {"independent_score_max_absolute_error": max_score_error,
                         "all_persisted_query_ranks_match": True, "native_extraction": native_checks,
                         "shuffle_mean_max_absolute_error": shuffle_mean_error},
              "cases": {name: summarize(scores, protocol.candidate_ids) for name, scores in matrices.items()},
              "controls": controls, "dtw_config": asdict(dtw.config),
              "c0_fraction_of_mean_vector_squared_norm_percentiles": dict(zip(("min", "median", "max"), np.percentile(c0_energy, [0, 50, 100]).tolist())),
              "true_score_minus_best_wrong_percentiles": np.percentile(ranking_margins, [0, 50, 100]).tolist(),
              "top1_exact_tie_count": int(sum(np.sum(row == row.max()) > 1 for row in stored_scores)),
              "positive_cosine_percentiles": np.percentile(positive, [0, 50, 100]).tolist(),
              "negative_cosine_percentiles": np.percentile(negative, [0, 50, 100]).tolist(),
              "notes": ["DTW cases exclude C0 and use equal-duration blocks over the full recording, not beats.",
                        "Z-score is per coefficient within each recording; no corpus-level fit.",
                        "Shuffled DTW reorders blocks independently while preserving marginal block values.",
                        "All matrices use higher-is-better; DTW/euclidean distances are negated.",
                        "No production default, prior score artifact or benchmark result is replaced."]}
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        np.savez_compressed(args.output / "score_matrices.npz", **matrices,
                            query_ids=protocol.query_ids, candidate_ids=protocol.candidate_ids)
    except BaseException:
        shutil.rmtree(args.output)
        raise


if __name__ == "__main__":
    main()
