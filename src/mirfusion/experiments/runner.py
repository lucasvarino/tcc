"""Serviço sequencial: artefatos → scores → fusão opcional → ranking → avaliação.

Não conhece extractors concretos nem implementações de armazenamento.
"""

from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from mirfusion.domain.models import ExperimentResult, FusionInput, RepresentationArtifact, SimilarityScore
from mirfusion.orchestration.checkpoints import digest
from mirfusion.orchestration.pipeline import ExperimentPipeline, RepresentationBranch


def _validate_artifact(artifact: RepresentationArtifact, branch: RepresentationBranch,
                       track_id: str, checksum: str) -> None:
    if (artifact.track_id, artifact.audio_checksum, artifact.representation_name, artifact.representation_version) != (
            track_id, checksum, branch.extractor.name, branch.extractor.version):
        raise ValueError("Identidade/proveniência do artefato diverge da branch ou do áudio.")


class ExperimentRunner:
    def __init__(self, pipeline: ExperimentPipeline) -> None:
        self.pipeline = pipeline

    def run(self, output_directory: Path | None = None) -> ExperimentResult:
        pipeline = self.pipeline
        started = datetime.now(timezone.utc)
        experiment_id = f"{pipeline.name}_{started.strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}"
        output = (Path(output_directory) if output_directory is not None else pipeline.results_dir / experiment_id).resolve()
        repository = pipeline.experiment_repository
        provenance = repository.initialize(output, pipeline.configuration, pipeline.manifest)
        logging.info("experiment_started id=%s output=%s", experiment_id, output)
        try:
            keys, representations, extraction_counts = self._extract()
            mappings = {name: pipeline.representation_mapping(branch_keys) for name, branch_keys in keys.items()}
            loaders = {}
            for branch in pipeline.branches:
                def score(query: str, candidate: str, branch: RepresentationBranch = branch) -> SimilarityScore:
                    artifacts = mappings[branch.name]
                    result = branch.matcher.score(artifacts[query], artifacts[candidate])
                    expected = (query, candidate, branch.extractor.name, branch.matcher.name)
                    if (result.query_id, result.candidate_id, result.representation, result.matcher) != expected:
                        raise ValueError("O matcher retornou identidade incompatível com a branch.")
                    return result
                loaders[branch.name] = score
            metadata = {**provenance, "configuration": pipeline.configuration,
                        "experiment_id": experiment_id, "started_at": started.isoformat(),
                        "versions": pipeline.versions, "dependencies": pipeline.dependencies,
                        "dataset_manifest": pipeline.manifest,
                        "components": {branch.name: {"extractor": branch.extraction_signature,
                            "matcher": {"name": branch.matcher.name, "version": getattr(branch.matcher, "version", None),
                                        "parameters": branch.matcher_parameters}} for branch in pipeline.branches},
                        "extraction": extraction_counts}
            raw = pipeline.score_builder.build_from_scores(experiment_id, pipeline.folds, loaders, metadata)
            logging.info("matching_completed id=%s records=%d", experiment_id, len(raw.records))
            model_directory = None
            if pipeline.fusion is not None:
                pipeline.score_repository.save(raw, output / "raw_scores.parquet")
                fused = pipeline.fusion.run(raw, experiment_id)
                table = fused.table
                model_directory = output / "models"
                for fold_id, state in fused.models.items():
                    path = pipeline.model_repository.save_fold(fold_id, state, model_directory)
                    model = pipeline.model_repository.load_fold(path, list(pipeline.fusion.feature_order))
                    for record in table.records:
                        if str(record.fold_id) == fold_id and record.branch.startswith("fusion:"):
                            input = FusionInput(record.score.query_id, record.score.candidate_id,
                                                record.score.metadata["raw_scores"])
                            if model.predict_score(input) != record.score.raw_score:
                                raise RuntimeError("Modelo recarregado diverge dos scores produzidos.")
                metadata["fusion_models"] = fused.models
            else:
                table = raw
            pipeline.score_repository.save(table, output / "scores.parquet")
            restored = pipeline.score_repository.load(output / "scores.parquet")
            if restored.records != table.records:
                raise RuntimeError("Scores relidos divergem da execução.")
            rankings = pipeline.ranking_builder.build(restored)
            report = pipeline.evaluator.evaluate(rankings)
            pipeline.evaluation_repository.save(report, output / "evaluation", {"experiment_id": experiment_id})
            metrics = {summary.branch: dict(summary.metrics) for summary in report.summaries}
            metadata.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat(),
                            raw_score_count=len(raw.records), score_count=len(table.records),
                            ranking_count=len(rankings), metrics=metrics)
            repository.complete(output, metadata, representations)
            logging.info("experiment_completed id=%s rankings=%d output=%s", experiment_id, len(rankings), output)
            return ExperimentResult(experiment_id=experiment_id, metrics=metrics, config=pipeline.configuration,
                                    output_directory=output, score_artifact_path=output / "scores.parquet",
                                    ranking_artifact_path=output / "evaluation/rankings.parquet",
                                    model_artifact_path=model_directory)
        except BaseException:
            repository.rollback(output)
            raise

    def _extract(self) -> tuple[dict[str, dict[str, str]], dict[str, Any], dict[str, int]]:
        pipeline = self.pipeline
        repository = pipeline.representation_repository
        checksums = {row["track_id"]: row["checksum"] for row in pipeline.manifest["tracks"]}
        keys = {branch.name: {} for branch in pipeline.branches}
        manifest = {branch.name: {} for branch in pipeline.branches}
        counts = {"cache_hits": 0, "extracted": 0}
        for track in pipeline.tracks:
            if pipeline.audio_fingerprint(track) != checksums[track.track_id]:
                raise ValueError("Áudio alterado após a construção do pipeline; reconstrua o plano.")
            audio, prepared = None, None
            for branch in pipeline.branches:
                signature = digest(branch.extraction_signature)
                checksum = checksums[track.track_id]
                key = digest({"schema_version": 1, "track_id": track.track_id, "audio_checksum": checksum,
                              "extractor_signature": signature})
                if repository.exists(key):
                    artifact = repository.load(key)
                    counts["cache_hits"] += 1
                    logging.info("feature_cache_hit track=%s branch=%s", track.track_id, branch.name)
                else:
                    if audio is None:
                        audio = pipeline.audio_reader.load(track)
                        if audio.track_id != track.track_id or audio.checksum != checksum:
                            raise ValueError("Áudio alterado após a construção do pipeline.")
                        prepared = pipeline.preprocessor.process(audio)
                    artifact = branch.extractor.extract(prepared)
                    _validate_artifact(artifact, branch, track.track_id, checksum)
                    original_hash = artifact.extractor_config_hash
                    configuration = dict(artifact.metadata.get("configuration", {}))
                    configuration["pipeline_preprocessing"] = pipeline.configuration["preprocessing"]
                    # Mantém o hash interno e inclui explicitamente o preprocessing externo.
                    artifact = replace(artifact,
                        extractor_config_hash=digest({"extractor_config_hash": original_hash, "pipeline_signature": signature}),
                        metadata={**artifact.metadata, "configuration": configuration,
                                  "pipeline_cache": {"signature_sha256": signature, "extractor_config_hash": original_hash},
                                  "pipeline_input": {"original_sample_rate": audio.sample_rate,
                                      "sample_rate": prepared.sample_rate, "original_shape": list(audio.samples.shape),
                                      "shape": list(prepared.samples.shape), "original_duration_seconds": audio.duration_seconds,
                                      "duration_seconds": prepared.duration_seconds}})
                    repository.save(key, artifact)
                    counts["extracted"] += 1
                    logging.info("feature_extracted track=%s branch=%s", track.track_id, branch.name)
                _validate_artifact(artifact, branch, track.track_id, checksum)
                cache = artifact.metadata.get("pipeline_cache", {})
                if cache.get("signature_sha256") != signature or artifact.extractor_config_hash != digest({
                        "extractor_config_hash": cache.get("extractor_config_hash"), "pipeline_signature": signature}):
                    raise ValueError("Configuração do artefato em cache diverge do pipeline.")
                keys[branch.name][track.track_id] = key
                manifest[branch.name][track.track_id] = {"cache_key": key, "audio_checksum": checksum,
                    "extractor_config_hash": artifact.extractor_config_hash, "shape": list(artifact.values.shape),
                    "dtype": str(artifact.values.dtype), "input": artifact.metadata["pipeline_input"]}
        return keys, manifest, counts
