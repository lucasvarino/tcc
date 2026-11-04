"""Geração de scores a partir de artefatos prontos, sem lógica de extração."""

from dataclasses import dataclass
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mirfusion.domain.models import RepresentationArtifact, SimilarityScore
from mirfusion.domain.models.cross_list import CrossListProtocol
from mirfusion.domain.models.retrieval import RetrievalFold, validate_folds
from mirfusion.domain.models.score_table import ScoreRecord, ScoreTable
from mirfusion.domain.protocols import Matcher


@dataclass(frozen=True)
class ScoreBranch:
    name: str
    matcher: Matcher
    artifacts: Mapping[str, RepresentationArtifact]


class ScoreDatasetBuilder:
    def build_from_scores(
        self, experiment_id: str, folds: Sequence[RetrievalFold],
        loaders: Mapping[str, Callable[[str, str], SimilarityScore]], metadata: dict[str, Any] | None = None,
    ) -> ScoreTable:
        """Materializa scores brutos prontos, sem acesso a representações.

        O protocolo e todas as validações finais são os mesmos de build().
        Cada par dirigido é lido uma vez e reutilizado nos folds aplicáveis.
        """
        folds = tuple(folds)
        validate_folds(folds)
        if not loaders or any(not isinstance(name, str) or not name.strip() for name in loaders):
            raise ValueError("Forneça loaders com nomes de branches não vazios.")
        cached = {}
        records = []
        for fold in folds:
            for split in ("train", "test"):
                partition = getattr(fold, split)
                for query in partition.track_ids:
                    for candidate in partition.track_ids:
                        if query == candidate:
                            continue
                        query_work, candidate_work = fold.track_work_ids[query], fold.track_work_ids[candidate]
                        for branch, loader in loaders.items():
                            key = (branch, query, candidate)
                            if key not in cached:
                                score = loader(query, candidate)
                                if (score.query_id, score.candidate_id) != (query, candidate):
                                    raise ValueError("Score carregado diverge do par solicitado.")
                                cached[key] = score
                            records.append(ScoreRecord(branch, fold.fold_id, split, query_work, candidate_work,
                                                       int(query_work == candidate_work), partition.gallery_size, cached[key]))
        return ScoreTable(experiment_id, folds, tuple(records), metadata or {})

    def build(
        self, experiment_id: str, folds: Sequence[RetrievalFold], branches: Sequence[ScoreBranch],
        metadata: dict[str, Any] | None = None,
    ) -> ScoreTable:
        folds, branches = tuple(folds), tuple(branches)
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("experiment_id deve ser uma string não vazia.")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata deve ser um dicionário.")
        if len(folds) < 2 or not branches:
            raise ValueError("Forneça pelo menos dois folds e uma branch.")
        validate_folds(folds)
        self._validate_branches(branches, set(folds[0].track_work_ids))
        records = []
        for fold in folds:
            for split in ("train", "test"):
                partition = getattr(fold, split)
                for query_id in partition.track_ids:
                    for candidate_id in partition.track_ids:
                        if query_id == candidate_id:
                            continue
                        query_work = fold.track_work_ids[query_id]
                        candidate_work = fold.track_work_ids[candidate_id]
                        for branch in branches:
                            records.append(self._match_record(branch, query_id, candidate_id, query_work,
                                                              candidate_work, fold.fold_id, split,
                                                              partition.gallery_size))
        return ScoreTable(experiment_id, folds, tuple(records), metadata or {})

    @staticmethod
    def _validate_branches(branches: Sequence[ScoreBranch], expected: set[str]) -> None:
        if not branches:
            raise ValueError("Forneça ao menos uma branch.")
        names = [branch.name for branch in branches]
        if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
            raise ValueError("Nomes de branches devem ser não vazios e únicos.")
        # Falha antes de executar qualquer matcher se algum artefato faltar.
        for branch in branches:
            if set(branch.artifacts) != expected:
                raise ValueError(f"Artefatos da branch {branch.name} não correspondem às faixas do protocolo.")
            for track_id, artifact in branch.artifacts.items():
                if artifact.track_id != track_id:
                    raise ValueError("Chave do artefato diverge de track_id.")

    @staticmethod
    def _match_record(branch: ScoreBranch, query_id: str, candidate_id: str, query_work: str,
                      candidate_work: str, fold_id: int, split: str, gallery_size: int) -> ScoreRecord:
        score = branch.matcher.score(branch.artifacts[query_id], branch.artifacts[candidate_id])
        if (score.query_id, score.candidate_id, score.representation, score.matcher) != (
            query_id, candidate_id, branch.artifacts[query_id].representation_name, branch.matcher.name,
        ):
            raise ValueError("O matcher retornou identidade incompatível com o par solicitado.")
        return ScoreRecord(branch.name, fold_id, split, query_work, candidate_work,
                           int(query_work == candidate_work), gallery_size, score)

    def build_cross_list(
        self, experiment_id: str, protocol: CrossListProtocol, branches: Sequence[ScoreBranch],
        metadata: dict[str, Any] | None = None,
    ) -> ScoreTable:
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("experiment_id deve ser uma string não vazia.")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata deve ser um dicionário.")
        branches = tuple(branches)
        self._validate_branches(branches, set(protocol.track_work_ids))
        records = tuple(self._match_record(
            branch, query, candidate, protocol.track_work_ids[query], protocol.track_work_ids[candidate],
            0, "test", len(protocol.candidate_ids),
        ) for query in protocol.query_ids for candidate in protocol.candidate_ids for branch in branches)
        return ScoreTable(experiment_id, (), records, metadata or {}, protocol)
