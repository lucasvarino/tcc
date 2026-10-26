"""Contrato de comparação sem conhecimento de extratores concretos."""

from typing import Protocol

from mirfusion.domain.models import RepresentationArtifact, SimilarityScore


class Matcher(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def score(
        self, query: RepresentationArtifact, candidate: RepresentationArtifact,
    ) -> SimilarityScore: ...
