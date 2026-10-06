"""Contrato de extração independente de bibliotecas e modelos concretos."""

from typing import Protocol

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact


class RepresentationExtractor(Protocol):
    """Extrai uma representação, sem calcular scores ou executar fusão.

    Cada implementação mantém sua configuração e realiza o preprocessing
    específico necessário. O artefato retornado preserva track_id e checksum
    do áudio recebido, além do nome, versão e hash da configuração de extração.
    """

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact: ...
