"""Referências de versões relevantes para cada gravação."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GroundTruth:
    """IDs relevantes por query, excluindo a própria gravação."""

    relevant_tracks: dict[str, tuple[str, ...]]

    def relevant_for(self, query_id: str) -> tuple[str, ...]:
        """Retorna as referências; IDs desconhecidos levantam KeyError."""
        return self.relevant_tracks[query_id]
