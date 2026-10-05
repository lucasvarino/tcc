"""Identidade de uma gravação e sua associação a uma obra musical."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Track:
    """Uma gravação; versões da mesma obra compartilham o work_id.

    O caminho identifica o áudio de origem. A existência do arquivo deve ser
    validada pelo loader do dataset, sem acesso ao filesystem neste modelo.
    Metadados são opcionais e não participam da comparação de tracks.
    """

    track_id: str
    path: Path
    work_id: str
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)
