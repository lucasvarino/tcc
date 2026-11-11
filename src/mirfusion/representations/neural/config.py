"""Configuração inicial deliberadamente restrita ao checkpoint MOVE oficial."""

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class MOVEConfig:
    model_dir: str = "artifacts/pretrained/move"
    device: str = "cpu"
    short_audio: str = "reject"

    def __post_init__(self) -> None:
        if not isinstance(self.model_dir, str) or not self.model_dir.strip():
            raise ValueError("model_dir deve ser um caminho não vazio.")
        if self.device != "cpu":
            raise ValueError("A primeira integração MOVE suporta somente device=cpu.")
        if self.short_audio not in ("reject", "zero_pad"):
            raise ValueError("short_audio deve ser reject ou zero_pad.")

    def resolve(self, base_dir: Path) -> "MOVEConfig":
        return replace(self, model_dir=str((base_dir / self.model_dir).resolve()))
