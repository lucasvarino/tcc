"""Persistência dos modelos de fold, com metadata JSON e estado joblib."""

from pathlib import Path
from typing import Any

import joblib

from mirfusion.domain.protocols.execution import ScorePredictor
from mirfusion.fusion import load_fold_model
from mirfusion.orchestration.checkpoints import save_json


class FilesystemModelRepository:
    def save_fold(self, fold_id: str, state: dict[str, Any], directory: Path) -> Path:
        path = directory / f"fold_{fold_id}.json"
        save_json(path, state)
        if "fitted" in state["fusion"]:
            path = directory / f"fold_{fold_id}.joblib"
            with path.open("xb") as output:
                joblib.dump(state, output)
        return path

    def load_fold(self, path: Path, available_features: list[str]) -> ScorePredictor:
        return load_fold_model(path, available_features)
