"""Fábricas de datasets; cada adaptador resolve seus próprios parâmetros."""

from pathlib import Path
from typing import Any

from .covers80 import Covers80Dataset
from .manifest import ManifestDataset


def _covers80(root: Path, params: dict[str, Any], base_dir: Path) -> Covers80Dataset:
    if params:
        raise ValueError("Covers80 não aceita dataset.params.")
    return Covers80Dataset(root)


def _manifest(root: Path, params: dict[str, Any], base_dir: Path) -> ManifestDataset:
    if set(params) != {"manifest_path"} or not isinstance(params["manifest_path"], str) or not params["manifest_path"].strip():
        raise ValueError("Manifest requer dataset.params.manifest_path.")
    path = (base_dir / params["manifest_path"]).resolve()
    return ManifestDataset(path, root)


DATASET_REGISTRY = {"covers80": _covers80, "manifest": _manifest}
