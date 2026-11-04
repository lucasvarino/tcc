"""Diretório exclusivo, snapshot de código e limpeza de execuções incompletas."""

from pathlib import Path
import shutil
from typing import Any

import yaml

from mirfusion.orchestration.checkpoints import file_hash, save_json
from mirfusion.orchestration.runtime import source_files, git_state


class FilesystemExperimentRepository:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()

    def initialize(self, directory: Path, configuration: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=False)
        try:
            (directory / "config.yaml").write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
            save_json(directory / "manifest.json", manifest)
            sources = source_files(self.project_root)
            hashes = {}
            for relative, source in sources.items():
                hashes[relative] = file_hash(source)
                target = directory / "source_snapshot" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if file_hash(target) != hashes[relative]:
                    raise RuntimeError("Código alterado durante o snapshot.")
            return {"source_hashes": hashes, **git_state(self.project_root)}
        except BaseException:
            self.rollback(directory)
            raise

    def complete(self, directory: Path, metadata: dict[str, Any], representations: dict[str, Any]) -> None:
        for relative, expected in metadata["source_hashes"].items():
            if file_hash(self.project_root / relative) != expected:
                raise RuntimeError("Código alterado durante a execução; repita em saída nova.")
        save_json(directory / "representation_manifest.json", representations)
        save_json(directory / "metadata.json", metadata)

    def rollback(self, directory: Path) -> None:
        shutil.rmtree(directory)
