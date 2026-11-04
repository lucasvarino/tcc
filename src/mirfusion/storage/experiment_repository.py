"""Diretório exclusivo, snapshot de código e limpeza de execuções incompletas."""

from pathlib import Path
import shutil
import subprocess
from typing import Any

import yaml

from mirfusion.orchestration.checkpoints import file_hash, save_json


class FilesystemExperimentRepository:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()

    def initialize(self, directory: Path, configuration: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=False)
        try:
            (directory / "config.yaml").write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
            save_json(directory / "manifest.json", manifest)
            sources = [*sorted((self.project_root / "src/mirfusion").rglob("*.py")),
                       self.project_root / "pyproject.toml", self.project_root / "scripts/run_experiment.py",
                       self.project_root / "scripts/run_ablation.py"]
            hashes = {}
            for source in sources:
                if not source.is_file():
                    continue
                relative = source.relative_to(self.project_root)
                hashes[str(relative)] = file_hash(source)
                target = directory / "source_snapshot" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if file_hash(target) != hashes[str(relative)]:
                    raise RuntimeError("Código alterado durante o snapshot.")
            def git(*args: str) -> str | None:
                try:
                    run = subprocess.run(["git", *args], cwd=self.project_root, capture_output=True, text=True, check=False)
                    return run.stdout.strip() if run.returncode == 0 else None
                except OSError:
                    return None
            status = git("status", "--porcelain")
            return {"source_hashes": hashes, "git_commit": git("rev-parse", "HEAD"),
                    "git_dirty": bool(status) if status is not None else None}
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
