"""Localização do pacote e proveniência para checkout editável ou wheel instalado."""

from pathlib import Path
import subprocess
from typing import Any


def package_directory() -> Path:
    return Path(__file__).resolve().parents[1]


def runtime_root() -> Path:
    package = package_directory()
    if package.parent.name == "src" and (package.parent.parent / "pyproject.toml").is_file():
        return package.parent.parent
    return package.parent


def source_files(root: Path) -> dict[str, Path]:
    package = root / "src/mirfusion"
    if not package.is_dir():
        package = root / "mirfusion"
    sources = [*sorted(package.rglob("*.py")), root / "pyproject.toml"]
    sources.extend(root / "scripts" / filename for filename in (
        "run_experiment.py", "run_ablation.py", "run_fusion.py", "evaluate_scores.py"))
    return {str(path.relative_to(root)): path for path in sources if path.is_file()}


def git_state(root: Path) -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
            return result.stdout.strip() if result.returncode == 0 else None
        except OSError:
            return None
    status = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD") or None,
            "git_dirty": bool(status) if status is not None else None}
