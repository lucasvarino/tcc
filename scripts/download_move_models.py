"""Baixa recursos oficiais em revisões fixas; confere SHA-256 antes de instalar."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mirfusion.representations.neural.assets import ASSETS, MOVE_REVISION, CREMA_REVISION, verify_assets


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ASSETS.items():
        target = directory / name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Recurso existente com SHA-256 diferente: {target}")
            continue
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            with urlopen(url, timeout=60) as response, path.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"SHA-256 inválido no download de {name}.")
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
    manifest = {"move_revision": MOVE_REVISION, "crema_revision": CREMA_REVISION,
                "assets": {name: {"url": url, "sha256": sha} for name, (url, sha) in ASSETS.items()},
                "verified": verify_assets(directory),
                "licenses": {"move": "https://github.com/furkanyesiler/move/blob/" + MOVE_REVISION + "/LICENSE",
                             "crema": "https://github.com/bmcfee/crema/tree/" + CREMA_REVISION}}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pretrained/move"))
    args = parser.parse_args()
    download(args.output.resolve())
