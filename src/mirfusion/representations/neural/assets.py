"""Recursos oficiais imutáveis: download é explícito, nunca durante extração."""

import hashlib
from pathlib import Path

MOVE_REVISION = "f86d27160407d6f47c3db2bbc77e518de8564054"
CREMA_REVISION = "78eb33beabdb62836d3744cc0bb6eb21b165eee6"
ASSETS = {
    "move_model.py": (
        f"https://raw.githubusercontent.com/furkanyesiler/move/{MOVE_REVISION}/models/move_model.py",
        "9a0dc8c36270a7a10ac4b56a3aa282d73847d550a38e591f8070b289c431c005"),
    "model_move.pt": (
        f"https://raw.githubusercontent.com/furkanyesiler/move/{MOVE_REVISION}/saved_models/model_move.pt",
        "b398be0834ee705b899f9d34e9d506f10c189b8f80513770762aedd37f63d8e4"),
    "crema-0.1.0.h5": (
        f"https://raw.githubusercontent.com/bmcfee/crema/{CREMA_REVISION}/training/chords/resources/model.h5",
        "9e8dab33ecf9422d6d79b103501f3ed91cc90a382e5b32e7b2b77f72f645c04f"),
}


def verify_assets(directory: Path) -> dict[str, str]:
    result = {}
    for name, (_, expected) in ASSETS.items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f"Recurso MOVE ausente: {path}. Execute scripts/download_move_models.py.")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 inválido para recurso MOVE: {path}")
        result[name] = actual
    return result
