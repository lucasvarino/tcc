"""Cache local de representações NumPy com identidade e integridade explícitas."""

from collections import OrderedDict
from collections.abc import Iterator, Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from mirfusion.domain.models import RepresentationArtifact
from mirfusion.domain.protocols.repositories import RepresentationRepository


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class NumpyRepresentationRepository:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _directory(self, key: str) -> Path:
        if not isinstance(key, str) or re.fullmatch(r"[0-9a-f]{64}", key) is None:
            raise ValueError("Chave de cache deve ser SHA-256 hexadecimal.")
        return self.root / key

    def exists(self, key: str) -> bool:
        path = self._directory(key)
        return (path / "metadata.json").is_file() and (path / "values.npy").is_file()

    def save(self, key: str, artifact: RepresentationArtifact) -> None:
        target = self._directory(key)
        if target.exists():
            raise FileExistsError(target)
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".representation-", dir=self.root) as temporary:
            temporary = Path(temporary)
            np.save(temporary / "values.npy", artifact.values, allow_pickle=False)
            document = {"schema_version": 1, "cache_key": key, "track_id": artifact.track_id,
                        "representation_name": artifact.representation_name,
                        "representation_version": artifact.representation_version,
                        "extractor_config_hash": artifact.extractor_config_hash,
                        "audio_checksum": artifact.audio_checksum, "metadata": artifact.metadata,
                        "values_sha256": _file_hash(temporary / "values.npy")}
            (temporary / "metadata.json").write_text(json.dumps(document, sort_keys=True, allow_nan=False) + "\n")
            os.rename(temporary, target)

    def load(self, key: str) -> RepresentationArtifact:
        directory = self._directory(key)
        document = json.loads((directory / "metadata.json").read_text())
        if document.get("schema_version") != 1 or document.get("cache_key") != key:
            raise ValueError("Identidade ou versão de cache incompatível.")
        if _file_hash(directory / "values.npy") != document["values_sha256"]:
            raise ValueError("Checksum da representação diverge do cache.")
        return RepresentationArtifact(document["track_id"], document["representation_name"],
                                      document["representation_version"], np.load(directory / "values.npy", allow_pickle=False),
                                      document["extractor_config_hash"], document["audio_checksum"], document["metadata"])


class CachedRepresentationMapping(Mapping[str, RepresentationArtifact]):
    """Mapping de artefatos com LRU limitado por bytes, para ScoreBranch.

    Não materializa todas as representações em RAM durante o preflight.
    """

    def __init__(self, keys: Mapping[str, str], repository: RepresentationRepository,
                 max_bytes: int = 256 * 1024 ** 2) -> None:
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes deve ser inteiro positivo.")
        self.keys = dict(keys)
        self.repository = repository
        self.max_bytes = max_bytes
        self._cache: OrderedDict[str, RepresentationArtifact] = OrderedDict()
        self._bytes = 0

    def __len__(self) -> int:
        return len(self.keys)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys)

    def __getitem__(self, track_id: str) -> RepresentationArtifact:
        if track_id in self._cache:
            self._cache.move_to_end(track_id)
            return self._cache[track_id]
        artifact = self.repository.load(self.keys[track_id])
        if artifact.track_id != track_id:
            raise ValueError("track_id do cache diverge do mapping.")
        while self._cache and self._bytes + artifact.values.nbytes > self.max_bytes:
            _, removed = self._cache.popitem(last=False)
            self._bytes -= removed.values.nbytes
        self._cache[track_id] = artifact
        self._bytes += artifact.values.nbytes
        return artifact
