"""Leitura de um manifesto JSON com caminhos relativos ao diretório de áudio."""

from copy import deepcopy
import json
import hashlib
from pathlib import Path

from mirfusion.domain.models import GroundTruth, Track


class ManifestDataset:
    """Carrega registros locais, sem decodificar ou modificar os áudios.

    O manifesto contém uma lista `tracks`, com `track_id`, `work_id`,
    `path` relativo à raiz e um objeto opcional `metadata` por registro.
    Grupos com uma única gravação são permitidos, mas não têm positivos.
    """

    def __init__(self, manifest_path: Path, root: Path) -> None:
        root = root.resolve()
        self.resolved_params = {"manifest_path": str(manifest_path.resolve())}
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._load_document(document, root)

    def _load_document(self, document: dict, root: Path) -> None:
        """Valida registros compartilhados pelos loaders locais."""
        if not isinstance(document, dict) or not isinstance(document.get("tracks"), list):
            raise ValueError("O manifesto deve conter uma lista 'tracks'.")
        if not document["tracks"]:
            raise ValueError("O manifesto não pode estar vazio.")

        tracks: list[Track] = []
        ids: set[str] = set()
        paths: set[Path] = set()
        for index, record in enumerate(document["tracks"]):
            if not isinstance(record, dict):
                raise ValueError(f"Registro {index}: esperado um objeto.")
            for key in ("track_id", "work_id", "path"):
                if not isinstance(record.get(key), str) or not record[key].strip():
                    raise ValueError(f"Registro {index}: '{key}' deve ser texto não vazio.")
            metadata = record.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"Registro {index}: 'metadata' deve ser um objeto.")

            relative_path = Path(record["path"])
            path = (root / relative_path).resolve()
            if relative_path.is_absolute() or not path.is_relative_to(root):
                raise ValueError(f"Registro {index}: caminho deve estar dentro da raiz.")
            if not path.is_file():
                raise FileNotFoundError(path)
            if record["track_id"] in ids:
                raise ValueError(f"track_id duplicado: {record['track_id']}")
            if path in paths:
                raise ValueError(f"Arquivo de áudio duplicado: {record['path']}")
            checksum = record.get("checksum")
            if checksum is not None:
                if not isinstance(checksum, str) or len(checksum) != 64 or any(
                    character not in "0123456789abcdef" for character in checksum
                ):
                    raise ValueError(f"Registro {index}: checksum SHA-256 inválido.")
                with path.open("rb") as audio_file:
                    actual = hashlib.file_digest(audio_file, "sha256").hexdigest()
                if actual != checksum:
                    raise ValueError(f"Checksum divergente: {record['path']}")
            ids.add(record["track_id"])
            paths.add(path)
            tracks.append(Track(record["track_id"], path, record["work_id"], metadata))
        self._tracks = tuple(tracks)
        self._document = document

    @property
    def manifest_metadata(self) -> dict:
        """Fonte, versão, listas e exclusões sem expor a lista de faixas mutável."""
        return deepcopy({key: value for key, value in self._document.items() if key != "tracks"})

    def save_manifest(self, path: Path) -> None:
        """Salva o manifesto preservando metadados de origem e caminhos relativos.

        A raiz dos áudios deve ser informada novamente ao carregar o arquivo.
        """
        path.write_text(
            json.dumps(self._document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def tracks(self) -> tuple[Track, ...]:
        return self._tracks

    def groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for track in self._tracks:
            groups.setdefault(track.work_id, []).append(track.track_id)
        return groups

    def ground_truth(self) -> GroundTruth:
        return GroundTruth({
            query_id: tuple(candidate for candidate in group if candidate != query_id)
            for group in self.groups().values()
            for query_id in group
        })
