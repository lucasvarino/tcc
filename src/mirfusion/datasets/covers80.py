"""Loader dos pares oficiais de Covers80, independente de mirdata."""

import hashlib
from pathlib import Path

from mirfusion.domain.models.cross_list import CrossListProtocol

from .manifest import ManifestDataset


def _checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Covers80Dataset(ManifestDataset):
    """Lê a pasta covers32k, exigindo 80 pares válidos e distintos.

    Aceita list1.list/list2.list ou list1.txt/list2.txt. A posição nas
    listas indica correspondência entre versões, não original e cover.
    """

    def __init__(self, root: Path) -> None:
        root = root.resolve()
        lists = []
        for name in ("list1", "list2"):
            candidates = [root / f"{name}{extension}" for extension in (".list", ".txt")]
            existing = [path for path in candidates if path.is_file()]
            if len(existing) != 1:
                raise ValueError(f"Esperada exatamente uma lista {name}.list ou {name}.txt.")
            lists.append(existing[0])
        entries = [path.read_text(encoding="utf-8").splitlines() for path in lists]
        if any(len(items) != 80 for items in entries):
            raise ValueError("Covers80 deve conter exatamente 80 entradas em cada lista.")

        records = []
        works: set[str] = set()
        for index, pair in enumerate(zip(*entries), start=1):
            paths = []
            for entry in pair:
                entry = entry.strip()
                if not entry:
                    raise ValueError(f"Par {index}: entrada vazia.")
                path = Path(entry if entry.endswith(".mp3") else entry + ".mp3")
                resolved = (root / path).resolve()
                if path.is_absolute() or not resolved.is_relative_to(root):
                    raise ValueError(f"Par {index}: caminho fora da raiz.")
                if not resolved.is_file():
                    raise FileNotFoundError(resolved)
                paths.append(path)
            if paths[0].parent != paths[1].parent or paths[0].parent == Path("."):
                raise ValueError(f"Par {index}: versões devem estar na mesma pasta de obra.")
            work_id = paths[0].parent.as_posix()
            if work_id in works:
                raise ValueError(f"Obra repetida: {work_id}")
            works.add(work_id)
            for path in paths:
                records.append({
                    "track_id": path.as_posix(),
                    "work_id": work_id,
                    "path": path.as_posix(),
                    "checksum": _checksum(root / path),
                })

        selected = {record["path"] for record in records}
        excluded = [
            {"path": path.relative_to(root).as_posix(), "reason": "not_in_official_lists"}
            for path in sorted(root.rglob("*.mp3"))
            if path.relative_to(root).as_posix() not in selected
        ]
        document = {
            "schema_version": 1,
            "dataset": "covers80",
            "dataset_version": "covers32k",
            "source_audio_limitations": "MP3 mono 16 kHz 32 kbps; reamostragem não recupera informação ausente",
            "source": "https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/",
            "checksum_algorithm": "sha256",
            "source_lists": [{"path": path.name, "checksum": _checksum(path)} for path in lists],
            "tracks": records,
            "exclusions": excluded,
        }
        self._load_document(document, root)
        self._official_lists = {"list1": tuple(record["track_id"] for record in records[::2]),
                                "list2": tuple(record["track_id"] for record in records[1::2])}

    @property
    def source_lists(self) -> list[dict[str, str]]:
        return [dict(item) for item in self._document["source_lists"]]

    def reference_protocol(self, direction: str = "list1_to_list2") -> CrossListProtocol:
        if direction not in ("list1_to_list2", "list2_to_list1"):
            raise ValueError("Direção deve ser list1_to_list2 ou list2_to_list1.")
        query_list, candidate_list = direction.split("_to_")
        return CrossListProtocol(self._official_lists[query_list], self._official_lists[candidate_list],
                                 {track.track_id: track.work_id for track in self.tracks()}, direction)
