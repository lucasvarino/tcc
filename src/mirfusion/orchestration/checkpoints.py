"""Persistência e checkpoints reutilizáveis pelos scripts experimentais."""

from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

from mirfusion.domain.models import SimilarityScore


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(document: dict) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(encoded)
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class CheckpointMatcher:
    """Adaptador de execução: algoritmo continua em LocalAlignmentMatcher."""

    def __init__(self, matcher, keys, root: Path, signature: dict, gallery_size: int) -> None:
        self.matcher, self.keys, self.root, self.signature = matcher, keys, root, signature
        self.gallery_size = gallery_size
        self.count, self.hits = 0, 0

    @property
    def name(self):
        return self.matcher.name

    def score(self, query, candidate):
        key = digest({"query_key": self.keys[query.track_id], "candidate_key": self.keys[candidate.track_id],
                      "matcher": self.signature})
        path = self.root / f"{key}.json"
        if path.exists():
            score = SimilarityScore(**json.loads(path.read_text()))
            if (score.query_id, score.candidate_id, score.matcher, score.higher_is_better) != (
                query.track_id, candidate.track_id, self.name, True
            ) or score.metadata.get("configuration") != asdict(self.matcher.config):
                raise ValueError("Checkpoint de score incompatível.")
            self.hits += 1
        else:
            score = self.matcher.score(query, candidate)
            save_json(path, asdict(score))
        self.count += 1
        if self.count % self.gallery_size == 0:
            logging.info("query_scored count=%d query=%s cache_hits=%d", self.count // self.gallery_size,
                         query.track_id, self.hits)
        return score
