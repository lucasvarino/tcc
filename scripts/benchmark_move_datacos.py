"""Benchmark de reprodução MOVE/Da-TACOS, separado do pipeline de áudio.

Consome os ZIPs oficiais sem descompactá-los, aplica o stride temporal 8 do
script oficial e persiste embeddings retomáveis. Nunca treina nem extrai áudio.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import inspect
import json
import logging
from pathlib import Path
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py
import numpy as np
import torch

from mirfusion.representations.neural import MOVEConfig
from mirfusion.representations.neural.move import MOVEBackend


EXPECTED_ARCHIVES = {
    "da-tacos_metadata.zip": "b8aed83c45687a6bac76de3da1799237",
    "da-tacos_benchmark_subset_crema.zip": "c702a3b97a60081311bf8e7fae7b433b",
}


def fingerprint(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def metadata_tracks(path: Path) -> list[dict]:
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("da-tacos_metadata/da-tacos_benchmark_subset_metadata.json"))
    tracks = [{"track_id": pid, "work_id": wid} for wid, performances in data.items() for pid in performances]
    if len(tracks) != 15000 or len({t["track_id"] for t in tracks}) != 15000:
        raise ValueError("Da-TACOS deve conter exatamente 15.000 performances únicas.")
    if Counter(Counter(t["work_id"] for t in tracks).values()) != {1: 2000, 13: 1000}:
        raise ValueError("Esperadas 1.000 obras com 13 performances e 2.000 distratores únicos.")
    return tracks


def read_pitch(archive: zipfile.ZipFile, track: dict) -> np.ndarray:
    name = ("da-tacos_benchmark_subset_crema/" + track["work_id"] + "_crema/"
            + track["track_id"] + "_crema.h5")
    # h5py lê somente o dataset numérico; não desserializa objetos deepdish/pickle.
    with h5py.File(io.BytesIO(archive.read(name)), "r") as source:
        pitch = np.array(source["crema"][::8], dtype=np.float32)
    if pitch.ndim != 2 or pitch.shape[1] != 12 or not np.isfinite(pitch).all():
        raise ValueError(f"PCP inválido: {name}")
    return pitch


def evaluate_embeddings(embeddings: np.ndarray, labels: list[str], block_size: int = 32,
                        output: Path | None = None) -> dict:
    """13k queries válidas contra 15k faixas; fórmula float32 do MOVE oficial."""
    if (block_size < 1 or embeddings.ndim != 2 or len(embeddings) != len(labels)
            or embeddings.shape[1] < 1):
        raise ValueError("Embeddings, labels ou tamanho do bloco inválidos.")
    counts = Counter(labels)
    query_indices = [i for i, label in enumerate(labels) if counts[label] > 1]
    if not query_indices:
        raise ValueError("O benchmark requer queries com ao menos uma outra versão.")
    codes = {label: i for i, label in enumerate(dict.fromkeys(labels))}
    label_tensor = torch.tensor([codes[label] for label in labels])
    gallery = torch.from_numpy(np.asarray(embeddings))
    norms = torch.cat([gallery[start:start+512].square().sum(1)
                       for start in range(0, len(gallery), 512)])
    rows = []
    started = time.monotonic()
    for start in range(0, len(query_indices), block_size):
        indices = query_indices[start:start + block_size]
        query = gallery[indices]
        distance = (norms[indices, None] + norms[None, :] - 2 * query @ gallery.T).clamp_min_(1e-12)
        distance /= gallery.shape[1]
        distance[torch.arange(len(indices)), indices] = torch.inf
        # Mesmo topk completo do código oficial, sem substituir seu desempate.
        order = torch.topk(-distance, k=len(labels), dim=1).indices
        found = label_tensor[order] == label_tensor[indices, None]
        # O self-match está no fim e é explicitamente removido da relevância.
        found[order == torch.tensor(indices)[:, None]] = False
        for offset, index in enumerate(indices):
            ranks = torch.nonzero(found[offset], as_tuple=False).flatten().numpy() + 1
            if len(ranks) != counts[labels[index]] - 1:
                raise ValueError("Número de relevantes diverge do manifesto.")
            ap = float(np.mean(np.arange(1, len(ranks) + 1) / ranks))
            top = order[offset, :10].tolist()
            rows.append({"query_index": index, "work_id": labels[index], "ap": ap,
                "rr": float(1 / ranks[0]), "first_relevant_rank": int(ranks[0]),
                "relevant_ranks": ranks.tolist(), "top10_indices": top,
                "hits_at_1": int(ranks[0] == 1), "hits_at_10": int(np.sum(ranks <= 10)),
                "recall_at_10": float(np.mean(ranks <= 10))})
        if start % (block_size * 20) == 0:
            logging.info("ranking_progress queries=%d/%d seconds=%.1f", len(rows), len(query_indices), time.monotonic()-started)
    metrics = {"map": float(np.mean([r["ap"] for r in rows])),
               "mrr": float(np.mean([r["rr"] for r in rows])),
               "mr1": float(np.mean([r["first_relevant_rank"] for r in rows])),
               "recall_at_1": float(np.mean([r["hits_at_1"] for r in rows])),
               "mt_at_10": float(np.mean([r["hits_at_10"] for r in rows])),
               "recall_at_10": float(np.mean([r["recall_at_10"] for r in rows]))}
    if output is not None:
        with (output / "query_metrics.jsonl").open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
    return {"query_count": len(rows), "candidate_count": len(labels),
            "top1_hits": sum(r["hits_at_1"] for r in rows),
            "top10_hits": sum(r["hits_at_10"] for r in rows),
            "gallery_size_without_self": len(labels)-1, "metrics": metrics,
            "evaluation_seconds": time.monotonic()-started,
            "protocol": "all_non_singleton_queries_against_entire_benchmark_excluding_self",
            "distance": "float32_squared_euclidean_divided_by_dimension",
            "tie_break": "torch.topk_same_as_official_code",
            "reference": {"paper": "https://arxiv.org/abs/1910.12551", "table": 2,
                          "model": "MOVE d=16k", "map": .507, "mr1": 40},
            "map_difference_from_rounded_reference": metrics["map"]-.507}


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    if args.block_size < 1 or args.threads < 1:
        raise ValueError("threads/block-size devem ser positivos.")
    source = args.data_dir.resolve()
    archives = {}
    for name, expected in EXPECTED_ARCHIVES.items():
        path = source / name
        actual = fingerprint(path, "md5")
        if actual != expected:
            raise ValueError(f"Checksum oficial inválido para {path}")
        archives[name] = {"md5": actual, "sha256": fingerprint(path), "bytes": path.stat().st_size}
    tracks = metadata_tracks(source / "da-tacos_metadata.zip")
    backend = MOVEBackend(MOVEConfig(str(args.model_dir.resolve())))
    configuration = {"archives": archives, "tracks": tracks, "checkpoint": backend.provenance["assets_sha256"],
                     "move_revision": backend.provenance["move_revision"], "versions": backend.provenance["versions"],
                     "temporal_stride": 8, "crop": None, "padding": None,
                     "input_features": "official_da_tacos_crema_precomputed_no_audio_frontend",
                     "device": "cpu", "threads": args.threads,
                     "dataset_source": "https://zenodo.org/records/4717628",
                     "adapter_source_sha256": fingerprint(Path(inspect.getsourcefile(type(backend)))),
                     "executor_source_sha256": fingerprint(Path(__file__))}
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError("Use saída nova ou --resume para retomar a mesma configuração.")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    embedding_path = output / "embeddings.npy"
    progress_path = output / "progress.json"
    if progress_path.exists() and not embedding_path.exists():
        raise ValueError("O checkpoint de progresso não possui embeddings correspondentes.")
    if embedding_path.exists() and not config_path.exists():
        seed_path = output / "seed_provenance.json"
        if not seed_path.exists():
            raise ValueError("Embeddings existentes não possuem configuração/proveniência.")
        seed = json.loads(seed_path.read_text())
        expected_seed = {"expected_archive_md5": "md5:" + EXPECTED_ARCHIVES["da-tacos_benchmark_subset_crema.zip"],
                         "checkpoint": configuration["checkpoint"], "threads": args.threads,
                         "stride": 8, "tracks": tracks}
        if seed != expected_seed:
            raise ValueError("A pré-computação não corresponde ao benchmark verificado.")
    if config_path.exists():
        if json.loads(config_path.read_text()) != configuration:
            raise ValueError("A configuração de retomada diverge da execução original.")
    else:
        config_path.write_text(json.dumps(configuration, indent=2) + "\n")
    snapshot = output / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for code_path in (Path(__file__), Path(inspect.getsourcefile(type(backend)))):
        (snapshot / code_path.name).write_bytes(code_path.read_bytes())
    mode = "r+" if embedding_path.exists() else "w+"
    embeddings = np.lib.format.open_memmap(embedding_path, mode=mode, dtype=np.float32, shape=(15000, 16000))
    if embeddings.shape != (15000, 16000) or embeddings.dtype != np.float32:
        raise ValueError("Formato dos embeddings salvos diverge do checkpoint MOVE.")
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"completed": 0}
    start = progress["completed"]
    if not 0 <= start <= len(tracks):
        raise ValueError("Checkpoint de progresso inválido.")
    completed = set(progress.get("completed_indices", range(start)))
    if len(completed) != start or any(type(i) is not int or not 0 <= i < len(tracks) for i in completed):
        raise ValueError("Índices do checkpoint de progresso inválidos.")
    started = time.monotonic()
    with zipfile.ZipFile(source / "da-tacos_benchmark_subset_crema.zip") as archive:
        for i in range(len(tracks)):
            if i in completed:
                continue
            pitch = read_pitch(archive, tracks[i])
            embeddings[i] = backend.encode_pitch(pitch)
            completed.add(i)
            if len(completed) % 100 == 0 or len(completed) == len(tracks):
                embeddings.flush()
                progress = {"completed": len(completed), "completed_indices": sorted(completed),
                            "elapsed_this_invocation": time.monotonic()-started,
                            "updated_at": datetime.now(timezone.utc).isoformat()}
                temporary = output / "progress.json.tmp"
                temporary.write_text(json.dumps(progress, indent=2) + "\n")
                temporary.replace(progress_path)
                logging.info("embedding_progress tracks=%d/%d frames=%d seconds=%.1f", len(completed), len(tracks),len(pitch),time.monotonic()-started)
    progress.update(completed=len(completed), completed_indices=sorted(completed),
                    source_archive_verified=True, status="embeddings_complete",
                    updated_at=datetime.now(timezone.utc).isoformat())
    progress_path.write_text(json.dumps(progress, indent=2) + "\n")
    labels = [t["work_id"] for t in tracks]
    result = evaluate_embeddings(embeddings, labels, args.block_size, output)
    result.update(status="completed", embedding_sha256=fingerprint(embedding_path),
                  input_archive_checksums=archives, completed_at=datetime.now(timezone.utc).isoformat())
    result["inference_frozen"] = True
    result["input_frontend"] = "official_precomputed_crema_no_modern_frontend_used"
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    logging.info("benchmark_completed result=%s", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/da-tacos"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/pretrained/move"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(parser.parse_args())
