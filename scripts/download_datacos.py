"""Download retomável somente de metadata e crema do Da-TACOS oficial (Zenodo)."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

RECORD_URL = "https://zenodo.org/api/records/4717628"
FILES = ("da-tacos_metadata.zip", "da-tacos_benchmark_subset_crema.zip")


def md5(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def download_file(entry: dict, output: Path, workers: int) -> None:
    name, size = entry["key"], entry["size"]
    expected = entry["checksum"].removeprefix("md5:")
    destination = output / name
    if destination.exists():
        if destination.stat().st_size != size or md5(destination) != expected:
            raise ValueError(f"Arquivo existente não corresponde ao checksum oficial: {destination}")
        logging.info("download_verified_existing file=%s", name)
        return
    partial = output / (name + ".part")
    journal = output / (name + ".download.json")
    if journal.exists():
        state = json.loads(journal.read_text())
        if (state["bytes"], state["md5"]) != (size, expected) or not partial.exists():
            raise ValueError("Estado de download incompatível com o recurso oficial.")
    else:
        prefix = partial.stat().st_size if partial.exists() else 0
        if prefix > size:
            raise ValueError("Arquivo parcial maior que a fonte.")
        state = {"bytes": size, "md5": expected, "prefix_bytes": prefix, "completed": []}
    needed = size - partial.stat().st_size if partial.exists() else size
    if shutil.disk_usage(output).free < needed + 1024**3:
        raise OSError("Espaço insuficiente para download mantendo 1 GiB livre.")
    descriptor = os.open(partial, os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(descriptor, size)
    journal.write_text(json.dumps(state, indent=2) + "\n")
    chunk_size = 8 * 1024**2
    ranges = [(start, min(start + chunk_size, size)-1)
              for start in range(state["prefix_bytes"], size, chunk_size)]
    complete = set(state["completed"])
    tasks = [(start, end) for start, end in ranges if start not in complete]
    url = entry["links"]["self"]

    def fetch(bounds):
        start, end = bounds
        for attempt in range(5):
            try:
                request = Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Servidor não confirmou o intervalo solicitado.")
                    data = response.read()
                if len(data) != end-start+1:
                    raise OSError("Intervalo incompleto.")
                offset = 0
                while offset < len(data):
                    offset += os.pwrite(descriptor, data[offset:], start+offset)
                return start
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    started = time.monotonic()
    failures = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(fetch, bounds) for bounds in tasks]
            for future in as_completed(futures):
                try:
                    complete.add(future.result())
                except Exception as error:
                    failures.append(str(error))
                    logging.error("download_range_failed file=%s error=%s", name, error)
                    continue
                state["completed"] = sorted(complete)
                temporary = journal.with_suffix(".tmp")
                temporary.write_text(json.dumps(state, indent=2) + "\n")
                temporary.replace(journal)
                done = state["prefix_bytes"] + sum(end-start+1 for start,end in ranges if start in complete)
                logging.info("download_progress file=%s bytes=%d/%d seconds=%.1f", name, done, size,time.monotonic()-started)
    finally:
        os.close(descriptor)
    if failures:
        raise OSError(f"{len(failures)} intervalos falharam; repita o comando para retomar. Último erro: {failures[-1]}")
    if md5(partial) != expected:
        raise ValueError("Checksum final diverge do Zenodo; arquivo parcial preservado para diagnóstico.")
    partial.replace(destination)
    logging.info("download_verified file=%s md5=%s", name,expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/da-tacos"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers deve estar entre 1 e 8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    with urlopen(RECORD_URL, timeout=60) as response:
        record = json.load(response)
    (args.output / "zenodo_record.json").write_text(json.dumps(record, indent=2) + "\n")
    for name in FILES:
        download_file(next(f for f in record["files"] if f["key"] == name), args.output, args.workers)
