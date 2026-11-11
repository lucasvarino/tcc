"""Importa médias temporais das features tradicionais oficiais sem salvar ZIPs.

Download HTTP em blocos limitados, descompactação em fluxo, CRC por membro e
MD5 do arquivo completo. Não executa código/pickles dos arquivos HDF5.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import io
import json
import logging
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import h5py
import numpy as np
from stream_unzip import stream_unzip

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mirfusion.orchestration.checkpoints import digest, file_hash

SPECS = {
    "mfcc": {"key": "mfcc_htk", "frame_axis": 1, "dimension": 13,
             "md5": "a3be0cd80754043a8c238cf501062789", "nonfinite_frames": "drop_with_count"},
    "cens": {"key": "chroma_cens", "frame_axis": 0, "dimension": 12,
             "md5": "b32aab63ee401f0f8baec8aa35eb0975"},
}


class RemoteChunks:
    """Janela limitada de requests paralelos, emitidos em ordem para o hash."""

    def __init__(self, entry: dict, workers: int) -> None:
        self.entry, self.workers = entry, workers
        self.md5, self.sha256 = hashlib.md5(), hashlib.sha256()
        self.downloaded = 0

    def fetch(self, bounds: tuple[int, int]) -> bytes:
        start, end = bounds
        attempt = 0
        while True:
            try:
                url = self.entry["links"]["self"]
                if attempt % 2:
                    url = f"https://zenodo.org/records/4717628/files/{self.entry['key']}?download=1"
                request = Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=45) as response:
                    expected = f"bytes {start}-{end}/{self.entry['size']}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Resposta HTTP não corresponde ao intervalo solicitado.")
                    data = response.read()
                if len(data) != end-start+1:
                    raise OSError("Intervalo HTTP incompleto.")
                return data
            except HTTPError as error:
                if error.code in (401, 404):
                    raise
                attempt += 1
                # Alguns proxies retornam Retry-After=0; evitar retentativas
                # imediatas de várias threads que ampliariam o bloqueio.
                delay = max(5, min(60, int(error.headers.get("Retry-After", 10))),
                            min(60, 2**min(attempt,6))) if error.code == 429 else min(30, 2**min(attempt,5))
                logging.warning("http_retry start=%d attempt=%d error=%s", start, attempt, error)
                time.sleep(delay)
            except (OSError, ValueError, HTTPException) as error:
                attempt += 1
                logging.warning("download_retry start=%d attempt=%d error=%s",start,attempt,error)
                time.sleep(min(30,2**min(attempt,5)))

    def chunks(self):
        size = self.entry["size"]
        block = 4*1024**2
        bounds = [(s,min(s+block,size)-1) for s in range(0,size,block)]
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            pending = {}
            next_submit = 0
            for i in range(len(bounds)):
                while next_submit < min(len(bounds),i+2*self.workers):
                    pending[next_submit] = executor.submit(self.fetch,bounds[next_submit])
                    next_submit += 1
                data = pending.pop(i).result()
                self.md5.update(data)
                self.sha256.update(data)
                self.downloaded += len(data)
                if i % 32 == 0:
                    logging.info("download_progress file=%s bytes=%d/%d seconds=%.1f",self.entry["key"],self.downloaded,size,time.monotonic()-started)
                yield data


def pool_feature(values: np.ndarray, kind: str) -> np.ndarray:
    spec = SPECS[kind]
    if (values.ndim != 2 or min(values.shape) < 1
            or values.shape[1-spec["frame_axis"]] != spec["dimension"]):
        raise ValueError(f"Feature {kind} com shape/valores inválidos: {values.shape}")
    valid=np.isfinite(values).all(axis=1-spec["frame_axis"])
    if not valid.all():
        if spec.get("nonfinite_frames")=="drop_with_count" and valid.any():
            values=values[:,valid] if spec["frame_axis"]==1 else values[valid]
        else:
            raise ValueError("Feature sem frames finitos utilizáveis.")
    pooled = np.mean(values, axis=spec["frame_axis"], dtype=np.float64)
    if not np.any(pooled):
        raise ValueError("Média temporal nula: cosseno indefinido.")
    return pooled


def prepare(kind: str, data_dir: Path, workers: int) -> None:
    import zipfile
    spec = SPECS[kind]
    record = json.loads((data_dir/"zenodo_record.json").read_text())
    filename = f"da-tacos_benchmark_subset_{kind}.zip"
    entry = next(f for f in record["files"] if f["key"] == filename)
    if entry["checksum"] != "md5:"+spec["md5"]:
        raise ValueError("Checksum do recurso diverge da revisão oficial selecionada.")
    with zipfile.ZipFile(data_dir/"da-tacos_metadata.zip") as archive:
        metadata = json.loads(archive.read("da-tacos_metadata/da-tacos_benchmark_subset_metadata.json"))
    tracks = [(pid,wid) for wid,performances in metadata.items() for pid in performances]
    indices = {pid:i for i,(pid,_) in enumerate(tracks)}
    if len(indices)!=15000:
        raise ValueError("Esperadas 15.000 performances.")
    output = data_dir/"fusion_features"
    output.mkdir(exist_ok=True)
    configuration = {"source":entry,"pooling":"temporal_mean_float64", "spec":spec,
                     "metadata_sha256":file_hash(data_dir/"da-tacos_metadata.zip"),
                     "code_sha256":file_hash(Path(__file__)),"numpy":np.__version__,"h5py":h5py.__version__}
    config_hash = digest(configuration)
    manifest_path = output/f"{kind}.json"
    matrix_path = output/f"{kind}.npz"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        previous={k:v for k,v in manifest["configuration"].items() if k!="code_sha256"}
        current={k:v for k,v in configuration.items() if k!="code_sha256"}
        if previous!=current:
            raise ValueError("Configuração anterior diverge; use outro diretório de dados.")
        if manifest["status"]=="verified" and file_hash(matrix_path)==manifest["matrix_sha256"]:
            logging.info("features_already_verified kind=%s",kind)
            return
    vectors = np.full((15000,spec["dimension"]),np.nan,dtype=np.float64)
    completed = np.zeros(15000,dtype=bool)
    members = {}
    if matrix_path.exists():
        with np.load(matrix_path,allow_pickle=False) as saved:
            vectors[:]=saved["values"]
            completed[:]=saved["completed"]
        members = json.loads(manifest_path.read_text())["members"]

    def save(status, **extra):
        temporary = matrix_path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream,values=vectors,completed=completed,track_ids=np.array([t[0] for t in tracks]))
        temporary.replace(matrix_path)
        manifest = {"status":status,"configuration":configuration,"configuration_hash":config_hash,
                    "completed":int(completed.sum()),"members":members,**extra}
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest,indent=2)+"\n")
        temporary.replace(manifest_path)

    remote = RemoteChunks(entry,workers)
    chunks = remote.chunks()
    prefix = f"da-tacos_benchmark_subset_{kind}/"
    seen = set()
    try:
        for raw_name, size, member_chunks in stream_unzip(chunks):
            name = raw_name.decode("utf-8")
            if not name.startswith(prefix) or not name.endswith(".h5"):
                for _ in member_chunks:
                    pass
                continue
            pid = Path(name).name.removesuffix(f"_{kind}.h5")
            if pid not in indices or pid in seen:
                raise ValueError(f"Performance ausente/duplicada: {name}")
            seen.add(pid)
            index = indices[pid]
            raw = b"".join(member_chunks)  # stream_unzip confere CRC antes de concluir.
            raw_hash = hashlib.sha256(raw).hexdigest()
            if completed[index]:
                if members[pid]["sha256"] != raw_hash:
                    raise ValueError("Feature mudou em relação ao checkpoint anterior.")
                continue
            with h5py.File(io.BytesIO(raw),"r") as source:
                values = np.array(source[spec["key"]])
            invalid_frames=int((~np.isfinite(values).all(axis=1-spec["frame_axis"])).sum())
            try:
                vectors[index]=pool_feature(values,kind)
                exclusion=None
            except ValueError as error:
                if "sem frames finitos" not in str(error) and "Média temporal nula" not in str(error):
                    raise
                exclusion=str(error)
                vectors[index]=np.nan
            members[pid]={"sha256":raw_hash,"shape":list(values.shape),"zip_member":name,
                          "work_id":tracks[index][1],"dtype":str(values.dtype),"crc_verified":True,
                          "invalid_frames":invalid_frames,"exclusion":exclusion}
            completed[index]=True
            if int(completed.sum())%100==0:
                save("processing")
                logging.info("features_progress kind=%s tracks=%d/15000 bytes=%d",kind,int(completed.sum()),remote.downloaded)
        # Consumir também diretório central/final do ZIP para verificar o MD5 completo.
        for _ in chunks:
            pass
        if remote.downloaded!=entry["size"] or remote.md5.hexdigest()!=spec["md5"]:
            raise ValueError("MD5 do ZIP completo diverge da fonte oficial.")
        if len(seen)!=15000 or not completed.all():
            raise ValueError("Importação incompleta.")
        save("verified",archive_md5=remote.md5.hexdigest(),archive_sha256=remote.sha256.hexdigest(),
             matrix_sha256=None)
        manifest=json.loads(manifest_path.read_text())
        manifest["matrix_sha256"]=file_hash(matrix_path)
        manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
        logging.info("features_verified kind=%s md5=%s",kind,remote.md5.hexdigest())
    except BaseException:
        save("interrupted")
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature",choices=SPECS)
    parser.add_argument("--data-dir",type=Path,default=Path("data/da-tacos"))
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if not 1<=args.workers<=16:parser.error("workers deve estar entre 1 e 16")
    logging.basicConfig(level=logging.INFO,format="%(levelname)s %(message)s")
    prepare(args.feature,args.data_dir.resolve(),args.workers)
