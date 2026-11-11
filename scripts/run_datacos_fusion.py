"""Compõe o experimento de fusão em blocos com features oficiais Da-TACOS."""

import argparse
from datetime import datetime, timezone
import inspect
from importlib.metadata import version
import json
import logging
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4
import zipfile

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

from mirfusion.experiments.blocked_fusion import BlockedFusionExperiment,plan_conditions
from mirfusion.experiments.config import load_yaml,mapping
from mirfusion.orchestration.checkpoints import file_hash,digest
from mirfusion.orchestration.runtime import git_state
from mirfusion.storage.packed_scores import PackedScoreSource,build_packed_scores
from mirfusion.storage.model_repository import FilesystemModelRepository


def load_pooled(spec: dict, ids: list[str]):
    manifest=json.loads(spec["manifest"].read_text())
    if manifest["status"]!="verified" or file_hash(spec["path"])!=manifest["matrix_sha256"]:
        raise ValueError("Features tradicionais sem verificação ou com hash divergente.")
    with np.load(spec["path"],allow_pickle=False) as source:
        if source["track_ids"].tolist()!=ids or not source["completed"].all():
            raise ValueError("IDs/ordem das features divergem do dataset.")
        values=source["values"].copy()
    return values,{"input_sha256":manifest["matrix_sha256"],"manifest":manifest}


def load_embeddings(spec: dict, ids: list[str]):
    manifest=json.loads(spec["manifest"].read_text())
    integrity=json.loads(spec["integrity"].read_text())
    if [t["track_id"] for t in manifest["tracks"]]!=ids:
        raise ValueError("IDs/ordem dos embeddings divergem do dataset.")
    actual=file_hash(spec["path"])
    if integrity["status"]!="completed" or actual!=integrity["embedding_sha256"]:
        raise ValueError("Embeddings alterados ou sem execução concluída.")
    return np.load(spec["path"],mmap_mode="c",allow_pickle=False),{"input_sha256":actual,"manifest":manifest}


LOADERS={"pooled_npz":load_pooled,"embedding_npy":load_embeddings}


class TorchVectorScorer:
    def __init__(self, values: np.ndarray, metric: str):
        self.metric=metric
        if metric=="cosine":
            vectors=values.astype(np.float64)
            vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
            self.values=torch.from_numpy(vectors.astype(np.float32))
        elif metric=="squared_euclidean":
            self.values=torch.from_numpy(np.asarray(values,dtype=np.float32))
        else:raise ValueError(f"Matcher desconhecido: {metric}")
        self.norms=torch.cat([self.values[i:i+512].square().sum(1) for i in range(0,len(self.values),512)])

    def __call__(self, queries: np.ndarray, candidates: np.ndarray):
        with torch.inference_mode():
            gallery=self.values if len(candidates)==len(self.values) and np.array_equal(candidates,np.arange(len(self.values))) else self.values[candidates]
            dot=self.values[queries]@gallery.T
            if self.metric=="cosine":
                return dot.clamp(-1,1).numpy()
            distance=(self.norms[queries,None]+self.norms[None,candidates]-2*dot).clamp_min_(1e-12)
            return (distance/self.values.shape[1]).numpy()


def build(config_path: Path, wait: bool=False):
    document=load_yaml(config_path)
    mapping(document,{"study","dataset","inputs","protocol","fusion_strategies","storage"},set(),"blocked fusion")
    base=config_path.resolve().parent
    study=mapping(document["study"],{"name","seed"},set(),"study")
    protocol=mapping(document["protocol"],{"outer_splits","negatives_per_training_query","normalization","block_size"},set(),"protocol")
    storage=mapping(document["storage"],{"score_cache","results_dir","threads"},set(),"storage")
    paths={name:{key:(base/value).resolve() if key in ("path","manifest","integrity") else value
                 for key,value in spec.items()} for name,spec in document["inputs"].items()}
    for spec in paths.values():
        mapping(spec,{"type","path","manifest","metric"},{"integrity"},"input")
        if spec["type"] not in LOADERS:raise ValueError("Tipo de input desconhecido.")
        if spec["metric"] not in ("cosine","squared_euclidean"):raise ValueError("Matcher desconhecido.")
    conditions=plan_conditions(list(paths),document["fusion_strategies"])
    if type(storage["threads"]) is not int or storage["threads"]<1:raise ValueError("threads deve ser positivo.")
    torch.set_num_threads(storage["threads"])
    while True:
        pending=[]
        for name,spec in paths.items():
            if not spec["path"].is_file() or not spec["manifest"].is_file():pending.append(name)
            elif spec["type"]=="pooled_npz" and json.loads(spec["manifest"].read_text())["status"]!="verified":pending.append(name)
        if not pending:break
        if not wait:raise ValueError(f"Features ainda não verificadas: {pending}")
        logging.info("waiting_for_features pending=%s",pending)
        time.sleep(30)
    metadata_path=(base/document["dataset"]["metadata_zip"]).resolve()
    with zipfile.ZipFile(metadata_path) as archive:
        metadata=json.loads(archive.read("da-tacos_metadata/da-tacos_benchmark_subset_metadata.json"))
    tracks=[{"track_id":pid,"work_id":wid} for wid,performances in metadata.items() for pid in performances]
    ids=[t["track_id"] for t in tracks]
    if len(set(ids))!=15000:raise ValueError("Esperadas 15.000 performances únicas.")
    loaded={name:LOADERS[spec["type"]](spec,ids) for name,spec in paths.items()}
    masks={}
    hashes={name:info[1]["input_sha256"] for name,info in loaded.items()}
    for name,(values,_) in loaded.items():
        mask=np.empty(len(values),dtype=bool)
        for start in range(0,len(values),512):
            block=values[start:start+512]
            mask[start:start+len(block)]=np.isfinite(block).all(axis=1)&np.any(block!=0,axis=1)
        masks[name]=mask
    valid=np.logical_and.reduce(list(masks.values()))
    exclusions=[{**tracks[i],"reason":"unusable_feature","branches":[name for name,mask in masks.items() if not mask[i]]}
                for i in np.flatnonzero(~valid)]
    selected=np.flatnonzero(valid)
    tracks=[tracks[i] for i in selected]
    cache=(base/storage["score_cache"]).resolve()
    cache_paths={}
    for name,(values,provenance) in loaded.items():
        values=values if valid.all() else values[selected]
        scorer=TorchVectorScorer(values,paths[name]["metric"])
        signature={"schema":1,"source_sha256":provenance["input_sha256"],"selected_indices":selected.tolist(),
                   "metric":paths[name]["metric"],"dtype":"float32","symmetric_upper_triangle":True,
                   "torch":torch.__version__,"producer_sha256":digest({"source":inspect.getsource(TorchVectorScorer)}),
                   "storage_sha256":file_hash(Path(inspect.getsourcefile(build_packed_scores)))}
        logging.info("score_cache_build_started branch=%s tracks=%d",name,len(tracks))
        cache_paths[name]=build_packed_scores(cache/(name+"_"+digest(signature)[:16]+".npy"),len(tracks),signature,scorer,protocol["block_size"])
        logging.info("score_cache_ready branch=%s",name)
    source=PackedScoreSource(cache_paths,{name:spec["metric"]=="cosine" for name,spec in paths.items()},len(tracks))
    runner=BlockedFusionExperiment([t["track_id"] for t in tracks],[t["work_id"] for t in tracks],source,conditions,
        n_splits=protocol["outer_splits"],seed=study["seed"],negatives_per_query=protocol["negatives_per_training_query"],
        normalization=protocol["normalization"],block_size=protocol["block_size"])
    runner.model_repository=FilesystemModelRepository()
    provenance={"config":document,"tracks":tracks,"exclusions":exclusions,
                "input_hashes":hashes,
                "input_sources":{name:{"path":str(spec["path"]),"manifest":str(spec["manifest"]),
                    "manifest_sha256":file_hash(spec["manifest"]),"type":spec["type"]} for name,spec in paths.items()},
                "feature_diagnostics":{name:{
                    "tracks_with_invalid_frames":sum(m.get("invalid_frames",0)>0 for m in info[1]["manifest"].get("members",{}).values()),
                    "invalid_frames":sum(m.get("invalid_frames",0) for m in info[1]["manifest"].get("members",{}).values()),
                    "source_archive_md5":info[1]["manifest"].get("archive_md5"),
                    "configuration":info[1]["manifest"].get("configuration")}
                    for name,info in loaded.items() if paths[name]["type"]=="pooled_npz"},
                "score_caches":{name:{"path":str(path),"sha256":file_hash(path)} for name,path in cache_paths.items()},
                "metadata_sha256":file_hash(metadata_path),"numpy":np.__version__,"torch":torch.__version__,
                "versions":{name:version(name) for name in ("numpy","scipy","scikit-learn","joblib","PyYAML")},
                "python":sys.version,"config_sha256":file_hash(config_path),
                "runner_sha256":file_hash(Path(__file__)),
                **git_state(Path(__file__).resolve().parents[1]),
                "package_code_sha256":digest({str(p.relative_to(Path(__file__).resolve().parents[1])):file_hash(p)
                    for p in sorted((Path(__file__).resolve().parents[1]/"src/mirfusion").rglob("*.py"))}),
                "singletons":"gallery_only_in_their_partition","candidate_protocol":"complete_fold_partition",
                "comparability":"not_the_official_15000_candidate_benchmark","feature_import_policy":"means_of_official_features"}
    return runner,provenance,(base/storage["results_dir"]).resolve(),study["name"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--wait-for-features",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(levelname)s %(message)s")
    runner,provenance,results,name=build(args.config,args.wait_for_features)
    output=args.output or results/(name+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid4().hex[:8])
    result=runner.run(output,provenance,resume=args.resume)
    snapshot=output/"source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for path in (Path(__file__),Path(inspect.getsourcefile(BlockedFusionExperiment)),
                 Path(inspect.getsourcefile(PackedScoreSource))):shutil.copy2(path,snapshot/path.name)
    shutil.copytree(Path(__file__).resolve().parents[1]/"src/mirfusion",snapshot/"mirfusion",
                    ignore=shutil.ignore_patterns("__pycache__"),dirs_exist_ok=True)
    shutil.copy2(args.config,output/"config.yaml")
    source_manifests=output/"source_manifests"
    source_manifests.mkdir(exist_ok=True)
    for name,info in provenance["input_sources"].items():
        shutil.copy2(info["manifest"],source_manifests/(name+".json"))
        imported=json.loads(Path(info["manifest"]).read_text())
        producer=imported.get("configuration",{}).get("code_sha256")
        if producer:
            source=Path(info["manifest"]).parent/("preparer_"+producer[:16]+".py")
            if source.is_file() and file_hash(source)==producer:
                shutil.copy2(source,snapshot/source.name)
    logging.info("fusion_study_completed output=%s conditions=%d",output,len(result["conditions"]))
