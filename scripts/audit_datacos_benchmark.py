"""Auditoria independente dos resultados MOVE/Da-TACOS em NumPy float64."""

import argparse
import ast
from contextlib import redirect_stdout
from importlib import util
import io
import json
from pathlib import Path
import sys
import zipfile
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import average_precision_score

spec = util.spec_from_file_location("datacos_benchmark", Path(__file__).with_name("benchmark_move_datacos.py"))
benchmark = util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def audit(output: Path, data_dir: Path, model_dir: Path, sample_size: int = 64) -> dict:
    config = json.loads((output / "config.json").read_text())
    result = json.loads((output / "metrics.json").read_text())
    rows = [json.loads(line) for line in (output / "query_metrics.jsonl").read_text().splitlines()]
    tracks = config["tracks"]
    vectors = np.load(output / "embeddings.npy", mmap_mode="r")
    if benchmark.fingerprint(output / "embeddings.npy") != result["embedding_sha256"]:
        raise ValueError("Embeddings alterados após avaliação.")
    for start in range(0, len(vectors), 256):
        if not np.isfinite(vectors[start:start+256]).all():
            raise ValueError("Embeddings não finitos.")
    assert len(rows) == 13000 and len({r["query_index"] for r in rows}) == 13000
    works = np.array([t["work_id"] for t in tracks])
    for row in rows:
        i = row["query_index"]
        assert len(row["relevant_ranks"]) == 12 and i not in row["top10_indices"]
        assert row["work_id"] == works[i]
    aggregation = {"map": np.mean([r["ap"] for r in rows]), "mrr": np.mean([r["rr"] for r in rows]),
                   "mr1": np.mean([r["first_relevant_rank"] for r in rows]),
                   "recall_at_1": np.mean([r["hits_at_1"] for r in rows]),
                   "mt_at_10": np.mean([r["hits_at_10"] for r in rows]),
                   "recall_at_10": np.mean([r["recall_at_10"] for r in rows])}
    for name, value in aggregation.items():
        np.testing.assert_allclose(value, result["metrics"][name], atol=1e-12)
    rng = np.random.default_rng(42)
    selected = sorted(rng.choice(len(rows), size=min(sample_size,len(rows)), replace=False).tolist())
    queries = np.stack([vectors[rows[p]["query_index"]] for p in selected]).astype(np.float64)
    distance = np.empty((len(selected),len(vectors)),dtype=np.float64)
    qnorm = np.sum(queries**2,axis=1)
    for start in range(0,len(vectors),512):
        gallery = vectors[start:start+512].astype(np.float64)
        distance[:, start:start+len(gallery)] = qnorm[:,None]+np.sum(gallery**2,axis=1)[None,:]-2*queries@gallery.T
    details=[]
    for position,p in enumerate(selected):
        row=rows[p];index=row["query_index"]
        distance[position,index]=np.inf
        order=np.argsort(distance[position],kind="stable")
        relevance=works==works[index];relevance[index]=False
        ranks=(np.flatnonzero(relevance[order])+1).tolist()
        mask=np.arange(len(vectors))!=index
        threshold_ap=average_precision_score(relevance[mask],-distance[position,mask])
        # O artigo/código original mede AP do ranking, com desempate já resolvido.
        # sklearn sobre scores empatados agrupa limiares e mede outra convenção.
        independent_ap=average_precision_score(relevance[order],-np.arange(len(order)))
        # Float64 pode resolver quase-empates que float32 torna indistinguíveis.
        # Não impor igualdade bitwise entre precisões; registrar e medir o efeito.
        delta=float(independent_ap-row["ap"])
        details.append({"query_index":index,"ap_float64":float(independent_ap),
                        "ap_float32":row["ap"],"ap_difference":delta,
                        "sklearn_score_threshold_ap":float(threshold_ap),
                        "threshold_vs_rank_ap_difference":float(threshold_ap-independent_ap),
                        "ranks_identical":ranks==row["relevant_ranks"],
                        "float64_ranks":ranks,"float32_ranks":row["relevant_ranks"],
                        "first_rank_identical":ranks[0]==row["first_relevant_rank"]})
    official_path=output/"official_sources/utils/move_utils.py"
    official_check=None
    if official_path.exists():
        # Executa a função original preservada, sem importar os módulos de treino.
        tree=ast.parse(official_path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="average_precision")
        namespace={"torch":torch,"np":np}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(official_path),"exec"),namespace)
        score=torch.from_numpy((-distance/16000).astype(np.float32))
        truth=np.stack([works==works[rows[p]["query_index"]] for p in selected])
        for position,p in enumerate(selected):truth[position,rows[p]["query_index"]]=False
        capture=io.StringIO()
        with patch.object(torch,"load",return_value=torch.from_numpy(truth.astype(np.float32))),redirect_stdout(capture):
            official_ap=namespace["average_precision"](score,dataset=1,reduce_mean=False).numpy()
        original_delta=np.abs(official_ap-np.array([rows[p]["ap"] for p in selected]))
        official_check={"sample_count":len(selected),"ap_absolute_tolerance":2e-6,
                        "rank_ap_matches_within_tolerance":bool(original_delta.max()<2e-6),
                        "max_ap_absolute_difference":float(original_delta.max()),
                        "source_sha256":benchmark.fingerprint(official_path),"stdout":capture.getvalue()}
        if float(original_delta.max()) >= 2e-6:
            raise ValueError("A função original diverge materialmente dos APs salvos.")
    torch.set_num_threads(config["threads"])
    backend=benchmark.MOVEBackend(benchmark.MOVEConfig(str(model_dir.resolve())))
    parity=[]
    with zipfile.ZipFile(data_dir/"da-tacos_benchmark_subset_crema.zip") as archive:
        for index in [0,1,410,7499,14999]:
            actual=backend.encode_pitch(benchmark.read_pitch(archive,tracks[index]))
            np.testing.assert_array_equal(actual,vectors[index])
            parity.append(index)
    # Diagnóstico do agregador oficial: inclui singletons no MR/MRR, mas exclui
    # queries sem relevantes somente no MAP. Não usar esse MR como protocolo principal.
    legacy={"map":float(aggregation["map"]),
            "mr_over_15000_including_zero_relevant":float((aggregation["mr1"]*13000+2000)/15000),
            "mrr_over_15000_including_zero_relevant":float((aggregation["mrr"]*13000+2000)/15000)}
    max_delta=max(abs(d["ap_difference"]) for d in details)
    if max_delta >= 2e-6:
        (output/"audit_precision_diagnostic.json").write_text(json.dumps({"queries":details,
            "max_delta":max_delta,"original_function":official_check,"legacy":legacy},indent=2)+"\n")
        raise ValueError("A auditoria float64 diverge materialmente do AP float32.")
    return {"status":"passed_with_precision_diagnostics", "query_count_checked":len(rows),"aggregation_identical":True,
            "auditor_source_sha256":benchmark.fingerprint(Path(__file__)),
            "numpy_float64_and_sklearn_sample_count":len(details), "sample_queries":details,
            "float64_rank_differences":sum(not d["ranks_identical"] for d in details),
            "max_float64_ap_absolute_difference":max_delta,
            "sklearn_tie_convention_differences":sum(abs(d["threshold_vs_rank_ap_difference"])>1e-12 for d in details),
            "float64_first_rank_differences":sum(not d["first_rank_identical"] for d in details),
            "reencoded_embeddings_exact_indices":parity,"legacy_official_aggregator_diagnostic":legacy,
            "original_average_precision_function":official_check,
            "note":"A referência publicada é arredondada; frontend de áudio não participa desta avaliação."}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--data-dir",type=Path,default=Path("data/da-tacos"))
    parser.add_argument("--model-dir",type=Path,default=Path("artifacts/pretrained/move"))
    args=parser.parse_args()
    result=audit(args.directory,args.data_dir,args.model_dir)
    destination=args.directory/"audit.json"
    if destination.exists():parser.error("audit.json já existe")
    destination.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!='sample_queries'},indent=2))
