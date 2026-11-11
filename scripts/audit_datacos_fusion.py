"""Audita splits, treino, recarga de modelos e rankings do estudo Da-TACOS."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from mirfusion.domain.models import FusionInput
from mirfusion.evaluation.metrics import retrieval_metrics
from mirfusion.fusion import load_fold_model
from mirfusion.orchestration.checkpoints import digest,file_hash
from mirfusion.storage.packed_scores import PackedScoreSource


def read_rows(path: Path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def float32_distance_reference(values, order, q, c, provenance):
    """Fórmula pública MOVE, reexecutada com os blocos originais do cache."""
    import torch
    torch.set_num_threads(provenance["config"]["storage"]["threads"])
    selected=values if np.array_equal(order,np.arange(len(values))) else values[order]
    gallery=torch.from_numpy(np.array(selected,dtype=np.float32,copy=True))
    norms=torch.cat([gallery[start:start+512].square().sum(1) for start in range(0,len(gallery),512)])
    low,high=np.minimum(q,c),np.maximum(q,c)
    block=provenance["config"]["protocol"]["block_size"]
    result=np.empty(len(q),dtype=np.float32)
    with torch.inference_mode():
        for start in sorted(set((low//block)*block)):
            rows=np.arange(start,min(start+block,len(gallery)))
            distance=(norms[rows,None]+norms[None,:]-2*(gallery[rows]@gallery.T)).clamp_min_(1e-12)
            distance/=gallery.shape[1]
            mask=(low//block)*block==start
            result[mask]=distance[low[mask]-start,high[mask]].numpy()
    return result


def check_source_scores(provenance: dict, source: PackedScoreSource, ids: np.ndarray) -> dict:
    """Recalcula pares diretamente das representações, em NumPy float64."""
    checks={}
    rng=np.random.default_rng(7241)
    q=rng.integers(len(ids),size=512)
    c=(q+rng.integers(1,len(ids),size=len(q)))%len(ids)
    groups=defaultdict(list)
    for index,track in enumerate(provenance.get("tracks",[])):
        groups[track["work_id"]].append(index)
    positives=[indices[:2] for _,indices in sorted(groups.items()) if len(indices)>1][:64]
    if positives:
        q=np.concatenate([q,np.array(positives)[:,0]])
        c=np.concatenate([c,np.array(positives)[:,1]])
    for name,info in provenance.get("input_sources",{}).items():
        path=Path(info["path"])
        if file_hash(path)!=provenance["input_hashes"][name]:
            raise ValueError("Representação de origem alterada.")
        manifest_path=Path(info["manifest"])
        if file_hash(manifest_path)!=info["manifest_sha256"]:
            raise ValueError("Manifesto de origem alterado.")
        if info["type"]=="pooled_npz":
            with np.load(path,allow_pickle=False) as saved:
                values=saved["values"].copy();original=saved["track_ids"].tolist()
        elif info["type"]=="embedding_npy":
            values=np.load(path,mmap_mode="r",allow_pickle=False)
            original=[t["track_id"] for t in json.loads(manifest_path.read_text())["tracks"]]
        else:raise ValueError("Tipo de representação não auditável.")
        lookup={track:i for i,track in enumerate(original)}
        order=np.array([lookup[track] for track in ids])
        errors=[];diagnostic_exceedances=0;bound_ratios=[]
        if not source.directions[name]:
            reference=float32_distance_reference(values,order,q,c,provenance)
            np.testing.assert_array_equal(source.pairs(name,q,c),reference)
        for start in range(0,len(q),64):
            qs,cs=q[start:start+64],c[start:start+64]
            left=values[order[qs]].astype(np.float64)
            right=values[order[cs]].astype(np.float64)
            if source.directions[name]:
                expected=np.sum(left*right,axis=1)/(np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1))
            else:expected=np.mean((left-right)**2,axis=1)
            actual=source.pairs(name,qs,cs)
            if source.directions[name]:
                np.testing.assert_allclose(actual,expected,rtol=5e-5,atol=1e-6)
            else:
                # Limite de erro de acumulação/arredondamento da fórmula
                # ||a||²+||b||²-2<a,b>, que sofre cancelamento perto de zero.
                unit=np.finfo(np.float32).eps/2
                depth=left.shape[1]+4
                gamma=depth*unit/(1-depth*unit)
                bound=gamma*np.mean(left*left+right*right+2*np.abs(left*right),axis=1)+1e-12
                error=np.abs(actual-expected)
                if np.any(error>bound):raise ValueError("Erro float32 excede o limite de arredondamento.")
                bound_ratios.extend((error/bound).tolist())
                diagnostic_exceedances+=int(np.sum(error>1e-6+5e-5*np.abs(expected)))
            errors.extend(np.abs(actual-expected).tolist())
        checks[name]={"pairs":len(q),"explicit_positive_pairs":len(positives),
                      "max_absolute_error_float32_vs_float64":max(errors),
                      "float64_diagnostic_rtol":5e-5,"float64_diagnostic_atol":1e-6,
                      "float64_diagnostic_tolerance_exceedances":diagnostic_exceedances}
        if not source.directions[name]:
            checks[name].update(float32_reference_exact_pairs=len(q),
                max_fraction_of_rounding_error_bound=max(bound_ratios),
                note="Float32 MOVE formula reproduced exactly; float64 differences diagnosed, including cancellation near zero.")
    return checks


def audit(directory: Path) -> dict:
    report=json.loads((directory/"summary.json").read_text())
    provenance=report["provenance"]
    ids=np.array([t["track_id"] for t in provenance["tracks"]])
    works=np.array([t["work_id"] for t in provenance["tracks"]])
    lookup={track:i for i,track in enumerate(ids)}
    paths={name:Path(info["path"]) for name,info in provenance["score_caches"].items()}
    directions={}
    for name,path in paths.items():
        if file_hash(path)!=provenance["score_caches"][name]["sha256"]:
            raise ValueError("Cache de scores alterado.")
        metadata=json.loads(path.with_suffix(".json").read_text())
        directions[name]=metadata["signature"]["metric"]=="cosine"
    source=PackedScoreSource(paths,directions,len(ids))
    source_checks=check_source_scores(provenance,source,ids)
    all_queries=defaultdict(list)
    tested=set()
    sampled_rankings=0
    training_pairs_checked=0
    models_refitted=0
    primary_pairs=defaultdict(dict)
    primary="logistic_regression:"+"+".join(paths)
    neural_baseline="single:move"
    for fold in range(report["fold_count"]):
        folder=directory/f"fold_{fold}"
        split=json.loads((folder/"split.json").read_text())
        train=np.array([lookup[t] for t in split["train_track_ids"]])
        test=np.array([lookup[t] for t in split["test_track_ids"]])
        train_works=set(works[train]);test_works=set(works[test])
        if train_works&test_works or tested&test_works:
            raise ValueError("Sobreposição de obras entre partições/folds.")
        tested|=test_works
        counts=Counter(works[test])
        valid_queries={ids[i] for i in test if counts[works[i]]>1}
        if valid_queries!=set(split["query_test_ids"]):
            raise ValueError("Queries não correspondem às obras com outras versões.")
        with np.load(folder/"training_pairs.npz",allow_pickle=False) as saved:
            q,c,labels=saved["query_indices"],saved["candidate_indices"],saved["labels"]
            if not set(q)<=set(train) or not set(c)<=set(train) or np.any(q==c):
                raise ValueError("Par de treino fora da partição ou self-match.")
            np.testing.assert_array_equal(labels,(works[q]==works[c]).astype(np.int8))
            if len(np.unique(q.astype(np.int64)*len(ids)+c))!=len(q):
                raise ValueError("Pares de treinamento duplicados.")
            raw={name:saved["raw_"+name].copy() for name in paths}
            for name,values in raw.items():np.testing.assert_array_equal(values,source.pairs(name,q,c))
            training_pairs_checked+=len(q)
        states=json.loads((folder/"models.json").read_text())
        for condition,state in states.items():
            features=state["feature_order"]
            columns=[]
            for name in features:
                normalizer=state["normalizers"][name]
                oriented=raw[name].astype(np.float64)*(1 if directions[name] else -1)
                np.testing.assert_allclose(normalizer["offset"],oriented.mean(),atol=1e-13)
                np.testing.assert_allclose(normalizer["scale"],oriented.std(),atol=1e-13)
                assert normalizer["training_count"]==len(q)
                columns.append((oriented-normalizer["offset"])/normalizer["scale"] if normalizer["scale"] else np.zeros_like(oriented))
            if "fitted" in state["fusion"]:
                model=LogisticRegression(solver="lbfgs",**state["fusion"]["parameters"])
                model.fit(np.column_stack(columns),labels)
                np.testing.assert_allclose(model.coef_[0],state["fusion"]["fitted"]["coefficients"],atol=1e-12)
                np.testing.assert_allclose(model.intercept_[0],state["fusion"]["fitted"]["intercept"],atol=1e-12)
                models_refitted+=1
            selection=state["selection"]
            if selection:
                weighted=[]
                for trial in selection["trials"]:
                    total=0;count=0
                    for inner in trial["folds"]:
                        fit=set(inner["train_work_ids"]);validation=set(inner["validation_work_ids"])
                        if fit&validation or not fit|validation<=train_works or (fit|validation)&test_works:
                            raise ValueError("Vazamento de obras na validação interna.")
                        total+=inner["metrics"]["map"]*inner["query_count"]
                        count+=inner["query_count"]
                    np.testing.assert_allclose(total/count,trial["map"],atol=1e-14)
                    weighted.append(total/count)
                best=max(range(len(weighted)),key=lambda i:weighted[i])
                assert best==selection["selected_index"]
                assert selection["trials"][best]["parameters"]==state["fusion"]["parameters"] or all(
                    state["fusion"]["parameters"][k]==v for k,v in selection["trials"][best]["parameters"].items())
        selected_queries=set(sorted(valid_queries)[::max(1,len(valid_queries)//2)][:2])
        seen=defaultdict(set)
        loaded_models={}
        for row in read_rows(folder/"query_metrics.jsonl"):
            condition=row["condition_id"]
            query=row["query_id"]
            if query not in valid_queries or query in seen[condition] or row["gallery_size"]!=len(test)-1:
                raise ValueError("Query/galeria inconsistente ou duplicada.")
            seen[condition].add(query)
            if query in row["top10_ids"] or not set(row["top10_ids"])<=set(split["test_track_ids"]):
                raise ValueError("Self-match ou candidato fora do fold.")
            if row["relevant_count"]!=counts[row["work_id"]]-1:
                raise ValueError("Número de relevantes incorreto.")
            relevance=np.zeros(row["gallery_size"],dtype=int)
            relevance[np.array(row["relevant_ranks"])-1]=1
            independent=retrieval_metrics(relevance)
            for name,value in independent.items():np.testing.assert_allclose(value,row["metrics"][name],atol=1e-14)
            if row["metrics"]["mr1"]!=min(row["relevant_ranks"]):raise ValueError("MR1 inconsistente.")
            all_queries[condition].append(row)
            if condition in (primary,neural_baseline):
                primary_pairs[query][condition]=row
            if query not in selected_queries:continue
            query_index=lookup[query]
            candidates=sorted([i for i in test if i!=query_index],key=lambda i:ids[i])
            config=report["conditions"][condition]
            branches=config["branches"]
            raw_scores={name:source.pairs(name,np.full(len(candidates),query_index),np.array(candidates)) for name in branches}
            if config["strategy"]=="single":
                name=branches[0]
                scores=raw_scores[name]*(1 if directions[name] else -1)
            else:
                if condition not in loaded_models:
                    model_dir=folder/"models"/digest({"condition":condition})[:16]
                    loaded_models[condition]=load_fold_model(model_dir/f"fold_{fold}.json",branches)
                model=loaded_models[condition]
                scores=[model.predict_score(FusionInput(query,str(ids[candidate]),
                        {name:float(raw_scores[name][position]) for name in branches}))
                        for position,candidate in enumerate(candidates)]
            ranked=sorted(zip(scores,candidates),key=lambda item:(-item[0],ids[item[1]]))
            ranks=[position for position,(_,candidate) in enumerate(ranked,1) if works[candidate]==works[query_index]]
            if ranks!=row["relevant_ranks"] or [ids[i] for _,i in ranked[:10]]!=row["top10_ids"]:
                raise ValueError("Ranking recalculado difere do persistido.")
            sampled_rankings+=1
        for condition in report["conditions"]:
            if seen[condition]!=valid_queries:raise ValueError("Condições usam queries diferentes.")
    for condition,rows in all_queries.items():
        expected=report["conditions"][condition]
        if len(rows)!=expected["query_count"]:raise ValueError("Agregação de queries incompleta.")
        for name,value in expected["metrics"].items():
            key={"map":"ap","mrr":"rr"}.get(name,name)
            np.testing.assert_allclose(np.mean([r["metrics"][key] for r in rows]),value,atol=1e-13)
    paired=None
    if primary in all_queries and neural_baseline in all_queries:
        grouped=defaultdict(list)
        for pair in primary_pairs.values():
            if set(pair)!={primary,neural_baseline}:raise ValueError("Comparação pareada incompleta.")
            row=pair[primary]
            grouped[row["work_id"]].append(row["metrics"]["ap"]-pair[neural_baseline]["metrics"]["ap"])
        sums=np.array([sum(v) for _,v in sorted(grouped.items())])
        counts=np.array([len(v) for _,v in sorted(grouped.items())])
        rng=np.random.default_rng(42)
        sampled=rng.integers(0,len(sums),size=(10000,len(sums)))
        distribution=sums[sampled].sum(axis=1)/counts[sampled].sum(axis=1)
        paired={"condition":primary,"baseline":neural_baseline,"delta_map":float(sums.sum()/counts.sum()),
                "bootstrap_95_interval":np.quantile(distribution,[.025,.975]).tolist(),
                "works":len(sums),"seed":42,"samples":10000,
                "interpretation":"Conditional on saved folds and fitted models; work-level resampling, no refitting. Primary triple logistic comparison fixed before evaluation."}
    result={"status":"passed","conditions":len(all_queries),"query_rankings_checked":sum(map(len,all_queries.values())),
            "full_rankings_recomputed_with_scalar_models":sampled_rankings,
            "training_pairs_checked":training_pairs_checked,"logistic_models_independently_refitted":models_refitted,
            "all_outer_and_inner_work_splits_disjoint":True,"identical_queries_and_galleries":True,
            "primary_comparison":paired,"source_score_checks":source_checks,
            "auditor_sha256":file_hash(Path(__file__))}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    destination=args.directory/"audit.json"
    if destination.exists():parser.error("audit.json já existe")
    result=audit(args.directory)
    destination.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
