"""Experimentos de fusão em blocos sobre scores fixos, com folds por obra.

Reutiliza estratégias/normalizadores registrados; não conhece extractors,
features ou implementações concretas de armazenamento. Distratores participam
das galerias e da amostragem de negativos, sem virarem queries sem relevantes.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations, product
import json
import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mirfusion.domain.models import FusionInput
from mirfusion.fusion import FUSION_REGISTRY, NORMALIZER_REGISTRY
from mirfusion.domain.protocols.repositories import ModelRepository
from mirfusion.orchestration.checkpoints import digest,file_hash


class BlockScoreSource(Protocol):
    directions: dict[str,bool]

    def pairs(self, name: str, queries: np.ndarray, candidates: np.ndarray) -> np.ndarray: ...

    def matrix(self, name: str, queries: np.ndarray, candidates: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class BlockCondition:
    condition_id: str
    branches: tuple[str,...]
    strategy: str | None
    params: dict[str,Any]
    selection: dict[str,Any] | None


def plan_conditions(branches: list[str], strategies: list[dict]) -> tuple[BlockCondition,...]:
    if not branches or len(set(branches))!=len(branches):
        raise ValueError("Branches devem ser únicas e não vazias.")
    result=[]
    for size in range(1,len(branches)+1):
        for subset in combinations(branches,size):
            if size==1:
                result.append(BlockCondition(f"single:{subset[0]}",subset,None,{},None))
                continue
            for spec in strategies:
                name=spec["strategy"]
                if name not in FUSION_REGISTRY:
                    raise ValueError(f"Estratégia desconhecida: {name}")
                params=dict(spec.get("params",{}))
                if "subset_weights" in spec:
                    weights={k:spec["subset_weights"][k] for k in subset}
                    total=sum(weights.values())
                    if total<=0:raise ValueError("Soma de pesos deve ser positiva.")
                    params["weights"]={k:v/total for k,v in weights.items()}
                instance=FUSION_REGISTRY[name](feature_order=subset,**params)
                if not callable(getattr(instance,"predict_scores",None)):
                    raise ValueError("Estratégia requer predict_scores para execução em blocos.")
                selection=spec.get("selection")
                if selection is not None:
                    if set(selection)!={"n_splits","param_grid"} or type(selection["n_splits"]) is not int or selection["n_splits"]<2:
                        raise ValueError("Seleção requer n_splits>=2 e param_grid.")
                    grid=selection["param_grid"]
                    if not isinstance(grid,dict) or not grid or any(not isinstance(v,list) or not v for v in grid.values()):
                        raise ValueError("Grade de parâmetros inválida.")
                    for values in product(*grid.values()):
                        FUSION_REGISTRY[name](feature_order=subset,**{**params,**dict(zip(grid,values))})
                result.append(BlockCondition(name+":"+"+".join(subset),subset,name,params,spec.get("selection")))
    if len({c.condition_id for c in result})!=len(result):
        raise ValueError("Condições duplicadas.")
    return tuple(result)


def work_partitions(indices: np.ndarray, works: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray,np.ndarray]]:
    groups=np.array(sorted(set(works[indices])))
    if n_splits<2 or n_splits>len(groups):
        raise ValueError("Número de folds incompatível com as obras.")
    shuffled=np.random.default_rng(seed).permutation(groups)
    result=[]
    for test_groups in np.array_split(shuffled,n_splits):
        test_mask=np.isin(works[indices],test_groups)
        result.append((indices[~test_mask],indices[test_mask]))
    return result


def sampled_pairs(indices: np.ndarray, works: np.ndarray, negatives_per_query: int, seed: int) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    if type(negatives_per_query) is not int or negatives_per_query<1:
        raise ValueError("negatives_per_query deve ser positivo.")
    rng=np.random.default_rng(seed)
    grouped={work:indices[works[indices]==work] for work in sorted(set(works[indices]))}
    queries,candidates,labels=[],[],[]
    for work,versions in grouped.items():
        if len(versions)<2:
            continue
        negatives=indices[works[indices]!=work]
        count=min(negatives_per_query,len(negatives))
        if not count:raise ValueError("Treino requer obras diferentes para negativos.")
        for query in versions:
            positives=versions[versions!=query]
            selected=rng.choice(negatives,size=count,replace=False)
            queries.extend([query]*(len(positives)+count))
            candidates.extend(positives.tolist()+selected.tolist())
            labels.extend([1]*len(positives)+[0]*count)
    if not queries:raise ValueError("Treino sem queries com outra versão.")
    return np.array(queries,dtype=np.int32),np.array(candidates,dtype=np.int32),np.array(labels,dtype=np.int8)


class BlockedFusionExperiment:
    def __init__(self, track_ids: list[str], work_ids: list[str], source: BlockScoreSource,
                 conditions: tuple[BlockCondition,...], *, n_splits: int=5, seed: int=42,
                 negatives_per_query: int=32, normalization: str="standard", block_size: int=32) -> None:
        if len(track_ids)!=len(work_ids) or len(set(track_ids))!=len(track_ids):
            raise ValueError("IDs de faixas/obras inválidos.")
        if normalization not in NORMALIZER_REGISTRY or block_size<1:
            raise ValueError("Normalização/tamanho do bloco inválidos.")
        self.track_ids=np.array(track_ids)
        self.works=np.array(work_ids)
        self.source,self.conditions=source,conditions
        self.branches=tuple(dict.fromkeys(name for c in conditions for name in c.branches))
        if not set(self.branches)<=set(source.directions):
            raise ValueError("Branches ausentes na fonte de scores.")
        self.seed,self.negatives=seed,negatives_per_query
        self.normalization,self.block_size=normalization,block_size
        self.model_repository: ModelRepository | None=None
        self.folds=work_partitions(np.arange(len(track_ids)),self.works,n_splits,seed)
        for train,test in self.folds:
            self._queries(train)
            self._queries(test)
            if set(self.works[train])&set(self.works[test]):raise ValueError("Vazamento por obra.")

    def _queries(self, indices: np.ndarray) -> np.ndarray:
        counts=Counter(self.works[indices])
        queries=np.array([i for i in indices if counts[self.works[i]]>1],dtype=np.int32)
        if not len(queries):raise ValueError("Partição sem queries válidas.")
        return queries

    def _training(self, indices: np.ndarray, seed: int):
        query,candidate,labels=sampled_pairs(indices,self.works,self.negatives,seed)
        raw={name:self.source.pairs(name,query,candidate) for name in self.branches}
        normalizers={name:NORMALIZER_REGISTRY[self.normalization]() for name in self.branches}
        normalized={}
        for name,normalizer in normalizers.items():
            normalizer.fit(raw[name],higher_is_better=self.source.directions[name])
            normalized[name]=normalizer.transform_scores(raw[name])
        return query,candidate,labels,raw,normalizers,normalized

    def _fit(self, condition: BlockCondition, parameters: dict, training):
        query,candidate,labels,raw,normalizers,normalized=training
        strategy=FUSION_REGISTRY[condition.strategy](feature_order=condition.branches,**parameters)
        fit_scores=getattr(strategy,"fit_scores",None)
        if fit_scores is not None:
            fit_scores({name:normalized[name] for name in condition.branches},labels)
            return strategy
        inputs=[FusionInput(str(self.track_ids[q]),str(self.track_ids[c]),
                           {name:float(normalized[name][i]) for name in condition.branches})
                for i,(q,c) in enumerate(zip(query,candidate))]
        strategy.fit(inputs,labels)
        return strategy

    def _predict(self, condition, strategy, normalizers, raw):
        if condition.strategy is None:
            name=condition.branches[0]
            return raw[name]*(1. if self.source.directions[name] else -1.)
        values={name:normalizers[name].transform_scores(raw[name]) for name in condition.branches}
        method=getattr(strategy,"predict_scores",None)
        if method is None:
            raise ValueError("Execução em blocos requer predict_scores na estratégia.")
        return method(values)

    def _evaluate(self, gallery: np.ndarray, models: list[tuple[BlockCondition,Any]], normalizers: dict,
                  *, fold_id: int, output=None) -> dict[str,dict]:
        # A ordem estável define o desempate por candidate_id, comum a todos.
        gallery=gallery[np.argsort(self.track_ids[gallery],kind="stable")]
        queries=self._queries(gallery)
        accumulated={c.condition_id:[] for c,_ in models}
        gallery_works=self.works[gallery]
        for start in range(0,len(queries),self.block_size):
            batch=queries[start:start+self.block_size]
            raw={name:self.source.matrix(name,batch,gallery) for name in self.branches}
            for condition,strategy in models:
                scores=self._predict(condition,strategy,normalizers,raw)
                scores=np.asarray(scores,dtype=np.float64).copy()
                self_mask=batch[:,None]==gallery[None,:]
                scores[self_mask]=-np.inf
                order=np.argsort(-scores,axis=1,kind="stable")
                for offset,query in enumerate(batch):
                    ranked=gallery[order[offset]]
                    ranked=ranked[ranked!=query]
                    relevant=(self.works[ranked]==self.works[query])&(ranked!=query)
                    ranks=np.flatnonzero(relevant)+1
                    expected=np.sum(gallery_works==self.works[query])-1
                    if len(ranks)!=expected or expected<1:
                        raise ValueError("Ranking incompleto ou sem relevantes.")
                    metrics={"ap":float(np.mean(np.arange(1,len(ranks)+1)/ranks)),
                             "rr":float(1/ranks[0]),"mr1":int(ranks[0]),
                             **{f"recall_at_{k}":float(np.mean(ranks<=k)) for k in (1,5,10)}}
                    accumulated[condition.condition_id].append(metrics)
                    if output is not None:
                        row={"condition_id":condition.condition_id,"fold_id":fold_id,
                             "query_id":str(self.track_ids[query]),"work_id":str(self.works[query]),
                             "gallery_size":len(gallery)-1,"relevant_count":len(ranks),
                             "relevant_ranks":ranks.tolist(),"top10_ids":self.track_ids[ranked[:10]].tolist(),
                             "metrics":metrics}
                        output.write(json.dumps(row)+"\n")
            if start%1024==0:
                logging.info("evaluation_block fold=%d queries=%d/%d models=%d",fold_id,min(start+self.block_size,len(queries)),len(queries),len(models))
        return {name:{"query_count":len(rows),"gallery_size":len(gallery)-1,
                       "metrics":{("map" if key=="ap" else "mrr" if key=="rr" else key):
                                  float(np.mean([r[key] for r in rows])) for key in rows[0]}}
                for name,rows in accumulated.items()}

    def _selection(self, train: np.ndarray, fold_id: int) -> tuple[dict,dict]:
        selected={c.condition_id:dict(c.params) for c in self.conditions if c.strategy is not None}
        learned=[c for c in self.conditions if c.selection is not None]
        if not learned:return selected,{}
        split_counts={c.selection["n_splits"] for c in learned}
        if len(split_counts)!=1:raise ValueError("A seleção deve compartilhar os folds internos.")
        n_splits=next(iter(split_counts))
        trials={}
        for condition in learned:
            grid=condition.selection["param_grid"]
            candidates=[{**condition.params,**dict(zip(grid,values))} for values in product(*grid.values())]
            trials[condition.condition_id]=[{"parameters":p,"folds":[]} for p in candidates]
        for inner,(fit_indices,validation) in enumerate(work_partitions(train,self.works,n_splits,self.seed+fold_id)):
            training=self._training(fit_indices,self.seed+fold_id*100+inner+1)
            jobs=[]
            for condition in learned:
                for index,trial in enumerate(trials[condition.condition_id]):
                    trial_condition=BlockCondition(condition.condition_id+f":trial{index}",condition.branches,
                                                   condition.strategy,trial["parameters"],None)
                    model=self._fit(trial_condition,trial["parameters"],training)
                    jobs.append((trial_condition,model))
            summaries=self._evaluate(validation,jobs,training[4],fold_id=fold_id)
            for condition in learned:
                for index,trial in enumerate(trials[condition.condition_id]):
                    summary=summaries[condition.condition_id+f":trial{index}"]
                    trial["folds"].append({"fold_id":inner,**summary,
                        "train_work_ids":sorted(set(self.works[fit_indices])),
                        "validation_work_ids":sorted(set(self.works[validation])),
                        "normalizers":{name:n.state() for name,n in training[4].items()}})
            logging.info("inner_selection_completed outer_fold=%d inner_fold=%d",fold_id,inner)
        for condition in learned:
            for trial in trials[condition.condition_id]:
                trial["map"]=sum(f["metrics"]["map"]*f["query_count"] for f in trial["folds"])/sum(f["query_count"] for f in trial["folds"])
            best=max(range(len(trials[condition.condition_id])),key=lambda i:trials[condition.condition_id][i]["map"])
            selected[condition.condition_id]=trials[condition.condition_id][best]["parameters"]
            trials[condition.condition_id]={"trials":trials[condition.condition_id],"selected_index":best,
                                            "metric":"map","tie_break":"first_declared"}
        return selected,trials

    def run(self, directory: Path, provenance: dict, *, resume: bool=False) -> dict:
        if directory.exists() and not resume:
            raise FileExistsError(directory)
        directory.mkdir(parents=True,exist_ok=True)
        plan=[{"condition_id":c.condition_id,"branches":c.branches,"strategy":c.strategy,
               "params":c.params,"selection":c.selection} for c in self.conditions]
        configuration={"plan":plan,"provenance":provenance,"seed":self.seed,"fold_count":len(self.folds),
                       "normalization":self.normalization,"negatives_per_query":self.negatives,
                       "code_sha256":file_hash(Path(__file__))}
        signature=digest(configuration)
        config_path=directory/"config.json"
        if resume and any(directory.iterdir()) and not config_path.exists():
            raise ValueError("Diretório existente sem configuração de execução.")
        previous=json.loads(config_path.read_text()) if config_path.exists() else {}
        if previous and previous["signature"]!=signature:
            raise ValueError("Configuração/proveniência de retomada divergente.")
        started_at=previous.get("started_at",datetime.now(timezone.utc).isoformat())
        config_path.write_text(json.dumps({"signature":signature,"configuration":configuration,
                                          "experiment_id":directory.name,"started_at":started_at},indent=2)+"\n")
        (directory/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
        fold_summaries=[]
        for fold_id,(train,test) in enumerate(self.folds):
            logging.info("outer_fold_started fold=%d train_tracks=%d test_tracks=%d",fold_id,len(train),len(test))
            fold_dir=directory/f"fold_{fold_id}"
            complete=fold_dir/"completed.json"
            if complete.exists():
                checkpoint=json.loads(complete.read_text())
                if checkpoint["signature"]!=signature or any(file_hash(fold_dir/name)!=sha for name,sha in checkpoint["files"].items()):
                    raise ValueError("Checkpoint de fold corrompido.")
                fold_summaries.append(json.loads((fold_dir/"metrics.json").read_text()))
                logging.info("outer_fold_cache_hit fold=%d",fold_id)
                continue
            if fold_dir.exists():
                backup=directory/(fold_dir.name+"_partial_"+str(len(list(directory.glob(fold_dir.name+"_partial_*")))))
                fold_dir.rename(backup)
            fold_dir.mkdir()
            split={"fold_id":fold_id,"train_track_ids":self.track_ids[train].tolist(),
                   "test_track_ids":self.track_ids[test].tolist(),
                   "query_test_ids":self.track_ids[self._queries(test)].tolist(),
                   "train_work_ids":sorted(set(self.works[train])),"test_work_ids":sorted(set(self.works[test]))}
            (fold_dir/"split.json").write_text(json.dumps(split,indent=2)+"\n")
            selected,trials=self._selection(train,fold_id)
            training=self._training(train,self.seed+fold_id*100)
            q,c,labels,raw,normalizers,normalized=training
            np.savez_compressed(fold_dir/"training_pairs.npz",query_indices=q,candidate_indices=c,labels=labels,
                                **{f"raw_{name}":values for name,values in raw.items()})
            models=[]
            states={}
            for condition in self.conditions:
                if condition.strategy is None:
                    models.append((condition,None))
                    continue
                model=self._fit(condition,selected[condition.condition_id],training)
                models.append((condition,model))
                state={"fusion":model.state(),
                    "normalizers":{name:normalizers[name].state() for name in condition.branches},
                    "training_pair_count":len(labels),"seed":self.seed,"feature_order":condition.branches,
                    "selection":trials.get(condition.condition_id)}
                states[condition.condition_id]=state
                if self.model_repository is not None:
                    model_dir=fold_dir/"models"/digest({"condition":condition.condition_id})[:16]
                    path=self.model_repository.save_fold(str(fold_id),state,model_dir)
                    restored=self.model_repository.load_fold(path,list(condition.branches))
                    for i in range(min(10,len(labels))):
                        raw_input=FusionInput(str(self.track_ids[q[i]]),str(self.track_ids[c[i]]),
                            {name:float(raw[name][i]) for name in condition.branches})
                        normalized_input=FusionInput(raw_input.query_id,raw_input.candidate_id,
                            {name:float(normalized[name][i]) for name in condition.branches})
                        if not np.isclose(restored.predict_score(raw_input),model.predict_score(normalized_input),atol=1e-13,rtol=1e-13):
                            raise ValueError("Modelo recarregado diverge da execução.")
            (fold_dir/"models.json").write_text(json.dumps(states,indent=2)+"\n")
            with (fold_dir/"query_metrics.jsonl").open("w") as output:
                summary=self._evaluate(test,models,normalizers,fold_id=fold_id,output=output)
            (fold_dir/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
            files={str(p.relative_to(fold_dir)):file_hash(p) for p in fold_dir.rglob("*") if p.is_file()}
            complete.write_text(json.dumps({"signature":signature,"files":files},indent=2)+"\n")
            fold_summaries.append(summary)
        summary={}
        for condition in self.conditions:
            counts=[f[condition.condition_id]["query_count"] for f in fold_summaries]
            metrics={name:sum(f[condition.condition_id]["metrics"][name]*count for f,count in zip(fold_summaries,counts))/sum(counts)
                     for name in fold_summaries[0][condition.condition_id]["metrics"]}
            summary[condition.condition_id]={"branches":condition.branches,"strategy":condition.strategy or "single",
                                             "query_count":sum(counts),"metrics":metrics}
        report={"status":"completed","conditions":summary,"provenance":provenance,
                "protocol":"grouped_outer_cv_complete_partition_galleries_no_singleton_queries",
                "fold_count":len(self.folds),"seed":self.seed,"negative_sampling_train_only":self.negatives}
        previous_report=json.loads((directory/"summary.json").read_text()) if (directory/"summary.json").exists() else {}
        report.update(experiment_id=directory.name,started_at=started_at,
                      completed_at=previous_report.get("completed_at",datetime.now(timezone.utc).isoformat()))
        (directory/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        return report
