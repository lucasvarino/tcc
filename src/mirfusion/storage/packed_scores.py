"""Cache simétrico triangular de scores, sem materializar objetos por par."""

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import numpy as np

from mirfusion.orchestration.checkpoints import digest, file_hash


def packed_indices(n: int, queries: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q, c = np.broadcast_arrays(np.asarray(queries,dtype=np.int64),np.asarray(candidates,dtype=np.int64))
    if np.any(q<0) or np.any(c<0) or np.any(q>=n) or np.any(c>=n):
        raise ValueError("Índice fora da tabela de faixas.")
    low, high = np.minimum(q,c),np.maximum(q,c)
    diagonal = low==high
    indices = low*n-low*(low+1)//2+high-low-1
    return np.where(diagonal,0,indices),diagonal


class PackedScoreSource:
    def __init__(self, paths: dict[str,Path], directions: dict[str,bool], size: int) -> None:
        self.size,self.directions=size,dict(directions)
        self.arrays={name:np.load(path,mmap_mode="r",allow_pickle=False) for name,path in paths.items()}
        if set(self.arrays)!=set(directions) or any(a.shape!=(size*(size-1)//2,) for a in self.arrays.values()):
            raise ValueError("Caches e direções de score incompatíveis.")

    def pairs(self, name: str, queries: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        indices,diagonal=packed_indices(self.size,queries,candidates)
        return np.where(diagonal,0.,self.arrays[name][indices])

    def matrix(self, name: str, queries: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        return self.pairs(name,np.asarray(queries)[:,None],np.asarray(candidates)[None,:])


def build_packed_scores(path: Path, size: int, signature: dict[str,Any],
                        scorer: Callable[[np.ndarray,np.ndarray],np.ndarray], block_size: int=32) -> Path:
    path.parent.mkdir(parents=True,exist_ok=True)
    metadata_path=path.with_suffix(".json")
    key=digest(signature)
    state={"signature":signature,"signature_hash":key,"rows":0,"status":"building"}
    if metadata_path.exists():
        previous=json.loads(metadata_path.read_text())
        if previous["signature_hash"]!=key:
            raise ValueError("Cache de scores pertence a outra configuração.")
        if previous["status"]=="completed":
            if file_hash(path)!=previous["sha256"]:
                raise ValueError("Cache de scores corrompido.")
            return path
        state=previous
    elif path.exists():
        raise ValueError("Cache de scores sem proveniência.")
    values=np.lib.format.open_memmap(path,mode="r+" if path.exists() else "w+",
                                    dtype=np.float32,shape=(size*(size-1)//2,))
    if values.shape!=(size*(size-1)//2,):
        raise ValueError("Tamanho do cache incompatível.")
    def save():
        tmp=metadata_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state,indent=2)+"\n")
        tmp.replace(metadata_path)
    save()
    gallery=np.arange(size)
    for start in range(state["rows"],size,block_size):
        queries=np.arange(start,min(size,start+block_size))
        scores=np.asarray(scorer(queries,gallery),dtype=np.float32)
        if scores.shape!=(len(queries),size) or not np.isfinite(scores).all():
            raise ValueError("Bloco de scores inválido.")
        for row,index in enumerate(queries):
            offset=index*size-index*(index+1)//2
            values[offset:offset+size-index-1]=scores[row,index+1:]
        values.flush()
        state["rows"]=int(queries[-1])+1
        save()
    state.update(status="completed",sha256=file_hash(path))
    save()
    return path
