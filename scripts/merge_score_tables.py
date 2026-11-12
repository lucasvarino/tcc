"""Combina branches brutas com folds e pares idênticos em uma ScoreTable."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mirfusion.domain.models import ScoreTable
from mirfusion.orchestration.checkpoints import file_hash
from mirfusion.storage import ParquetScoreRepository


def merge(paths: list[Path], output: Path, experiment_id: str) -> ScoreTable:
    if len(paths) < 2:
        raise ValueError("Informe ao menos duas tabelas de scores.")
    if output.exists():
        raise FileExistsError(output)
    repository = ParquetScoreRepository()
    tables = []
    sources = []
    branches: set[str] = set()
    for path in paths:
        path = path.resolve()
        before = file_hash(path)
        table = repository.load(path)
        after = file_hash(path)
        if before != after:
            raise RuntimeError(f"Fonte mudou durante a leitura: {path}")
        current = {record.branch for record in table.records}
        overlap = branches & current
        if overlap:
            raise ValueError(f"Branches duplicadas entre fontes: {sorted(overlap)}")
        if table.cross_list is not None:
            raise ValueError("A fusão final requer validação cruzada agrupada, não cross-list.")
        if tables and table.folds != tables[0].folds:
            raise ValueError("As fontes usam folds diferentes.")
        branches |= current
        tables.append(table)
        sources.append({"path": str(path), "sha256": before, "experiment_id": table.experiment_id,
                        "record_count": len(table.records), "branches": sorted(current)})
    merged = ScoreTable(experiment_id, tables[0].folds,
                        tuple(record for table in tables for record in table.records),
                        {"type": "merged_raw_component_scores", "created_at": datetime.now(timezone.utc).isoformat(),
                         "sources": sources, "branch_counts": dict(Counter(
                             record.branch for table in tables for record in table.records))})
    repository.save(merged, output)
    reloaded = repository.load(output)
    if reloaded.records != merged.records or reloaded.folds != merged.folds:
        raise RuntimeError("Tabela combinada divergiu após persistência.")
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiment-id", default="covers80_final_components_v1")
    args = parser.parse_args()
    table = merge(args.inputs, args.output.resolve(), args.experiment_id)
    print(f"saved={args.output.resolve()} records={len(table.records)} branches={sorted({r.branch for r in table.records})}")
