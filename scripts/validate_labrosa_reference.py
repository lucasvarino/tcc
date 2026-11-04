"""Registra executabilidade e compatibilidade da referência local do Covers80.

Não executa MATLAB/Octave. A matriz histórica só pode ser importada quando suas
listas coincidirem exatamente com as listas oficiais; divergências não são corrigidas.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from mirfusion.datasets import Covers80Dataset
from mirfusion.storage import ParquetScoreRepository
from mirfusion.storage.labrosa_reference import LabrosaMatrixImporter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/covers80/covers32k"))
    parser.add_argument("--reference-root", type=Path, default=Path("data/covers80/src"))
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Novo arquivo JSON de auditoria")
    parser.add_argument("--direction", choices=("list1_to_list2", "list2_to_list1"), default="list1_to_list2")
    parser.add_argument("--scores-output", type=Path, help="Importar matriz compatível em novo Parquet")
    parser.add_argument("--experiment-id", default="labrosa-imported-reference")
    args = parser.parse_args()
    if args.output.exists() or (args.scores_output is not None and args.scores_output.exists()):
        parser.error("Saída já existe; escolha outro caminho.")
    dataset = Covers80Dataset(args.dataset_root)
    protocol = dataset.reference_protocol(args.direction)
    sources = {}
    for path in sorted(args.reference_root.rglob("*.m")):
        with path.open("rb") as source:
            sources[path.relative_to(args.reference_root).as_posix()] = hashlib.file_digest(source, "sha256").hexdigest()
    package_readme = args.dataset_root.parent / "README"
    readme_text = package_readme.read_text(encoding="utf-8") if package_readme.is_file() else ""
    version_status = ("local_package_described_as_close_to_MIREX2006_not_final_2007"
                      if "MIREX2006" in readme_text else "source_version_unverified")
    readme_checksum = hashlib.sha256(readme_text.encode("utf-8")).hexdigest() if readme_text else None
    matrix_path = args.matrix if args.matrix is not None else args.reference_root / "cover80rslts.mat"
    importer = LabrosaMatrixImporter()
    try:
        matrix_audit = importer.audit(matrix_path, protocol)
    except (ValueError, OSError) as error:
        matrix_audit = {"source_path": str(matrix_path.resolve()), "lists_match": False, "error": str(error)}
    runtime = {name: shutil.which(name) for name in ("matlab", "octave-cli", "octave")}
    required_sources = ("calclistftrs.m", "coverTestLists.m", "chrombeatftrs.m", "beat.m", "chromxcorr.m", "mp3read.m")
    missing = [name for name in required_sources if not (args.reference_root / name).is_file()]
    document = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "reference_url": "https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/",
        "paper_url": "https://www.ee.columbia.edu/~dpwe/pubs/EllisC07-covers.pdf",
        "reference_root": str(args.reference_root.resolve()), "source_sha256": sources,
        "runtime": runtime, "missing_source_dependencies": missing,
        "execution_attempted": False, "execution_verified": False,
        "execution_status": "runtime_unavailable" if not any(runtime.values()) else "runtime_found_not_executed",
        "version_status": version_status,
        "package_readme": {"path": str(package_readme.resolve()), "sha256": readme_checksum},
        "protocol": protocol.to_dict(), "source_lists": dataset.source_lists,
        "matrix_audit": matrix_audit,
        "limitations": ["Runtime lookup does not verify toolboxes or executable compatibility.",
                        "Archived matrices do not prove input audio checksums or independent reexecution.",
                        "Published 2007 result requires that specific algorithm/version and protocol."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(document, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    if args.scores_output is not None:
        if not matrix_audit["lists_match"]:
            parser.error("Matriz incompatível; auditoria salva, importação de scores recusada.")
        table = importer.load(matrix_path, protocol, args.experiment_id)
        ParquetScoreRepository().save(table, args.scores_output)


if __name__ == "__main__":
    main()
