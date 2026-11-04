"""Executa todas as combinações de regressão logística sobre scores congelados."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys

import yaml

from mirfusion.orchestration.checkpoints import file_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    branches = ("mfcc", "chroma", "mfcc_ssm", "beat_chroma")
    configurations = []
    for size in range(2, 5):
        for subset in itertools.combinations(branches, size):
            configurations.append({"experiment_id": f"logistic-{'-'.join(subset)}", "branches": list(subset),
                "normalization": "standard", "fusion": {"strategy": "logistic_regression", "params": {
                    "max_iter": 1000, "random_state": 42, "class_weight": None}},
                "selection": {"n_splits": 3, "seed": 42, "param_grid": {"C": [.01, .1, 1., 10.]}}})
    (args.output / "plan.json").write_text(json.dumps({"source": str(args.scores.resolve()),
        "sha256": file_hash(args.scores), "configurations": configurations,
        "caveat": "Prior development exposure to Covers80; combinations are descriptive, not selected on test."}, indent=2) + "\n")
    configs = args.output / "configs"
    configs.mkdir()
    summaries = []
    for index, config in enumerate(configurations, 1):
        name = f"{index:02d}-{'-'.join(config['branches'])}"
        path = configs / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        subprocess.run([sys.executable, str(Path(__file__).with_name("run_fusion.py")), str(args.scores),
                        str(path), "--output", str(args.output / name)], check=True)
        report = json.loads((args.output / name / "evaluation/metrics.json").read_text())
        summary = next(s for s in report["summaries"] if s["branch"] == "fusion:logistic_regression")
        summaries.append({"condition": name, "branches": config["branches"], **summary})
        (args.output / "summary.json").write_text(json.dumps({"conditions": summaries,
            "completed": len(summaries), "total": len(configurations)}, indent=2) + "\n")
        print(f"completed {index}/{len(configurations)} {name}", flush=True)
    with (args.output / "summary.csv").open("x", newline="") as output:
        rows = [{"condition": s["condition"], "branches": " + ".join(s["branches"]), **s["metrics"]} for s in summaries]
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
