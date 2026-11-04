"""Executa um experimento completo a partir de YAML, com cache e CV agrupada."""

import argparse
import logging
from pathlib import Path

from mirfusion.experiments.builder import PipelineBuilder
from mirfusion.experiments.config import ExperimentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="Diretório novo; por padrão gera ID único em storage.results_dir.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = PipelineBuilder(ExperimentConfig.load(args.config)).build().run(args.output)
    logging.info("results id=%s metrics=%s", result.experiment_id, result.metrics)


if __name__ == "__main__":
    main()
