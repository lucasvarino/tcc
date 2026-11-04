"""Executa um estudo de ablação declarado por YAML sobre scores compartilhados."""

import argparse
import logging
from pathlib import Path

from mirfusion.experiments.ablation_builder import AblationBuilder
from mirfusion.experiments.ablation_config import AblationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="Diretório novo; por padrão gera ID em storage.results_dir.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = AblationBuilder(AblationConfig.load(args.config)).build().run(args.output)
    logging.info("ablation_completed study=%s conditions=%d output=%s", result.study_id, result.condition_count, result.output_directory)


if __name__ == "__main__":
    main()
