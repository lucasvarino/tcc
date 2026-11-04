"""CLI unificada com argparse, sem dependências adicionais."""

import argparse
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
import logging
from pathlib import Path


def _experiment(args: argparse.Namespace) -> None:
    from mirfusion.experiments.builder import PipelineBuilder
    from mirfusion.experiments.config import ExperimentConfig
    result = PipelineBuilder(ExperimentConfig.load(args.config)).build().run(args.output)
    logging.info("results id=%s metrics=%s output=%s", result.experiment_id, result.metrics, result.output_directory)


def _ablation(args: argparse.Namespace) -> None:
    from mirfusion.experiments.ablation_builder import AblationBuilder
    from mirfusion.experiments.ablation_config import AblationConfig
    result = AblationBuilder(AblationConfig.load(args.config)).build().run(args.output)
    logging.info("ablation_completed study=%s conditions=%d output=%s", result.study_id, result.condition_count, result.output_directory)


def _fusion(args: argparse.Namespace) -> None:
    from .fusion import run_fusion
    result = run_fusion(args.scores, args.config, args.output)
    logging.info("fusion_completed experiment=%s output=%s", result.experiment_id, result.output_directory)


def _evaluate(args: argparse.Namespace) -> None:
    from .evaluation import evaluate_scores
    evaluate_scores(args.scores, args.output, split=args.split)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mirfusion", description="Experimentos de identificação de versões musicais.")
    try:
        package_version = version("mirfusion")
    except PackageNotFoundError:
        package_version = "development"
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_version}")
    parser.add_argument("--debug", action="store_true", help="Exibir logs de debug e traceback em caso de erro.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description, handler in (
        ("experiment", "Executar o pipeline completo por YAML.", _experiment),
        ("fusion", "Combinar scores existentes sem reprocessar áudio.", _fusion),
        ("ablation", "Executar condições de ablação sobre scores compartilhados.", _ablation),
    ):
        group = commands.add_parser(name, help=description, description=description)
        actions = group.add_subparsers(dest="action", required=True)
        run = actions.add_parser("run", help=description, description=description)
        if name == "fusion":
            run.add_argument("scores", type=Path, help="Tabela Parquet de scores brutos.")
        run.add_argument("config", type=Path, help="Configuração YAML.")
        run.add_argument("--output", type=Path, required=name == "fusion",
                         help="Diretório novo; experimento/ablação geram ID em storage.results_dir por padrão.")
        run.set_defaults(handler=handler)
    evaluate = commands.add_parser("evaluate", help="Avaliar scores existentes e persistir rankings e métricas.")
    evaluate.add_argument("scores", type=Path, help="Tabela Parquet de scores.")
    evaluate.add_argument("--output", required=True, type=Path, help="Diretório novo para rankings e métricas.")
    evaluate.add_argument("--split", choices=("test", "train"), default="test")
    evaluate.set_defaults(handler=_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(levelname)s %(message)s")
    try:
        args.handler(args)
    except KeyboardInterrupt:
        parser.exit(130, "mirfusion: execução interrompida.\n")
    except Exception as error:
        if args.debug:
            raise
        import yaml
        code = 2 if isinstance(error, (ValueError, OSError, yaml.YAMLError)) else 1
        parser.exit(code, f"mirfusion: erro: {error}\nUse --debug antes do comando para exibir o traceback.\n")
    return 0
