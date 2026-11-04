"""Atalho compatível para mirfusion ablation run."""

import sys

from mirfusion.cli.main import main as cli_main


def main() -> int:
    return cli_main(['ablation', 'run'] + sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
