"""Atalho compatível para mirfusion experiment run."""

import sys

from mirfusion.cli.main import main as cli_main


def main() -> int:
    return cli_main(['experiment', 'run'] + sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
