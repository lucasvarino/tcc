"""Atalho compatível para mirfusion fusion run."""

import sys

from mirfusion.cli.main import main as cli_main


def main() -> int:
    return cli_main(['fusion', 'run'] + sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
