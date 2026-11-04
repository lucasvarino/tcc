"""Atalho compatível para mirfusion evaluate."""

import sys

from mirfusion.cli.main import main as cli_main


def main() -> int:
    return cli_main(['evaluate'] + sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
