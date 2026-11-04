"""Permite executar a mesma CLI por python -m mirfusion."""

from mirfusion.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
