"""Mede a execução completa da ablação final em um subprocesso."""

import argparse
import json
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def rss_bytes(value: int) -> int:
    return int(value if sys.platform == "darwin" else value * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-output", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    if args.run_output.exists() or args.output.exists():
        parser.error("run-output e output devem ser caminhos novos.")
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.perf_counter()
    completed = subprocess.run([sys.executable, "-m", "mirfusion", "ablation", "run",
                                str(args.config.resolve()), "--output", str(args.run_output.resolve())],
                               check=False)
    wall_seconds = time.perf_counter() - started
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if completed.returncode:
        raise SystemExit(completed.returncode)
    result = {"status": "completed", "command": "mirfusion ablation run", "config": str(args.config.resolve()),
              "wall_seconds": wall_seconds,
              "user_cpu_seconds": usage_after.ru_utime - usage_before.ru_utime,
              "system_cpu_seconds": usage_after.ru_stime - usage_before.ru_stime,
              "peak_rss_bytes": rss_bytes(usage_after.ru_maxrss),
              "output_bytes": directory_bytes(args.run_output),
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "machine": platform.machine()},
              "temporary_output_removed": args.cleanup}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.cleanup:
        shutil.rmtree(args.run_output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
