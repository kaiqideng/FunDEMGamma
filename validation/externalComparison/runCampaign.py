#!/usr/bin/env python3
"""Run all FunDEMGamma benchmarks at the nominal and half time steps."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time


def run_case(executable, output, task):
    """Run one fixture in an isolated directory and retain its execution log."""
    family, case, variant = task
    log_path = output / "logs" / f"{case}-{variant}.log"
    case_output = output / case / variant
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [executable, case, variant, case_output], stdout=log, stderr=subprocess.STDOUT, check=False
        )
    elapsed = time.perf_counter() - start
    print(f"{family:6} {case:38} {variant:7} {elapsed:8.3f} s  exit {result.returncode}", flush=True)
    return family, case, variant, "cpu", result.returncode, f"{elapsed:.6f}", str(log_path.relative_to(output))


def main():
    """Launch all 76 runs and write their manifests in original case order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    executable = args.executable.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    (output / "logs").mkdir()
    with Path(__file__).with_name("benchmarks.csv").open(encoding="utf-8", newline="") as source:
        tasks = [(row["family"], row["case"], variant)
                 for row in csv.DictReader(source) for variant in ("nominal", "half")]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        rows = list(workers.map(lambda task: run_case(executable, output, task), tasks))
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(("family", "case", "variant", "backend", "return_code", "wall_seconds", "log"))
        writer.writerows(rows)
    failures = sum(row[4] != 0 for row in rows)
    print(f"{len(rows) - failures}/{len(rows)} runs completed in {time.perf_counter() - start:.2f} s.", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
