#!/usr/bin/env python3
"""Run every registered source case with Gamma at the nominal and half time steps."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time


CASES = {'LAMMPS': ('dem01-hertz-tsuji',
            'dem01-hertz-twosphere',
            'dem01-hooke-2d-lj',
            'dem01-hooke-massvel',
            'dem01-hooke-twosphere',
            'dem01-hooke-twosphere-e02',
            'dem01-hooke-twosphere-e08',
            'dem01-hooke-veldamp',
            'dem01-hookehistory-twosphere',
            'dem01-legacy-hooke-twosphere',
            'dem01-legacy-hookehistory-twosphere',
            'dem02-hertz-peak',
            'dem02-hertz-twosphere',
            'dem02-hertzmaterial-twosphere',
            'dem02-legacy-hertzhistory-twosphere',
            'dem03-hertz-peak-wall',
            'dem03-hertz-tsuji-wall',
            'dem03-hertz-wall',
            'dem03-hertzmaterial-wall',
            'dem03-legacy-hertzhistory-wall',
            'dem04-hertz-oblique',
            'dem04-hookehistory-oblique',
            'dem05-hookehistory-slip',
            'dem05-mindlin-slip',
            'dem05-slip-mu02',
            'dem05-sliptime',
            'dem06-hookehistory-spin',
            'dem06-spin-identical',
            'dem07-hooke-rolling',
            'dem09-viscous-linear',
            'dem10-freefall',
            'dem10-stack',
            'dem11-regionwall',
            'dem13-twist-sds',
            'dem15-hooke-oblique'),
 'PFC': ('pfc-linear-restitution-md0-beta02',
         'pfc-linear-restitution-md0-beta06',
         'pfc-linear-restitution-md0-sweep')}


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
    tasks = [(family, case, variant)
             for family, cases in CASES.items()
             for case in cases
             for variant in ("nominal", "half")]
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
