"""Measure pressure, parasitic velocities, centroid drift and quadrupole period in SI units."""

import csv
import math
import statistics
import sys
from pathlib import Path

RADIUS = 1.e-3
DENSITY = 1000
SIGMA = 0.072
PRESSURE = 2 * SIGMA / RADIUS
PERIOD = 2 * math.pi * math.sqrt(DENSITY * RADIUS**3 / (8 * SIGMA))


def read_trace(path):
    """Require the entire run, including the last acoustic endpoint."""
    with path.open(newline="") as stream:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    if len(rows) != 1200 or any(not math.isfinite(v) for r in rows for v in r.values()):
        raise ValueError(f"Missing or invalid samples in {path}")
    return rows


def summarize(directory):
    """Average the final nominal period and interpolate zero crossings at committed positions."""
    static = read_trace(directory / "static" / "trace.csv")
    oscillating = read_trace(directory / "oscillating" / "trace.csv")
    tail = static[-400:]
    pressures = [r["core_pressure_Pa"] for r in tail]
    pressure = statistics.mean(pressures)
    crossings = []
    previous_time, previous_value = 0, 0
    for row in oscillating:
        t = row["position_time_s"]
        if t <= previous_time:
            continue
        value = row["quadrupole"]
        if previous_value * value < 0:
            crossings.append(t - value * (t - previous_time) / (value - previous_value))
        if value != 0:
            previous_time, previous_value = t, value
    if len(crossings) < 3:
        raise ValueError(f"No complete oscillation in {directory}")
    period = 2 * (crossings[-1] - crossings[0]) / (len(crossings) - 1)
    return {
        "case": directory.name,
        "pressure_Pa": pressure,
        "theoretical_pressure_Pa": PRESSURE,
        "pressure_error_percent": 100 * abs(pressure / PRESSURE - 1),
        "pressure_std_Pa": statistics.pstdev(pressures),
        "mean_rms_speed_m_s": statistics.mean(r["rms_speed_m_s"] for r in tail),
        "max_speed_m_s": max(r["max_speed_m_s"] for r in tail),
        "max_centroid_m": max(r["centroid_m"] for r in static),
        "period_s": period,
        "theoretical_period_s": PERIOD,
        "period_error_percent": 100 * abs(period / PERIOD - 1),
        "crossings": len(crossings),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 summarizeDroplets.py CASE_DIR [CASE_DIR ...]")
    results = [summarize(Path(arg)) for arg in sys.argv[1:]]
    output = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(results)
