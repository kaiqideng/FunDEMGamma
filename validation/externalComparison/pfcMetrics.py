#!/usr/bin/env python3
"""Evaluate FunDEMGamma's PFC Md=0 first-rebound and equilibrium checks."""
import argparse
import csv
import math
from pathlib import Path


CASE_PREFIX = "pfc-linear-restitution-md0-"
BETAS = (0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1)
CASES = {
    CASE_PREFIX + "beta02": {"sphere": 0.2},
    CASE_PREFIX + "beta06": {"sphere": 0.6},
    CASE_PREFIX + "sweep": {f"ball-{index:02d}": beta for index, beta in enumerate(BETAS, start=1)},
}
TIME_STEPS = {"nominal": 1e-5, "half": 5e-6}
DURATION = 1.0
SAMPLE_INTERVAL = 1e-4
SPHERE_RADIUS = 0.025
INITIAL_HEIGHT = 1.0
DENSITY = 2650.0
GRAVITY = 10.0
NORMAL_STIFFNESS = 50000.0
MASS = DENSITY * (4.0 / 3.0) * math.pi * SPHERE_RADIUS**3
WEIGHT = MASS * GRAVITY
EQUILIBRIUM_HEIGHT = SPHERE_RADIUS - WEIGHT / NORMAL_STIFFNESS
RESTITUTION_TOLERANCE = 0.01
START_OF_LATE_WINDOW = 0.8
HEIGHT_TOLERANCE = 1e-9
RELATIVE_FORCE_TOLERANCE = 1e-6
SPEED_TOLERANCE = 1e-8
EXTREMUM_HEIGHT_TOLERANCE = 1e-12
PFC_SOURCE = (
    "https://docs.itascacg.com/pfc700/pfc/docproject/source/manual/"
    "examples/verification/linear_contact_model/cmlinear_restitution.html"
)


def read_trajectories(path, ball_ids, time_step):
    """Validate the saved FunDEMGamma steps and return each expected sphere trajectory."""
    trajectories = {ball_id: [] for ball_id in ball_ids}
    final_step = round(DURATION / time_step)
    sample_stride = round(SAMPLE_INTERVAL / time_step)
    expected_steps = range(0, final_step + 1, sample_stride)
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["kind"] != "sphere":
                continue
            ball_id = row["id"]
            if ball_id not in trajectories:
                raise ValueError(f"Unexpected sphere {ball_id} in {path}")
            step = int(row["step"])
            time, height, vertical_speed, vertical_force = (
                float(row[field]) for field in ("time", "z", "vz", "fz")
            )
            if not all(map(math.isfinite, (time, height, vertical_speed, vertical_force))):
                raise ValueError(f"Non-finite sphere sample for {ball_id} at step {step} in {path}")
            if not math.isclose(time, step * time_step, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Inconsistent sample time for {ball_id} at step {step} in {path}")
            trajectories[ball_id].append((step, time, height, vertical_speed, vertical_force))
    for ball_id, samples in trajectories.items():
        if [sample[0] for sample in samples] != list(expected_steps):
            raise ValueError(f"Incomplete or incorrectly ordered samples for {ball_id} in {path}")
        if not math.isclose(samples[0][2], INITIAL_HEIGHT, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Unexpected initial height for {ball_id} in {path}")
    return trajectories


def first_apex(samples, impact_index):
    """Find the first height maximum following the first impact minimum."""
    minimum_height = samples[impact_index][2]
    peak = None
    for sample in samples[impact_index + 1 :]:
        height = sample[2]
        if peak is None:
            minimum_height = min(minimum_height, height)
            if height > minimum_height + EXTREMUM_HEIGHT_TOLERANCE:
                peak = sample
        elif height > peak[2]:
            peak = sample
        elif height < peak[2] - EXTREMUM_HEIGHT_TOLERANCE:
            return peak
    return None


def evaluate(case_id, resolution, ball_id, beta, samples):
    """Compare one FunDEMGamma trajectory with the PFC target and supplemental equilibrium criteria."""
    time_step = TIME_STEPS[resolution]
    first_impact = next((index for index, sample in enumerate(samples) if sample[2] < SPHERE_RADIUS), None)
    if first_impact is None:
        raise ValueError(f"No impact found for {case_id} {resolution} {ball_id}")
    apex = first_apex(samples, first_impact)

    height_error = relative_force_error = speed = equilibrium_passed = None
    if beta >= 0.6:
        late_start_step = round(START_OF_LATE_WINDOW / time_step)
        late_samples = [sample for sample in samples if sample[0] >= late_start_step]
        height_error = max(abs(sample[2] - EQUILIBRIUM_HEIGHT) for sample in late_samples)
        relative_force_error = max(abs(sample[4] - WEIGHT) / WEIGHT for sample in late_samples)
        speed = max(abs(sample[3]) for sample in late_samples)
        equilibrium_passed = (
            height_error < HEIGHT_TOLERANCE
            and relative_force_error < RELATIVE_FORCE_TOLERANCE
            and speed < SPEED_TOLERANCE
        )

    reference_restitution = 0.0 if beta == 1 else math.exp(-math.pi * beta / math.sqrt(1 - beta**2))
    measured_restitution = None
    if apex is not None:
        measured_restitution = math.sqrt(max(apex[2] - SPHERE_RADIUS, 0) / (INITIAL_HEIGHT - SPHERE_RADIUS))
    elif beta == 1 and equilibrium_passed and samples[-1][2] < SPHERE_RADIUS:
        # The critically damped trajectory settles below the sphere radius without a measured apex.
        measured_restitution = 0.0
    absolute_error = (
        abs(measured_restitution - reference_restitution) if measured_restitution is not None else None
    )
    restitution_passed = absolute_error is not None and absolute_error < RESTITUTION_TOLERANCE

    return {
        "case": case_id,
        "resolution": resolution,
        "ball_id": ball_id,
        "beta": beta,
        "time_step_s": time_step,
        "sample_interval_s": SAMPLE_INTERVAL,
        "normal_stiffness_n_m": NORMAL_STIFFNESS,
        "dashpot_n_s_m": 2 * beta * math.sqrt(MASS * NORMAL_STIFFNESS),
        "reference_restitution": reference_restitution,
        "first_apex_time_s": apex[1] if apex is not None else None,
        "first_apex_z_m": apex[2] if apex is not None else None,
        "rebound_observed": apex is not None and apex[2] > SPHERE_RADIUS,
        "measured_restitution": measured_restitution,
        "absolute_error": absolute_error,
        "absolute_tolerance": RESTITUTION_TOLERANCE,
        "restitution_passed": restitution_passed,
        "min_signed_force_n": min(sample[4] for sample in samples),
        "max_signed_force_n": max(sample[4] for sample in samples),
        "max_late_height_error_m": height_error,
        "max_late_relative_force_error": relative_force_error,
        "max_late_speed_m_s": speed,
        "equilibrium_passed": equilibrium_passed,
        "passed": restitution_passed and equilibrium_passed is not False,
        "reference_source": PFC_SOURCE,
    }


def main():
    """Write the metrics CSV from the six native PFC trajectories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to RUN_ROOT/pfcMetrics.csv.")
    arguments = parser.parse_args()

    metrics = []
    for case_id, balls in CASES.items():
        for resolution, time_step in TIME_STEPS.items():
            trajectory = arguments.run_root / case_id / resolution / "trajectory.csv"
            trajectories = read_trajectories(trajectory, balls, time_step)
            for ball_id, beta in balls.items():
                metrics.append(evaluate(case_id, resolution, ball_id, beta, trajectories[ball_id]))

    output = arguments.output or arguments.run_root / "pfcMetrics.csv"
    with output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=tuple(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    for resolution in TIME_STEPS:
        checks = [row for row in metrics if row["resolution"] == resolution]
        passed = sum(row["passed"] for row in checks)
        errors = [row["absolute_error"] for row in checks if row["absolute_error"] is not None]
        maximum_error = max(errors, default=math.nan)
        print(f"{resolution} {passed}/{len(checks)} passed, worst measured restitution error {maximum_error:.9g}")
    return 0 if all(row["passed"] for row in metrics) else 1


if __name__ == "__main__":
    raise SystemExit(main())
