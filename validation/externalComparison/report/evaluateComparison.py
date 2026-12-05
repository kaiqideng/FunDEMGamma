#!/usr/bin/env python3
"""Evaluate FunDEMGamma results against pinned LAMMPS and published PFC targets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

RUNS = ("nominal", "half")
FIELDS = ("time", "x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", "fx", "fy", "fz",
          "tx", "ty", "tz", "translational_kinetic_energy")
FIELD_INDEX = {key: index for index, key in enumerate(FIELDS)}
KINEMATIC_FIELDS = ["x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", "tx", "ty", "tz"]
UNITS = dict.fromkeys(("x", "y", "z", "overlap"), "m")
UNITS.update(dict.fromkeys(("vx", "vy", "vz", "falling_speed"), "m/s"))
UNITS.update(dict.fromkeys(("wx", "wy", "wz"), "rad/s"))
UNITS.update(dict.fromkeys(("tx", "ty", "tz"), "N m"))
UNITS.update(dict.fromkeys(("normal_force", "fz"), "N"))
UNITS.update(dict.fromkeys(("stack_energy", "peak_energy", "translational_plus_contact_energy"), "J"))
UNITS["momentum_x"] = "kg m/s"
PFC_REFERENCE = ("https://docs.itascacg.com/pfc700/pfc/docproject/source/manual/examples/verification/"
                 "linear_contact_model/cmlinear_restitution.html")
LAMMPS_CHECKER = "https://github.com/lammps/lammps/blob/{pin}/unittest/granular/test_analytic_models.cpp"
METRIC_COLUMNS = ("family", "case", "run", "dt_s", "time_s", "quantity", "target", "unit", "expected",
                  "actual", "error_kind", "error", "tolerance", "criterion", "outcome", "basis")
POINT_COLUMNS = ("family", "case", "run", "time_s", "step", "body", "quantity", "unit", "reference",
                 "FunDEMGamma", "absolute_difference", "source_checkpoint_file")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite value: {value}")
    return result


class Trajectory:
    def __init__(self, path):
        self.bodies = defaultdict(dict)
        for row in read_csv(path):
            if row["kind"].lower() != "sphere":
                continue
            step = int(row["step"])
            samples = self.bodies[row["id"]]
            if samples and step <= next(reversed(samples)):
                raise ValueError(f"{path}: non-increasing step for {row['id']}")
            samples[step] = tuple(number(row[key]) for key in FIELDS)
        if not self.bodies:
            raise ValueError(f"{path}: no sphere observations")

    def value(self, body, step, field):
        return self.bodies[body][step][FIELD_INDEX[field]]

    def series(self, body, field):
        index = FIELD_INDEX[field]
        return [(row[0], row[index]) for row in self.bodies[body].values()]


@dataclass(frozen=True)
class ReferencePoint:
    step: int
    time: float
    body: str
    field: str
    value: float
    mapping: str = "identity"


def checkpoints(case, first_body):
    paths = case / "checkpoints"
    source = paths / "official_checkpoint_comparison.csv"
    if not source.is_file():
        source = paths / "source_checkpoint_comparison.csv"
    points = []
    vector_fields = {"run_pos": ("x", "y", "z"), "run_vel": ("vx", "vy", "vz"),
                     "run_omega": ("wx", "wy", "wz"), "run_torque": ("tx", "ty", "tz")}
    for row in read_csv(source):
        if row["run"] != "cpu":
            continue
        body = row.get("instance") or first_body
        step = int(row["native_step"])
        time = number(row["time_s"])
        if "quantity" in row:
            fields = vector_fields.get(row["quantity"], ())
            for axis, field in zip("xyz", fields):
                mapping = "periodic" if (field in ("x", "y") and
                                       row.get("native_coordinate_mapping", "").startswith("source periodic box")) else "identity"
                points.append(ReferencePoint(step, time, body, field, number(row[f"expected_{axis}"]), mapping))
            continue
        if "reference_official_y_m" in row:
            points.extend((ReferencePoint(step, time, body, "z", number(row["reference_official_y_m"])),
                           ReferencePoint(step, time, body, "vz", number(row["reference_official_vy_m_s"]))))
            continue
        for axis in "xyz":
            position = (f"reference_{axis}_unwrapped_m" if f"reference_{axis}_unwrapped_m" in row else
                        f"reference_{axis}_m")
            for key, field in ((position, axis), (f"reference_v{axis}_m_s", f"v{axis}"),
                               (f"reference_omega_{axis}_rad_s", f"w{axis}"),
                               (f"reference_torque_{axis}_N_m", f"t{axis}")):
                if row.get(key) not in ("", None):
                    points.append(ReferencePoint(step, time, body, field, number(row[key])))
    return source, points


def outcome_rows(case, run, trace, dt, end, changes):
    """Apply the official checks documented for Beta ports with empty literal check lists."""
    final = end
    def particle(step, body, field, target, tolerance):
        return (step, field, body, trace.value(body, step, field), target, tolerance, "relative")

    if case in {"dem01-hertz-twosphere", "dem01-hooke-2d-lj", "dem01-hooke-twosphere",
                "dem01-hookehistory-twosphere"}:
        check_time = 4.1e-5 if case == "dem01-hertz-twosphere" else final * dt
        step = round(check_time / dt)
        initial_left = trace.value("left", 0, "vx")
        initial_right = trace.value("right", 0, "vx")
        mass = 2 * trace.value("left", 0, "translational_kinetic_energy") / initial_left**2
        left = trace.value("left", step, "vx")
        right = trace.value("right", step, "vx")
        return [(step, "restitution", "left/right", (right - left)/(initial_left - initial_right),
                 .5, .02, "relative"),
                (step, "momentum_x", "left/right", mass*(left+right), 0, .02*2*mass*initial_left, "absolute")]

    if case in {"dem02-hertz-twosphere", "dem02-hertzmaterial-twosphere",
                "dem03-hertz-wall", "dem03-hertzmaterial-wall"}:
        step = (1508 if case.startswith("dem02") else 2138) * (1 if run == "nominal" else 2)
        # These frictionless cases have exactly one interacting pair at the official check.
        samples = changes.get(step, [])
        if len(samples) > 1:
            raise ValueError(f"{case}/{run}: more than one contact at the Hertz energy check")
        energy = (0.4 * abs(number(samples[0]["normal_force"])) * number(samples[0]["overlap"])) if samples else 0
        initial_energy = sum(trace.value(body, 0, "translational_kinetic_energy") for body in trace.bodies)
        return [(step, "peak_energy", "contact", energy, initial_energy, .01, "relative")]

    if case == "dem04-hookehistory-oblique":
        step = round(2.857e-5 / dt)
        return [particle(step, "sphere", field, target, .01)
                for field, target in (("vx", 1.962678784), ("vz", 2.927848), ("wy", 544.221216))]
    if case in {"dem05-hookehistory-slip", "dem05-mindlin-slip", "dem05-slip-mu02"}:
        return [particle(final, "sphere", field, target, .01)
                for field, target in (("vx", 5/7), ("wy", 5/7/.0025))]
    if case == "dem06-hookehistory-spin":
        step = round(.0013 / dt)
        return [particle(step, "small", field, target, .07)
                for field, target in (("vx", .12), ("vz", .10), ("wy", 19.86))]
    if case == "dem07-hooke-rolling":
        return [particle(round(.007 / dt), "sphere", "wy", .65, .01)]
    if case == "dem13-twist-sds":
        return [particle(round(.03 / dt), "sphere", "wz", 8.8, .01)]
    if case == "dem09-viscous-linear":
        return [(final, "falling_speed", "sphere", -trace.value("sphere", final, "vz"),
                 9.81/95.4929658551372, .005, "relative")]
    if case == "dem10-stack":
        masses = {body: density * (4*math.pi/3) * .0005**3
                  for body, density in (("lower", 20000), ("upper", 10000))}
        potential_initial = 9.81 * (masses["lower"]*.00045 + masses["upper"]*.00135)
        initial_energy = potential_initial + .5*1000*(2*.00005**2 + .0001**2)
        energy = sum(trace.value(body, final, "translational_kinetic_energy") +
                     mass*9.81*trace.value(body, final, "z") for body, mass in masses.items())
        energy += sum(number(row["elastic_energy"]) for row in changes.get(final, []))
        return [(final, "stack_energy", "both spheres", energy, initial_energy, .0005, "relative")]
    return []


def metric(family, case, run, dt, step_time, quantity, target, actual, expected, tolerance, kind,
           basis, strict=False):
    error = abs(actual - expected)
    if kind == "relative":
        error /= abs(expected)
    passes = error < tolerance if strict else error <= tolerance
    return dict(zip(METRIC_COLUMNS, (family, case, run, dt, step_time, quantity, target,
                                     UNITS.get(quantity, ""), expected, actual, kind, error, tolerance,
                                     "<" if strict else "<=", "PASS" if passes else "FAIL", basis)))


def run_limits(case_path, expected_steps):
    if not case_path.is_dir():
        return None
    summary = case_path / "summary.txt"
    if not summary.is_file():
        return None
    match = re.search(r"Completed steps:\s*(\d+)(?:\s*/\s*(\d+))?", summary.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"Missing completion counts in {summary}")
    return int(match.group(1)), int(match.group(2) or expected_steps)


def align_points(family, case_id, run, dt, trace, points, path):
    for point in points:
        step = point.step * (2 if run == "half" else 1)
        if step not in trace.bodies.get(point.body, {}):
            continue
        time = trace.value(point.body, step, "time")
        if abs(time - point.time) > max(dt*1e-4, 2e-11):
            raise ValueError(f"Checkpoint time mismatch for {case_id}/{run}/{point.body} step {step}: {time:g} vs {point.time:g}")
        actual = trace.value(point.body, step, point.field)
        if point.mapping == "periodic":
            low, width = (-.05, .55 if point.field == "x" else .10)
            actual = (actual-low) % width + low
        yield dict(zip(POINT_COLUMNS, (family, case_id, run, point.time, step, point.body, point.field,
                                        UNITS.get(point.field, ""), point.value, actual,
                                        abs(actual-point.value), str(path.name))))


def get_checks(case_path, family, case_id, run, dt, last_step, trace):
    source = case_path / "comparison.csv"
    native_rows = list(read_csv(source))
    for row in native_rows:
        result = metric(family, case_id, run, dt, number(row["time"]), row["quantity"], row["target"],
                        number(row["actual"]), number(row["expected"]), number(row["tolerance"]), row["error_kind"],
                        "Pinned case check")
        if result["outcome"] != ("PASS" if row["passed"].lower() in ("1", "true") else "FAIL"):
            raise ValueError(f"{source}: inconsistent acceptance flag")
        yield result
    if native_rows or family == "PFC":
        return
    contacts = defaultdict(list)
    if case_id.startswith(("dem02-", "dem03-")) or case_id == "dem10-stack":
        # These derived checks use a fixed saved time. Reading only those frames avoids buffering a trace.
        selected = (1508 if case_id.startswith("dem02-") else 2138) * (2 if run == "half" else 1)
        if case_id == "dem10-stack":
            selected = last_step
        for row in read_csv(case_path / "contacts.csv"):
            if int(row["step"]) == selected:
                contacts[selected].append(row)
    for step, quantity, target, actual, expected, limit, kind in outcome_rows(
            case_id, run, trace, dt, last_step, contacts):
        body = next(iter(trace.bodies))
        yield metric(family, case_id, run, dt, trace.value(body, step, "time"), quantity, target, actual, expected,
                     limit, kind, "Pinned LAMMPS analytic assertion")


def get_pfc_checks(family, case, run, dt, rows):
    checks = []
    rebounds = {}
    for row in rows:
        if row["case"] != case or row["resolution"] != run:
            continue
        if abs(number(row["time_step_s"]) - dt) > dt*1e-12:
            raise ValueError(f"{case}/{run}: disagreement with the PFC audit time step")
        body = row["ball_id"]
        beta = number(row["beta"])
        expected = number(row["reference_restitution"])
        actual = number(row["measured_restitution"])
        time = number(row["first_apex_time_s"]) if row["first_apex_time_s"] else None
        height = number(row["first_apex_z_m"]) if row["first_apex_z_m"] else None
        rebounds[body] = (beta, expected, actual, time, height)
        result = metric(family, case, run, dt, time, "first_rebound_restitution", f"{body} (β={beta:g})",
                        actual, expected, number(row["absolute_tolerance"]), "absolute",
                        "PFC 7.0 public analytical target", strict=True)
        if result["outcome"] != ("PASS" if row["restitution_passed"].lower() == "true" else "FAIL"):
            raise ValueError(f"{case}/{run}/{body}: inconsistent PFC restitution acceptance")
        checks.append(result)
        if row["equilibrium_passed"]:
            for quantity, unit, field, kind, limit in (
                ("max_late_height_error", "m", "max_late_height_error_m", "absolute", 1e-9),
                ("max_late_relative_force_error", "", "max_late_relative_force_error", "relative", 1e-6),
                ("max_late_speed", "m/s", "max_late_speed_m_s", "absolute", 1e-8),
            ):
                error = number(row[field])
                checks.append(dict(zip(METRIC_COLUMNS, (
                    family, case, run, dt, None, quantity, f"{body} (β={beta:g})", unit, None, None,
                    kind, error, limit, "<", "PASS" if error < limit else "FAIL",
                    "Supplemental PFC settling (0.8-1.0 s)"
                ))))
    return checks, rebounds


def case_settings(case_id, report):
    """Retain the primary settings table from the supplied benchmark definition."""
    section = report.partition("## 1. Benchmark definition")[2].partition("## 2.")[0]
    settings = []
    table_started = False
    for line in section.splitlines():
        if not line.startswith("|"):
            if table_started:
                break
            continue
        table_started = True
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) >= 2 and cells[0] != "Quantity" and not cells[0].startswith(("-", ":")):
            settings.append((cells[0], cells[-1]))

    def first(predicates):
        return next((row for row in settings if any(term in row[0].lower() for term in predicates)), None)

    if case_id.startswith("pfc"):
        keys = ("radius", "floor; gravity", "normal stiffness", "normal pair stiffness", "damping ratio",
                "initial velocity")
        return [row for row in settings if any(key in row[0].lower() for key in keys)][:6]

    initial_states = [row for row in settings if ": initial state" in row[0].lower()]
    selected = initial_states[:2] or [first(("radius", "diameter", "sphere", "particle")),
                                     first(("initial translation", "initial velocity", "initial motion",
                                            "initial centers", "initial state"))]
    resistance = "rolling channel" if case_id.startswith("dem07") else "official twisting"
    selected += [first(("normal elastic law", "normal law", "normal / tangential", "normal model",
                        "contact law", "hooke stiffness", "stiffness / friction", "hertz coefficient",
                        "material constants", "external viscous drag", "sphere and wall materials")),
                 first((resistance, "damping convention", "explicit damping", "restitution;",
                        "restitution /", "restitution", "automatic normal damping", "damping and friction")),
                 first(("tangential", "sliding friction")) if case_id.startswith(("dem04", "dem05", "dem06")) else
                 first(("gravity", "fixed plane", "fixed wall", "wall boundary", "external forces"))]
    return list(dict.fromkeys(row for row in selected if row))


def publication_data(args):
    cases = []
    metrics = []
    observations = []
    pfc_audit = args.run / "pfcMetrics.csv"
    pfc_rows = list(read_csv(pfc_audit)) if pfc_audit.is_file() else []
    for family in ("LAMMPS", "PFC"):
        case_root = args.beta / "validation" / f"{family}Comparison" / "cases"
        for case in sorted(case_root.iterdir()):
            if not case.is_dir() or (args.case and case.name not in args.case):
                continue
            case_id = case.name
            report = (case / "REPORT.md").read_text(encoding="utf-8")
            cpp = (case / f"{case_id}.cpp").read_text(encoding="utf-8")
            urls = re.findall(r"https://[^\s)>\x60]+", report)
            titles = [line[2:] for line in report.splitlines() if line.startswith("# ")]
            title = re.sub(r"[:：] LAMMPS benchmark verification$", "", titles[0]) if titles else case_id
            reference = next((url for url in urls if "unittest/granular/tests/" in url), PFC_REFERENCE if family == "PFC" else "")
            dt_match = re.search(r'"LAMMPS",\s*"(PASS|FAIL)",\s*([0-9.eE+-]+),\s*(\d+),', cpp)
            base_dt = number(dt_match.group(2)) if dt_match else 1e-5
            expected_steps = int(dt_match.group(3)) if dt_match else 100000
            historical = dt_match.group(1) if dt_match else "PASS"
            traces, run_status, measured_rebounds = {}, {}, {}
            current_metrics = []
            reference_path, reference_points = None, []
            for run in RUNS:
                run_path = args.run / case_id / run
                limits = run_limits(run_path, expected_steps * (2 if run == "half" else 1))
                if limits is None:
                    run_status[run] = "MISSING"
                    continue
                measured_step, original_steps = limits
                dt = base_dt / (2 if run == "half" else 1)
                trace = Trajectory(run_path / "trajectory.csv")
                traces[run] = trace
                if family == "LAMMPS":
                    if reference_path is None:
                        reference_path, reference_points = checkpoints(case, next(iter(trace.bodies)))
                    observations.extend(align_points(family, case_id, run, dt, trace, reference_points, reference_path))
                if measured_step != original_steps:
                    run_status[run] = "INCOMPLETE"
                    continue
                if family == "PFC":
                    result, rebounds = get_pfc_checks(family, case_id, run, dt, pfc_rows)
                    measured_rebounds[run] = rebounds
                    if len(rebounds) != (16 if case_id.endswith("sweep") else 1):
                        run_status[run] = "INCOMPLETE"
                else:
                    result = list(get_checks(run_path, family, case_id, run, dt, original_steps, trace))
                current_metrics.extend(result)
                acceptance = [row for row in result if not row["basis"].startswith("Supplemental")]
                if run not in run_status:
                    run_status[run] = ("FAIL" if any(row["outcome"] == "FAIL" for row in acceptance) else
                                       "PASS" if acceptance else "NOT EVALUATED")
            metrics.extend(current_metrics)
            results = [row for row in current_metrics if not row["basis"].startswith("Supplemental")]
            meta = {"id": case_id, "family": family, "historical": historical, "run_status": run_status, "base_dt": base_dt,
                    "title": title, "reference": reference, "case_checks": len(results),
                    "duration": expected_steps * base_dt, "settings": case_settings(case_id, report),
                    "sphere_level_set": "addLSParticle(" in cpp}
            meta["worst"] = {run: max((row["error"]/row["tolerance"] for row in results if row["run"] == run and
                                        row["tolerance"] > 0), default=None) for run in RUNS}
            if traces:
                from plotProcesses import render_case
                meta["figure"] = render_case(case_id, family, base_dt, traces, reference_points, measured_rebounds,
                                             args.output / "figures")
            cases.append(meta)
            print(f"{case_id}: " + ", ".join(f"{run} {status}" for run, status in run_status.items()), flush=True)
    return cases, metrics, observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "beta", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--case", action="append", help="Generate only this case (repeatable).")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases, metrics, points = publication_data(args)
    write_csv(args.output / "error-tables.csv", METRIC_COLUMNS, metrics)
    write_csv(args.output / "checkpoint-differences.csv", POINT_COLUMNS, points)
    counts = {family: dict(Counter(status for case in cases if case["family"] == family
                                  for status in case["run_status"].values()))
              for family in ("LAMMPS", "PFC")}
    (args.output / "comparison-index.json").write_text(json.dumps({
        "cases": cases, "counts": counts, "run_count": sum(len(case["run_status"]) for case in cases),
        "metric_rows": len(metrics), "checkpoint_rows": len(points),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
