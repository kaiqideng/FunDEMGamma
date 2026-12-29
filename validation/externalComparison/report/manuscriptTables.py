"""Typeset paired benchmark measurements and criteria for the paper appendix."""

from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
import re


LAMMPS_OBSERVABLES = {
    "falling_speed": "Falling speed",
    "momentum_x": r"$p_x$",
    "normal_force": r"$F_n$",
    "overlap": "Overlap",
    "peak_energy": "Peak contact energy",
    "restitution": "Restitution",
    "stack_energy": "Stack mechanical energy",
    "translational_plus_contact_energy": "Translational + contact energy",
    "vx": r"$v_x$",
    "vy": r"$v_y$",
    "vz": r"$v_z$",
    "wy": r"$\omega_y$",
    "wz": r"$\omega_z$",
    "z": r"$z$",
}
LATEX_CHARS = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%",
    "&": r"\&", "#": r"\#", "_": r"\_", "$": r"\$", "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}
SETTLING_METRICS = (
    ("max_late_height_error", "Height error [m]"),
    ("max_late_relative_force_error", r"Force error [\%]"),
    ("max_late_speed", "Vertical speed [m/s]"),
)


def tex(text):
    return "".join(LATEX_CHARS.get(character, character) for character in text)


def number(value, digits=5):
    mantissa, separator, exponent = f"{float(value):.{digits}g}".partition("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}" if separator else mantissa


def numeric_cell(value, digits=5):
    return "$" + number(value, digits) + "$"


def error_magnitude(row, field="error"):
    return float(row[field]) * (100 if row["error_kind"] == "relative" else 1)


def criterion_cell(row):
    comparison = {"<": "<", "<=": r"\leq"}[row["criterion"]]
    units = r"\,\%" if row["error_kind"] == "relative" else ""
    return "$" + comparison + " " + number(error_magnitude(row, "tolerance")) + "$" + units


def error_cell(row, digits=4):
    units = r"\,\%" if row["error_kind"] == "relative" else ""
    magnitude = numeric_cell(error_magnitude(row), digits) + units
    if row["outcome"] == "FAIL":
        return rf"{{\boldmath {magnitude}}}\textsuperscript{{*}}"
    return magnitude


def paired_case_rows(cases, error_tables):
    """Match one nominal result to one half-step result for each reported criterion."""
    known_cases = {case["id"]: case for case in cases}
    rows_by_case = defaultdict(dict)
    with error_tables.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            case = known_cases[row["case"]]
            expected_step = {"nominal": case["base_dt"], "half": case["base_dt"] / 2}[row["run"]]
            if row["family"] != case["family"] or not isclose(float(row["dt_s"]), expected_step):
                raise ValueError(f"Case family or step size mismatch: {row}")
            key = (row["quantity"], row["target"], row["basis"])
            steps = rows_by_case[row["case"]].setdefault(key, {})
            if row["run"] in steps:
                raise ValueError(f"Duplicate benchmark row: {case['id']} {key} {row['run']}")
            steps[row["run"]] = row

    paired = {}
    for case in cases:
        case_id = case["id"]
        if case_id not in rows_by_case:
            raise ValueError(f"No error rows for {case_id}")
        paired[case_id] = []
        for key, steps in rows_by_case[case_id].items():
            if set(steps) != {"nominal", "half"}:
                raise ValueError(f"Unpaired benchmark row: {case_id} {key}")
            nominal, half = steps["nominal"], steps["half"]
            for field in ("unit", "error_kind", "criterion"):
                if nominal[field] != half[field]:
                    raise ValueError(f"Different {field} for {case_id} {key}")
            for field in ("expected", "tolerance"):
                if (nominal[field] != half[field] and
                        not (nominal[field] and half[field] and
                             isclose(float(nominal[field]), float(half[field]), rel_tol=1e-12))):
                    raise ValueError(f"Different {field} for {case_id} {key}")
            paired[case_id].append((nominal, half))
    return paired


def table_row(*cells):
    return " & ".join(cells) + r" \\"


def longtable(caption, label, alignment, header, rows, note, spacing="3.5pt"):
    return "\n".join([
        r"\begingroup",
        r"\small",
        rf"\setlength{{\tabcolsep}}{{{spacing}}}",
        r"\setlength{\LTcapwidth}{\linewidth}",
        r"\renewcommand{\arraystretch}{1.12}",
        rf"\begin{{longtable}}{{{alignment}}}",
        rf"\caption{{{caption}}}\label{{{label}}}\\",
        r"\toprule",
        *header,
        r"\midrule",
        r"\endfirsthead",
        r"\caption[]{" + caption + r" (continued)}\\",
        r"\toprule",
        *header,
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
        *rows,
        r"\end{longtable}",
        r"\noindent\textit{Note.} " + note + r"\par",
        r"\endgroup",
        "",
    ])


def group_title(text, column_count, add_space):
    title = rf"\multicolumn{{{column_count}}}{{@{{}}l}}{{{text}}} \\*"
    return [r"\addlinespace[3pt]", title] if add_space else [title]


def lammps_table(cases, paired):
    rows = []
    for case in cases:
        case_id = case["id"]
        rows_for_case = paired[case_id]
        analytic = rows_for_case[0][0]["basis"] == "Pinned LAMMPS analytic assertion"
        marker = r"\textsuperscript{$\dagger$}" if analytic else ""
        time_step = number(case["base_dt"])
        step_unit = " (reduced)" if case_id.endswith("-lj") else r"\,s"
        title = (rf"\textbf{{{tex(case['title'])}}}{marker}\quad "
                 rf"\texttt{{{tex(case_id)}}}\quad $\Delta t={time_step}${step_unit}")
        rows.extend(group_title(title, 6, bool(rows)))
        for nominal, half in rows_for_case:
            if not isclose(float(nominal["time_s"]), float(half["time_s"]), rel_tol=1e-8, abs_tol=1e-13):
                raise ValueError(f"Different evaluation times for {case_id} {nominal['quantity']}")
            observable = LAMMPS_OBSERVABLES[nominal["quantity"]]
            if nominal["unit"]:
                observable += " [" + tex(nominal["unit"]) + "]"
            rows.append(table_row(
                observable, tex(nominal["target"]), numeric_cell(nominal["time_s"]),
                error_cell(nominal), error_cell(half), criterion_cell(nominal),
            ))
    header = [
        table_row("Observable", "Body", "Time", r"Error at $\Delta t$",
                  r"Error at $\Delta t/2$", "Limit"),
    ]
    return longtable(
        "Paired checks for the LAMMPS granular benchmarks. Times are in seconds except for the planar case in reduced units.",
        "tab:appendix-lammps",
        r"@{}>{\raggedright\arraybackslash}p{.22\linewidth} l r r r r@{}",
        header, rows,
        r"Percent values are relative errors or limits. Absolute errors and limits use "
        r"the listed observable unit. Restitution is dimensionless. "
        r"$\dagger$ Pinned analytical assertion. "
        r"* Limit exceeded. Decisions use full numerical precision.",
        "5.5pt",
    )


def damping_ratio(row):
    match = re.fullmatch(r".+ \(β=([0-9.]+)\)", row["target"])
    if not match:
        raise ValueError(f"Invalid PFC damping ratio: {row['target']}")
    return numeric_cell(match[1])


def pfc_tables(cases, paired):
    restitution_rows = []
    settling_rows = []
    time_steps = {case["base_dt"] for case in cases}
    if len(time_steps) != 1:
        raise ValueError("The PFC tables require a common nominal step.")
    time_step = next(iter(time_steps))
    for case in cases:
        setup = "Sixteen-ball sweep" if case["id"].endswith("-sweep") else "Single-sphere drop"
        settling_by_ball = defaultdict(dict)
        for nominal, half in paired[case["id"]]:
            if nominal["quantity"] == "first_rebound_restitution":
                restitution_rows.append(table_row(
                    setup, damping_ratio(nominal), error_cell(nominal), error_cell(half),
                    criterion_cell(nominal),
                ))
            else:
                settling_by_ball[nominal["target"]][nominal["quantity"]] = (nominal, half)
        for metrics in settling_by_ball.values():
            pairs = [metrics[quantity] for quantity, _ in SETTLING_METRICS]
            settling_rows.append(table_row(
                setup, damping_ratio(pairs[0][0]), *(error_cell(row) for pair in pairs for row in pair),
            ))

    time_step_note = "The integration steps are " + numeric_cell(time_step) + r"\,s and " + numeric_cell(time_step/2) + r"\,s."
    restitution = longtable(
        "Absolute restitution errors for the PFC 7.0 linear-contact verification.",
        "tab:appendix-pfc-restitution", "@{}l r r r r@{}",
        [
            table_row("Setup", r"$\beta_n$", r"Error at $\Delta t$", r"Error at $\Delta t/2$",
                      "Limit"),
        ],
        restitution_rows,
        time_step_note + r" The restitution estimate is zero at $\beta_n=0.9$ and $1.0$ "
        r"because no airborne rebound was detected. Errors and limits are dimensionless. "
        r"Decisions use full numerical precision.",
        "5.5pt",
    )

    settling_pairs = [pair for case in cases for pair in paired[case["id"]]
                      if pair[0]["quantity"] != "first_rebound_restitution"]
    limits = []
    for quantity, _ in SETTLING_METRICS:
        common_limits = {criterion_cell(nominal) for nominal, _ in settling_pairs
                         if nominal["quantity"] == quantity}
        if len(common_limits) != 1:
            raise ValueError(f"Expected one PFC settling limit for {quantity}")
        limits.append(common_limits.pop())
    # Keep the short settling table and its common limits together when near a page break.
    settling = r"\par\ifdim\dimexpr\pagegoal-\pagetotal\relax<15\baselineskip\newpage\fi" + "\n"
    settling += longtable(
        "Supplemental PFC settling checks over the sampled interval 0.8--1.0 s.",
        "tab:appendix-pfc-settling", "@{}l r rr rr rr@{}",
        [
            table_row("", "", *(rf"\multicolumn{{2}}{{c}}{{{title}}}" for _, title in SETTLING_METRICS)),
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
            table_row("Setup", r"$\beta_n$", *([r"$\Delta t$", r"$\Delta t/2$"] * 3)),
        ],
        settling_rows,
        rf"Columns show sample maxima. The respective limits are {limits[0]}\,m, {limits[1]}, and "
        rf"{limits[2]}\,m/s. " + time_step_note,
    )
    return restitution, settling


def write_appendix_tables(comparison_index: Path, error_tables: Path, output: Path) -> None:
    """Write the paired LAMMPS, PFC restitution and PFC settling longtables."""
    cases = json.loads(comparison_index.read_text(encoding="utf-8"))["cases"]
    by_family = {family: [case for case in cases if case["family"] == family]
                 for family in ("LAMMPS", "PFC")}
    paired = paired_case_rows(cases, error_tables)
    lammps = lammps_table(by_family["LAMMPS"], paired)
    restitution, settling = pfc_tables(by_family["PFC"], paired)
    output.write_text("\n".join((lammps, restitution, settling)), encoding="utf-8")
