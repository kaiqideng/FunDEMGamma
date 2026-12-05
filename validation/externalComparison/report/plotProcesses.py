"""Render measured process figures in vector PDF and 600 dpi PNG with Gnuplot."""
from __future__ import annotations

import binascii
import math
from pathlib import Path
import struct
import subprocess
import tempfile

WIDTH_MM = 180
HEIGHT_MM = 85
DPI = 600
FONT_FAMILY = "DejaVu Sans"
FONT_SIZE_PT = 9
BLUE = "#165782"
ORANGE = "#BB602F"
GREEN = "#217555"
PURPLE = "#69438C"
BLACK = "#20292D"
RUN_LABELS = {"nominal": "FunDEMGamma (Δt)", "half": "FunDEMGamma (Δt/2)"}
MEASUREMENTS = {
    **{field: (f"Position, {field} (mm)", 1000, f"{field} position") for field in "xyz"},
    **{f"v{field}": (f"Linear velocity, v_{field} (m s^{{-1}})", 1, f"{field} velocity") for field in "xyz"},
    **{f"w{field}": (f"Angular velocity, ω_{field} (rad s^{{-1}})", 1, f"angular velocity about {field}") for field in "xyz"},
    **{f"t{field}": (f"Torque, τ_{field} (µN·m)", 1e6, f"torque about {field}") for field in "xyz"},
    "fz": ("Wall-normal force, F_z (N)", 1, "wall-normal force"),
}



def quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def thin(samples, limit=3500):
    """Keep the chronological endpoints and extrema of each large sample bin."""
    if len(samples) <= limit:
        return samples
    stride = math.ceil(len(samples) / (limit // 2))
    selected = [samples[0]]
    for start in range(1, len(samples) - 1, stride):
        group = samples[start:min(start+stride, len(samples)-1)]
        low = min(group, key=lambda point: point[1])
        high = max(group, key=lambda point: point[1])
        selected.extend(sorted({low, high}))
    selected.append(samples[-1])
    return selected


def write_series(path, data):
    path.write_text("".join(f"{x:.17g}\t{y:.17g}\n" for x, y in thin(data)), encoding="utf-8")


def set_png_density(path):
    """Set the effective physical size in the PNG without modifying its pixels."""
    raw = path.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    result = bytearray(raw[:8])
    position = 8
    while position < len(raw):
        size = struct.unpack_from(">I", raw, position)[0]
        name = raw[position+4:position+8]
        chunk_end = position+12+size
        if name != b"pHYs":
            result.extend(raw[position:chunk_end])
        if name == b"IHDR":
            resolution = round(DPI / .0254)
            chunk = b"pHYs" + struct.pack(">IIB", resolution, resolution, 1)
            result.extend(struct.pack(">I", 9) + chunk + struct.pack(">I", binascii.crc32(chunk)))
        position = chunk_end
    path.write_bytes(result)


def time_units(end):
    if end < .001:
        return 1e6, "Time, t (µs)"
    if end < .25:
        return 1000, "Time, t (ms)"
    return 1, "Time, t (s)"


def choose_body(trace, refs):
    available = [body for body in trace.bodies if any(point.body == body for point in refs)]
    available = available or list(trace.bodies)
    return next((body for body in ("left", "sphere", "small", "lower") if body in available), available[0])


def active_component(trace, body, fields, by_field):
    """Select the saved component with the greatest full-history magnitude."""
    def amplitude(field):
        return max(max((abs(y) for _, y in trace.series(body, field)), default=0),
                   max((abs(point.value) for point in by_field.get(field, [])), default=0))
    candidates = [field for field in fields if field in by_field] or fields
    return max(candidates, key=amplitude)


def lammps_panels(case, traces, refs, dt):
    base = traces.get("nominal") or traces["half"]
    body = choose_body(base, refs)
    by_field = {}
    for point in refs:
        if point.body == body:
            by_field.setdefault(point.field, []).append(point)
    v = active_component(base, body, ["vx", "vy", "vz"], by_field)
    w = active_component(base, body, ["wx", "wy", "wz"], by_field)
    end = max(t for t, _ in base.series(body, v))
    if case.startswith(("dem07", "dem13")):
        fields = (w, f"t{w[-1]}")
    elif case.startswith(("dem04", "dem05", "dem06", "dem15")):
        fields = (v, w)
    else:
        x = v[-1] if v[-1] in by_field else active_component(base, body, ["x", "y", "z"], by_field)
        fields = (x, v)
    panels = []
    for field in fields:
        finish = .0008 if case.startswith("dem13") and field.startswith("t") else math.inf
        time_scale, x_label = time_units(min(end, finish))
        y_label, y_scale, _ = MEASUREMENTS[field]
        series = []
        for run, trace in traces.items():
            series.append((RUN_LABELS[run], "line",
                           BLUE if run == "nominal" else ORANGE, 1 if run == "nominal" else 2,
                           [(t*time_scale, value*y_scale) for t, value in trace.series(body, field) if t <= finish]))
        available = [point for point in by_field.get(field, []) if point.mapping == "identity" and point.time <= finish]
        if available:
            series.append(("LAMMPS saved states", "points", BLACK, 12,
                           sorted({(point.time*time_scale, point.value*y_scale) for point in available})))
        panels.append((x_label, y_label, series))
    caption = (f"FunDEMGamma CPU results for the {body} particle. Panel (a) shows {MEASUREMENTS[fields[0]][2]} "
               f"and panel (b) shows {MEASUREMENTS[fields[1]][2]}. "
               f"The nominal integration step is Δt = {dt:.6g} s.")
    if any(len(series) > len(traces) for _, _, series in panels):
        caption += " Diamonds indicate saved LAMMPS states."
    if case.startswith("dem13"):
        caption += " Panel (b) resolves the first 0.8 ms of the torque oscillation."
    if case == "dem10-stack":
        caption += " The source vertical y axis maps to FunDEMGamma z."
    return panels, caption


def pfc_panels(case, traces, rebounds, dt):
    if not case.endswith("sweep"):
        base = traces.get("nominal") or traces["half"]
        first_impact = next((t for t, height in base.series("sphere", "z") if height < .025), None)
        panels = []
        for field, label in (("z", "Center height (m)"), ("fz", MEASUREMENTS["fz"][0])):
            close_up = field == "fz" and first_impact is not None
            start, stop = (first_impact-.0015, first_impact+.018) if close_up else (0, math.inf)
            time_scale = 1000 if close_up else 1
            series = [
                (RUN_LABELS[run], "line",
                 BLUE if run == "nominal" else ORANGE, 1 if run == "nominal" else 2,
                 [(t*time_scale, value) for t, value in trace.series("sphere", field) if start <= t <= stop])
                for run, trace in traces.items()]
            panels.append(("Time, t (ms)" if close_up else "Time, t (s)", label, series))
        beta = .2 if case.endswith("beta02") else .6
        caption = (f"FunDEMGamma CPU response at β = {beta:g} and Md = 0. Panel (a) shows sphere-center height "
                   f"and panel (b) shows the wall-normal force around first impact. The nominal step is Δt = {dt:.6g} s. "
                   "The analytical PFC reference coefficient is reported in the tables.")
        return panels, caption

    base = traces.get("nominal") or traces["half"]
    plotted_variant = "Δt" if "nominal" in traces else "Δt/2"
    ids = (("ball-01", "0.0", BLUE), ("ball-08", "0.2", ORANGE),
           ("ball-12", "0.6", GREEN), ("ball-15", "0.9", PURPLE))
    histories = [(f"β = {beta}", "line", color, index,
                  base.series(body, "z")) for index, (body, beta, color) in enumerate(ids, 1)]
    analytic = [(value/400, math.exp(-math.pi*(value/400)/math.sqrt(1-(value/400)**2)))
                for value in range(400)] + [(1, 0)]
    series = [("PFC analytical curve", "line", BLACK, 3, analytic)]
    for run, values in rebounds.items():
        if values:
            series.append((RUN_LABELS[run], "points",
                           BLUE if run == "nominal" else ORANGE, 6 if run == "nominal" else 2,
                           [(beta, measured) for beta, _, measured, _, _ in values.values()]))
    return [("Time, t (s)", "Center height (m)", histories),
            ("Damping ratio, β", "First-rebound restitution, e", series)], (
        f"Panel (a) shows the FunDEMGamma CPU trajectories ({plotted_variant}) at four damping ratios. "
        "Panel (b) shows the first-rebound coefficients and the PFC 7.0 analytical curve. "
        f"The nominal integration step is Δt = {dt:.6g} s.")


def display_axis(values, padding):
    lower, upper = min(values), max(values)
    span = upper - lower
    if span == 0:
        span = max(abs(upper) * .05, 1)
    step = span / 5
    magnitude = 10.0 ** math.floor(math.log10(step))
    increment = magnitude * next(base for base in (1, 2, 2.5, 5, 10) if base * magnitude >= step)
    order = math.floor(math.log10(max(abs(lower), abs(upper), increment)))
    precision = max(4, int(order - math.floor(math.log10(increment)) + 2))
    return lower - padding * span, upper + padding * span, increment, f"%.{precision}g"


def mark_style(style, color, selector, point_scale):
    if style == "points":
        point_size = point_scale * (1.45 if selector in (6, 12) else 1.0)
        options = f"pointtype {selector} pointsize {point_size:.2f} linewidth 1.05"
    else:
        width = 1.45 if selector == 1 else 1.10
        options = f"dashtype {selector} linewidth {width:.2f}"
    return f"{options} linecolor rgb {quote(color)}"


def legend_commands(series, positions, font_size, point_scale):
    """Place the legend in figure coordinates, independent of axis widths."""
    commands = []
    font = quote(f"{FONT_FAMILY},{font_size * .91:.2f}")
    for index, ((name, (style, color, selector)), (x, y)) in enumerate(zip(series.items(), positions), 2):
        marker = mark_style(style, color, selector, point_scale)
        if style == "points":
            commands.append(f'set label {100 + index} "" at screen {x + .019:g},{y:g} front point {marker}')
        else:
            commands.append(f"set arrow {index} from screen {x:g},{y:g} to screen {x + .038:g},{y:g} nohead front {marker}")
        commands.append(f"set label {index} {quote(name)} at screen {x + .050:g},{y:g} left front font {font}")
    return commands


def gnuplot_body(panels, directory, font_size, point_scale, separate_legends):
    dash_scale = font_size / FONT_SIZE_PT
    body = [
        "set encoding utf8",
        "set datafile separator whitespace",
        "set multiplot",
        "unset key",
        "set border 3 linewidth 0.75 linecolor rgb '#30363C'",
        "set tics nomirror out scale 0.65,0.35",
        f"set tics font {quote(f'{FONT_FAMILY},{font_size * .92:.2f}')}",
        "set grid ytics back dashtype solid linewidth 0.40 linecolor rgb '#DDE1E5'",
        f"set dashtype 2 ({5.5 * dash_scale:g},{2.7 * dash_scale:g})",
        f"set dashtype 3 ({2.1 * dash_scale:g},{2.5 * dash_scale:g})",
        f"set dashtype 4 ({6.0 * dash_scale:g},{2.2 * dash_scale:g},{1.5 * dash_scale:g},{2.2 * dash_scale:g})",
    ]
    # Repeated time-step curves share one legend; sweep panels have different series.
    all_series = {name: (style, color, selector)
                  for _, _, series in panels for name, style, color, selector, _ in series}
    plot_top = .772 if separate_legends else .840
    for index, (x_label, y_label, series) in enumerate(panels):
        left, right = ((.140, .473), (.640, .977))[index]
        x_low, x_high, x_increment, x_format = display_axis(
            [x for _, _, _, _, samples in series for x, _ in samples], .024)
        y_low, y_high, y_increment, y_format = display_axis(
            [y for _, _, _, _, samples in series for _, y in samples], .075)
        body.extend((
            "unset label",
            "unset arrow",
            f"set lmargin at screen {left:g}",
            f"set rmargin at screen {right:g}",
            "set bmargin at screen .185",
            f"set tmargin at screen {plot_top:g}",
            f"set xlabel {quote(x_label)} offset 0,.05",
            f"set ylabel {quote(y_label)} offset .48,0",
            f"set label 1 {quote(f'({chr(97 + index)})')} at screen {left:g},{plot_top + .044:g} left front "
            f"font {quote(f'{FONT_FAMILY} Bold,{font_size:.2f}')}",
            f"set xrange [{x_low:.17g}:{x_high:.17g}]",
            f"set xtics {x_increment:.17g}",
            f"set format x {quote(x_format)}",
            f"set yrange [{y_low:.17g}:{y_high:.17g}]",
            f"set ytics {y_increment:.17g}",
            f"set format y {quote(y_format)}",
        ))
        if separate_legends:
            key_series = {name: (style, color, selector) for name, style, color, selector, _ in series}
            positions = (((.155, .951), (.319, .951), (.155, .906), (.319, .906)) if index == 0 else
                         ((.670, .951), (.670, .906), (.670, .861)))
            body.extend(legend_commands(key_series, positions, font_size, point_scale))
        elif index == 0:
            key_span = .245
            key_start = .552 - .5 * key_span * len(all_series)
            positions = [(key_start + i * key_span, .950) for i in range(len(all_series))]
            body.extend(legend_commands(all_series, positions, font_size, point_scale))

        entries = []
        for series_index, (_, style, color, selector, points) in enumerate(series):
            path = directory / f"panel-{index}-series-{series_index}.tsv"
            write_series(path, points)
            entries.append(f"{quote(path)} using 1:2 with {style} {mark_style(style, color, selector, point_scale)} notitle")
        body.append("plot " + ", \\\n     ".join(entries))
    return "\n".join(body + ["unset multiplot", "unset output", ""])


def render_case(case, family, dt, traces, refs, rebounds, output_root):
    if family == "PFC":
        panels, caption = pfc_panels(case, traces, rebounds, dt)
    else:
        panels, caption = lammps_panels(case, traces, refs, dt)
    destination = output_root / case
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fundemgamma-process-") as temporary:
        directory = Path(temporary)
        mm_to_pixel = DPI / 25.4
        for kind in ("pdf", "png"):
            path = destination / ("process." + kind)
            font_size = FONT_SIZE_PT if kind == "pdf" else FONT_SIZE_PT * DPI / 96
            if kind == "pdf":
                terminal = "pdfcairo"
                dimensions = f"size {WIDTH_MM / 10:g}cm,{HEIGHT_MM / 10:g}cm"
                scaling = "fontscale 0.75 linewidth 1.35 dashlength 2.6"
                point_scale = .40
            else:
                terminal = "pngcairo"
                dimensions = f"size {round(WIDTH_MM * mm_to_pixel)},{round(HEIGHT_MM * mm_to_pixel)}"
                scaling = f"linewidth {DPI / 96:g}"
                point_scale = 1.18
            config = (f"set terminal {terminal} enhanced {dimensions} {scaling} font "
                      f"{quote(f'{FONT_FAMILY},{font_size:.2f}')}\nset output {quote(path)}\n")
            script = directory / "plot.gp"
            script.write_text(
                config + gnuplot_body(panels, directory, font_size, point_scale, case.endswith("sweep")), encoding="utf-8")
            subprocess.run(["gnuplot", str(script)], check=True)
            if kind == "png":
                set_png_density(path)
    return {"pdf": f"figures/{case}/process.pdf", "png": f"figures/{case}/process.png", "caption": caption}
