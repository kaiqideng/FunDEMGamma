"""Cross-check VTKHDF axial gaps and plot three capillaryJet runs. Requires NumPy, h5py and Pillow."""

import argparse
import csv
import math
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont


R = 1.0e-3
TAU = math.sqrt(1000 * R**3 / 0.072)
INK = "#182d42"
MUTED = "#4c6278"
COLORS = ["#075b8b", "#bd4c14", "#707b88", "#137356"]
LABELS = ["9R", "5R", "9R, off", "9R, finer"]


def load(directory, wavelength, resolution):
    """Recompute gaps from raw positions for all saved frames, including stationary controls."""
    table = np.atleast_1d(np.genfromtxt(directory / "trace.csv", delimiter=",", names=True))
    saved = []
    for path in sorted((directory / "output" / "animation" / "fluid").glob("frame_step_*.vtkhdf")):
        with h5py.File(path, "r") as file:
            data = file["VTKHDF"]
            x = np.sort(data["Points"][:, 0]) / R
            time = float(data["FieldData/sph_position_time"][0]) / TAU
        if not np.isfinite(x).all() or len(x) != table["particles"][0]:
            raise ValueError(f"Invalid particle data in {path}")
        gaps = np.diff(x) * resolution
        midpoints = 0.5 * (x[1:] + x[:-1])
        central = np.abs(midpoints) < wavelength / 4
        gap = float(np.max(gaps[central], initial=0))
        i = np.argmin(abs(table["t_over_tau"] - time))
        if abs(table["t_over_tau"][i] - time) > 1e-8 or abs(gap - table["gap_over_dx"][i]) > 1e-5:
            raise ValueError(f"VTKHDF and trace.csv disagree at {path}")
        # A center-only diagnostic can miss separation after the short wave reverses phase.
        # Split by axial projections, without assuming that each group is a single connected drop.
        breaks = np.flatnonzero(gaps > 2.6)
        groups = np.split(x, breaks + 1)
        saved.append((path, time, gap, np.max(gaps), midpoints[breaks], groups))
    if not saved:
        raise ValueError(f"No VTKHDF frames in {directory}")
    return table, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("long", "short", "off", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--resolution", type=int, default=4, help="R / dx, same for all three runs")
    parser.add_argument("--refined-long", type=Path, help="Additional run of the 9R case")
    parser.add_argument("--refined-resolution", type=int, default=5)
    args = parser.parse_args()
    runs = [load(d, w, args.resolution) for d, w in zip([args.long, args.short, args.off], [9, 5, 9])]
    resolutions = [args.resolution] * 3
    if args.refined_long:
        runs.append(load(args.refined_long, 9, args.refined_resolution))
        resolutions.append(args.refined_resolution)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "frame_checks.csv").open("w", newline="") as stream, \
            (args.out / "axial_groups.csv").open("w", newline="") as group_stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "frame", "t_over_tau", "center_gap_over_dx", "largest_gap_over_dx",
                         "all_gaps_over_2h", "gap_midpoints_over_R"])
        group_writer = csv.writer(group_stream)
        group_writer.writerow(["case", "frame", "t_over_tau", "group", "particles", "mean_x_over_R",
                               "equivalent_radius_over_R"])
        for name, (_, frames), resolution in zip(["long", "short", "off", "refined_long"], runs, resolutions):
            for path, t, gap, widest, centers, groups in frames:
                writer.writerow([name, path.name, t, gap, widest, len(centers), " ".join(map(str, centers))])
                for i, group in enumerate(groups):
                    radius = (3 * len(group) / (4 * math.pi)) ** (1 / 3) / resolution
                    group_writer.writerow([name, path.name, t, i, len(group), group.mean(), radius])

    extra = 132 if args.refined_long else 0
    image = Image.new("RGB", (1680, 1340 + extra), "white")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=22, color=INK, bold=False, anchor="lm"):
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size)
        draw.text((x, y), text, fill=color, anchor=anchor, font=font)

    label(50, 54, "Rayleigh-Plateau instability of a finite jet", 40, bold=True)
    refined = f" (finer {args.refined_resolution})" if args.refined_long else ""
    label(50, 108, f"3-D particle positions projected onto x-y   /   R = 1 mm   /   R/dx = {args.resolution}{refined}"
                   f"   /   capillary time = {TAU * 1000:.3f} ms", 23, MUTED)
    label(55, 162, "Wavelength", 20, MUTED)
    # Use exactly the same spatial scale in both directions. Plot all points without filling empty gaps.
    scale = 28
    x0 = 910
    for x in range(-24, 25, 6):
        label(x0 + scale * x, 162, f"{x}R", 19, MUTED, anchor="mm")
        draw.line((x0 + scale * x, 182, x0 + scale * x, 841 + extra), fill="#d9e1e7")
    long_frames = runs[0][1]
    views = [(0, long_frames[0]), (0, long_frames[len(long_frames) // 2])]
    for i in ([0, 3, 1, 2] if args.refined_long else [0, 1, 2]):
        views.append((i, runs[i][1][-1]))
    for j, (index, (path, t, *_)) in enumerate(views):
        y0 = 248 + 132 * j
        label(55, y0 - 19, LABELS[index], 24, COLORS[index], True)
        label(55, y0 + 18, f"t / tc = {t:.2f}", 19, MUTED)
        with h5py.File(path, "r") as file:
            points = file["VTKHDF/Points"][:] / R
        radius = 0.42 * scale / resolutions[index]
        for x, y, _ in points:
            u, v = x0 + x * scale, y0 - y * scale
            draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=COLORS[index])
    draw.line((50, 861 + extra, 1630, 861 + extra), fill="#ced8e2", width=2)
    base = 1190 + extra
    end = max(table["t_over_tau"][-1] for table, _ in runs)
    for panel, (key, title) in enumerate([("mode", "Signed central mode"), ("gap_over_dx", "Largest axial gap / dx")]):
        x0 = 115 + 820 * panel
        x1 = x0 + 666
        label(x0, 905 + extra, title, 26, bold=True)
        low = min(0, math.floor(min(min(table[key]) for table, _ in runs) * 5) / 5)
        if panel:
            high = math.ceil(max(row[3] for _, frames in runs for row in frames))
        else:
            high = math.ceil(max(max(table[key]) for table, _ in runs) * 5) / 5
        high = max(high, 3 if panel else 0.4)
        for value in np.linspace(low, high, 5):
            y = base - 228 * (value - low) / (high - low)
            label(x0 - 15, y, f"{value:.2f}", 19, MUTED, anchor="rm")
            draw.line((x0, y, x1, y), fill="#d9e1e7", width=2)
        for value in np.linspace(0, end, 6):
            x = x0 + (x1 - x0) * value / end
            label(x, base + 25, f"{value:.1f}", 19, MUTED, anchor="mm")
        label(x1, base + 62, "t / tc", 20, MUTED, anchor="rm")
        for (table, frames), color in reversed(list(zip(runs, COLORS))):
            data = ((r[1], r[3]) for r in frames) if panel else zip(table["t_over_tau"], table[key])
            series = [(x0 + (x1 - x0) * t / end, base - 228 * (v - low) / (high - low))
                      for t, v in data]
            draw.line(series, fill=color, width=4)
        if panel:
            y = base - 228 * (2.6 - low) / (high - low)
            for x in range(x0, x1, 18):
                draw.line((x, y, x + 10, y), fill=INK, width=2)
    for i, (text, color) in enumerate(zip(LABELS[:len(runs)], COLORS)):
        x = 115 + 195 * i
        draw.line((x, base + 100, x + 35, base + 100), fill=color, width=5)
        label(x + 48, base + 100, text, 21, color, True)
    label(935, base + 100, "Dashed line marks 2h = 2.6 dx", 21, MUTED)
    image.save(args.out / "jet.png")


if __name__ == "__main__":
    main()
