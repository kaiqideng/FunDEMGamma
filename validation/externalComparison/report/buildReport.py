#!/usr/bin/env python3
"""Create a concise technical PDF from the FunDEMGamma comparison tables and figure index."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from html import escape
import io
import json
from pathlib import Path
import re

from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#17242C")
MUTED = colors.HexColor("#475761")
RULE = colors.HexColor("#CAD3D9")
FAIL = "#9A3023"
PASS = "#1D624E"
WIDTH = 180 * mm
PFC_URL = ("https://docs.itascacg.com/pfc700/pfc/docproject/source/manual/examples/"
           "verification/linear_contact_model/cmlinear_restitution.html")


def load_fonts(directory):
    candidates = (
        (directory, "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
        (directory, "georgia.ttf", "georgiab.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu"), "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
        (Path("C:/Windows/Fonts"), "georgia.ttf", "georgiab.ttf"),
    )
    for root, regular, bold in candidates:
        if root is not None and (root / regular).is_file() and (root / bold).is_file():
            pdfmetrics.registerFont(TTFont("ReportSerif", str(root / regular)))
            pdfmetrics.registerFont(TTFont("ReportSerifBold", str(root / bold)))
            pdfmetrics.registerFontFamily("ReportSerif", normal="ReportSerif", bold="ReportSerifBold")
            return
    raise RuntimeError("Use --fonts with a directory containing DejaVu Serif or Georgia TrueType files.")


def table(data, widths, compact_rows=False, header_rows=1, spans=()):
    """Use three ruling lines with an optional grouped header."""
    rendered = Table(data, colWidths=[WIDTH * width for width in widths], repeatRows=header_rows, hAlign="LEFT")
    padding = 1.2 if compact_rows else 2.8
    styles = [
        ("LINEABOVE", (0, 0), (-1, 0), .75, INK),
        ("LINEBELOW", (0, header_rows-1), (-1, header_rows-1), .4, INK),
        ("LINEBELOW", (0, -1), (-1, -1), .75, INK),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
    ]
    styles.extend(("SPAN", start, end) for start, end in spans)
    rendered.setStyle(TableStyle(styles))
    return rendered


def project_name(text):
    return re.sub(r"\bGamma\b", "FunDEMGamma", text, flags=re.IGNORECASE)


def frame(canvas, doc):
    page_width, page_height = A4
    edge = 15*mm
    canvas.saveState()
    canvas.setFillColor(MUTED)
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(.55)
    canvas.setFont("ReportSerif", 8.5)
    canvas.drawString(edge, page_height-12*mm, "FunDEMGamma  /  Solver verification")
    canvas.drawRightString(page_width-edge, page_height-12*mm, "LAMMPS and PFC targets")
    canvas.line(edge, page_height-14*mm, page_width-edge, page_height-14*mm)
    canvas.line(edge, 14*mm, page_width-edge, 14*mm)
    canvas.drawString(edge, 10*mm, "Benchmark comparison  /  5 December 2026")
    canvas.drawRightString(page_width-edge, 10*mm, str(doc.page))
    canvas.restoreState()


def compact(value):
    return f"{float(value):.5g}" if value not in ("", None) else "n/a"


def make_atlas(directory, cases):
    cases = [case for case in cases if case.get("figure")]
    if not cases:
        return
    buffer = io.BytesIO()
    cover = Canvas(buffer, pagesize=A4, invariant=1)
    frame_label = "FunDEMGamma  /  Process figures"
    captions = ParagraphStyle("atlas-caption", fontName="ReportSerif", fontSize=9.3,
                              leading=13, textColor=MUTED)
    placements = []
    for offset in range(0, len(cases), 2):
        cover.setFillColor(MUTED)
        cover.setFont("ReportSerif", 8.5)
        cover.drawString(15*mm, 285*mm, frame_label)
        cover.drawRightString(195*mm, 285*mm, "CPU nominal and half step")
        cover.setStrokeColor(RULE)
        cover.setLineWidth(.55)
        cover.line(15*mm, 283*mm, 195*mm, 283*mm)
        cover.line(15*mm, 14*mm, 195*mm, 14*mm)
        cover.drawRightString(195*mm, 10*mm, str(offset//2+1))
        for position, case in enumerate(cases[offset:offset+2]):
            figure = case["figure"]
            top = (273 - 128*position)*mm
            cover.bookmarkPage(case["id"])
            cover.addOutlineEntry(case["id"], case["id"], 0)
            cover.setFillColor(INK)
            cover.setFont("ReportSerifBold", 13)
            cover.drawString(15*mm, top, case["id"])
            cover.setFillColor(MUTED)
            cover.setFont("ReportSerif", 9)
            cover.drawRightString(195*mm, top, case["family"])
            figure_base = top-92*mm
            placements.append((offset//2, (directory/figure["pdf"]), figure_base))
            paragraph = Paragraph(escape(project_name(figure["caption"])), captions)
            _, height = paragraph.wrap(WIDTH, 22*mm)
            paragraph.drawOn(cover, 15*mm, figure_base - 4*mm - height)
        cover.showPage()
    cover.save()
    buffer.seek(0)
    writer = PdfWriter(clone_from=buffer)
    writer.add_metadata({"/Title": "FunDEMGamma benchmark process figures", "/Author": "FunDEMGamma"})
    for page_number, path, bottom in placements:
        figure = PdfReader(path).pages[0]
        factor = WIDTH / float(figure.mediabox.width)
        writer.pages[page_number].merge_transformed_page(
            figure, Transformation().scale(factor).translate(15*mm, bottom))
    path = directory/"FunDEMGamma-process-figures.pdf"
    writer.write(path)
    print(path)


class VectorFigure(Flowable):
    """Reserves chart space in Platypus and records the position for vector embedding."""

    def __init__(self, path, placements):
        super().__init__()
        self.page = PdfReader(path).pages[0]
        self.width = 162 * mm
        self.hAlign = "CENTER"
        self.scale = self.width / float(self.page.mediabox.width)
        self.height = float(self.page.mediabox.height) * self.scale
        self.placements = placements

    def draw(self):
        x, y = self.canv.absolutePosition(0, 0)
        self.placements.append((self.canv.getPageNumber() - 1, self.page, self.scale, x, y))


def clean_markup(value):
    """Converts the small amount of source-table Markdown to printable plain text."""
    value = re.sub(r"\$\\beta_n=([0-9.]+)\$", r"β = \1", value)
    value = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", value)
    return project_name(value).replace(chr(96), "").replace("**", "").replace("$", "")


QUANTITIES = {
    "first_rebound_restitution": "First-rebound restitution",
    "falling_speed": "Falling speed",
    "restitution": "Restitution",
    "momentum_x": "x momentum",
    "peak_energy": "Peak contact energy",
    "stack_energy": "Stack mechanical energy",
    "translational_plus_contact_energy": "Translational and contact energy",
    "normal_force": "Normal force",
    "overlap": "Overlap",
    "vx": "Velocity v<sub>x</sub>",
    "vy": "Velocity v<sub>y</sub>",
    "vz": "Velocity v<sub>z</sub>",
    "wy": "Spin ω<sub>y</sub>",
    "wz": "Spin ω<sub>z</sub>",
    "z": "Position z",
    "max_late_height_error": "Center height (m)",
    "max_late_relative_force_error": "Normal force (%)",
    "max_late_speed": "Vertical speed (m/s)",
}


def case_number(value, significant_digits=5):
    if value in ("", None):
        return "n/a"
    sample = float(value)
    if 0 < abs(sample) < .01:
        base, exponent = f"{sample:.3e}".split("e")
        return f"{base}e{int(exponent)}"
    return f"{sample:.{significant_digits}g}"


def error_number(value, kind):
    if value in ("", None):
        return "n/a"
    return case_number(float(value)*100) + "%" if kind == "relative" else case_number(value)


def build_case_reports(directory, cases, metrics, styles):
    by_case = defaultdict(list)
    for row in metrics:
        by_case[row["case"]].append(row)

    def para(text, style="body"):
        return Paragraph(text, styles["case_" + style])

    def cell(text, right=False):
        return para(text, "number" if right else "cell")

    def centered(text):
        return para(text, "center")

    def status_text(status):
        tint = {"PASS": PASS, "FAIL": FAIL}.get(status, "#475761")
        return f'<font color="{tint}"><b>{escape(status)}</b></font>'

    def hyperlink(label, reference):
        return (f'<link href="{escape(reference, quote=True)}" color="#07567E">{escape(label)}</link>'
                if reference else escape(label))

    output = directory/"case-reports"
    output.mkdir(exist_ok=True)
    for case in cases:
        identifier = case["id"]
        placements = []
        pfc = case["family"] == "PFC"
        acceptance = {}
        supplementary = defaultdict(list)
        for row in by_case[identifier]:
            if row["basis"].startswith("Supplemental"):
                supplementary[row["quantity"]].append(row)
            else:
                key = (row["quantity"], row["target"], row["expected"], row["tolerance"],
                       row["error_kind"], row["criterion"])
                acceptance.setdefault(key, {})[row["run"]] = row

        title = clean_markup(case["title"]).replace(" at damping ratio ", ", ")
        content = [para(escape(title), "title"),
                   para(f"{escape(identifier)}  /  {case['family']} verification", "subtitle")]
        duration = compact(case.get("duration"))
        time_step = float(case["base_dt"])
        content.append(para(
            f"<b>CPU nominal {status_text(case['run_status']['nominal'])}</b> &nbsp;&nbsp; "
            f"<b>CPU half step {status_text(case['run_status']['half'])}</b>"))
        content.append(para("Methods", "heading"))
        method = (f"FunDEMGamma ran on the CPU at Δt = {compact(time_step)} s and "
                  f"Δt/2 = {compact(time_step/2)} s to t = {duration} s. ")
        if case.get("sphere_level_set"):
            method += "The sphere and level-set contact point bisects the normal overlap, giving arm R − δ/2. "
        if pfc:
            method += ("The PFC 7.0 Md=0 analytical relation provides the restitution target. "
                       "FunDEMGamma estimates restitution from the first rebound apex in the 0.1 ms samples.")
        else:
            method += "Checks use the time and observable prescribed by the pinned LAMMPS benchmark."
        content.append(para(method))

        if case.get("settings"):
            parameters = [[cell("<b>Benchmark setting</b>"), cell("<b>Value</b>")]]
            parameters += [[cell(escape(clean_markup(label))), cell(escape(clean_markup(value)))]
                           for label, value in case["settings"]]
            content += [para("<b>Table 1.</b> Benchmark input settings", "table_caption"),
                        table(parameters, (.28, .72), compact_rows=True), Spacer(1, 3)]

        content.append(para("Measured response", "heading"))
        if case.get("figure"):
            figure = case["figure"]
            content.extend([VectorFigure(directory/figure["pdf"], placements),
                            para(f"<b>Figure 1.</b> {escape(project_name(figure['caption']))}", "caption")])

        if len(acceptance) > 4:
            content.append(PageBreak())
        content.append(para("Acceptance checks", "heading"))
        if acceptance:
            rows = [[cell("<b>Observable</b>"), cell("<b>Target</b>", True), cell("<b>Error limit</b>", True),
                     centered("<b>Original step, Δt</b>"), "", centered("<b>Half step, Δt/2</b>"), ""],
                    ["", "", "", cell("<b>Value</b>", True), cell("<b>Error</b>", True),
                     cell("<b>Value</b>", True), cell("<b>Error</b>", True)]]
            spans = [((column, 0), (column, 1)) for column in range(3)]
            spans += [((3, 0), (4, 0)), ((5, 0), (6, 0))]
            for key, by_run in acceptance.items():
                quantity, target, expected, limit, kind, criterion = key
                result = next(iter(by_run.values()))
                label = QUANTITIES.get(quantity, escape(quantity.replace("_", " ")))
                if pfc:
                    label = escape(target)
                else:
                    unit = escape(result["unit"])
                    label += (f" ({unit})" if unit else "")
                    label += f"<br/>{escape(target)} · {compact(result['time_s'])} s"
                measure = [cell(label), cell(case_number(expected), True),
                           cell(("≤" if criterion == "<=" else "&lt;") + "&nbsp;" + error_number(limit, kind), True)]
                for run in ("nominal", "half"):
                    if row := by_run.get(run):
                        error = error_number(row["error"], kind)
                        tint = FAIL if row["outcome"] == "FAIL" else "#17242C"
                        measure.extend((cell(case_number(row["actual"], 7), True),
                                        cell(f'<font color="{tint}">{error}</font>', True)))
                    else:
                        measure.extend((cell("n/a", True), cell("n/a", True)))
                rows.append(measure)
            table_number = 2 if case.get("settings") else 1
            label = ("First-rebound restitution by damping ratio" if pfc else "Prescribed benchmark checks")
            note = ("Errors are absolute coefficient differences." if pfc else
                    "Relative errors are percentages. Absolute errors use the stated observable unit.")
            if pfc and any(float(row["actual"]) == 0 for group in acceptance.values() for row in group.values()):
                note += " A case with no airborne rebound gives zero."
            note += " Decisions use full-precision values."
            content += [para(f"<b>Table {table_number}.</b> {label}", "table_caption"),
                        table(rows, (.268,.105,.123,.126,.118,.142,.118), compact_rows=True,
                              header_rows=2, spans=spans),
                        para(note, "caption")]
            if len(acceptance) > 1:
                rows_flat = [row for group in acceptance.values() for row in group.values()]
                bounded = [row for row in rows_flat if float(row["tolerance"]) > 0]
                passing = sum(row["outcome"] == "PASS" for row in rows_flat)
                discussion = f"{passing} of {len(rows_flat)} individual checks satisfy the stated criteria. "
                if bounded:
                    largest = max(bounded, key=lambda row: float(row["error"])/float(row["tolerance"]))
                    normalized = float(largest["error"])/float(largest["tolerance"])
                    discussion += f"The largest error is {normalized:.3g} times its limit."
                content.append(para(discussion))
        else:
            content.append(para("The available trace supplies process observations. No quantitative acceptance decision is available."))

        if supplementary:
            given = [[cell("<b>Observable</b>"), cell("<b>Error limit</b>", True),
                      cell("<b>Original Δt</b>", True), cell("<b>Half Δt/2</b>", True)]]
            for quantity, readings in supplementary.items():
                kind = readings[0]["error_kind"]
                given.append([
                    cell(QUANTITIES[quantity]), cell("&lt; " + error_number(readings[0]["tolerance"], kind), True),
                    *[cell(error_number(max((float(row["error"]) for row in readings if row["run"] == run),
                                            default=None), kind), True) for run in ("nominal", "half")],
                ])
            table_number = 2 + bool(case.get("settings")) if acceptance else 1 + bool(case.get("settings"))
            content += [para(f"<b>Table {table_number}.</b> Largest supplemental settling errors", "table_caption"),
                        table(given, (.43,.16,.205,.205), compact_rows=True),
                        para("Maxima over 0.8–1.0 s. Normal force error is relative.", "caption")]

        source = "Itasca PFC 7.0 example and analytical relation" if pfc else "Pinned LAMMPS benchmark input"
        evidence = "[1] " + hyperlink(source, case["reference"])
        if not pfc and "/blob/" in case["reference"]:
            pin = case["reference"].split("/blob/",1)[1].split("/",1)[0]
            evidence += " &nbsp; [2] " + hyperlink(
                "Analytical checker",
                f"https://github.com/lammps/lammps/blob/{pin}/unittest/granular/test_analytic_models.cpp")
        content.append(para(f"<b>References.</b> {evidence}.", "caption"))

        buffer = io.BytesIO()
        document = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=15*mm-6, rightMargin=15*mm-6,
                                     topMargin=19*mm, bottomMargin=18*mm,
                                     title=title, author="FunDEMGamma")
        document.build(content, onFirstPage=frame, onLaterPages=frame)
        buffer.seek(0)
        writer = PdfWriter(clone_from=buffer)
        for page_number, figure, scale, x, y in placements:
            writer.pages[page_number].merge_transformed_page(
                figure, Transformation().scale(scale).translate(x, y))
        writer.write(output / f"{identifier}.pdf")
    print(f"{len(cases)} standalone case reports: {output}")


def make_report(directory, fonts):
    load_fonts(fonts)
    info = json.loads((directory/"comparison-index.json").read_text(encoding="utf-8"))
    with (directory/"error-tables.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    cases = info["cases"]
    styles = {
        "title": ParagraphStyle("title", fontName="ReportSerifBold", fontSize=21, leading=26,
                                textColor=INK, spaceAfter=8),
        "heading": ParagraphStyle("heading", fontName="ReportSerifBold", fontSize=12, leading=16,
                                  textColor=INK, spaceBefore=9, spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("body", fontName="ReportSerif", fontSize=10.15, leading=14,
                               textColor=INK, spaceAfter=7),
        "caption": ParagraphStyle("caption", fontName="ReportSerif", fontSize=9, leading=12,
                                  textColor=MUTED, spaceBefore=3, spaceAfter=6),
        "cell": ParagraphStyle("cell", fontName="ReportSerif", fontSize=9, leading=11, textColor=INK),
        "number": ParagraphStyle("number", fontName="ReportSerif", fontSize=9, leading=11,
                                 alignment=2, textColor=INK),
        "case_title": ParagraphStyle("case_title", fontName="ReportSerifBold", fontSize=19.5, leading=24,
                                     textColor=INK, spaceAfter=4),
        "case_subtitle": ParagraphStyle("case_subtitle", fontName="ReportSerif", fontSize=9.2, leading=12,
                                        textColor=MUTED, spaceAfter=8),
        "case_heading": ParagraphStyle("case_heading", fontName="ReportSerifBold", fontSize=12, leading=14,
                                       textColor=INK, spaceBefore=7, spaceAfter=4, keepWithNext=True),
        "case_body": ParagraphStyle("case_body", fontName="ReportSerif", fontSize=9.6, leading=12.3,
                                    textColor=INK, spaceAfter=6),
        "case_caption": ParagraphStyle("case_caption", fontName="ReportSerif", fontSize=8.5, leading=10.5,
                                       textColor=MUTED, spaceBefore=3, spaceAfter=5),
        "case_center": ParagraphStyle("case_center", fontName="ReportSerif", fontSize=8.45, leading=10,
                                      alignment=1, textColor=INK),
        "case_table_caption": ParagraphStyle("case_table_caption", fontName="ReportSerif", fontSize=8.5,
                                             leading=10.5, textColor=MUTED, spaceBefore=3, spaceAfter=3,
                                             keepWithNext=True),
        "case_cell": ParagraphStyle("case_cell", fontName="ReportSerif", fontSize=8.45, leading=10,
                                    textColor=INK),
        "case_number": ParagraphStyle("case_number", fontName="ReportSerif", fontSize=8.2, leading=10,
                                      alignment=2, textColor=INK),
    }

    def para(text, style="body"):
        return Paragraph(text, styles[style])

    def cell(text, right=False):
        return para(text, "number" if right else "cell")

    def linked(label, destination):
        return f'<link href="{escape(destination, quote=True)}" color="#07567E">{escape(label)}</link>'

    coverage = [[cell("<b>Reference</b>"), cell("<b>Cases</b>", True),
                 cell("<b>Original Δt</b>", True), cell("<b>Half Δt/2</b>", True)]]
    passed = 0
    for family in ("LAMMPS", "PFC"):
        members = [case for case in cases if case["family"] == family]
        if members:
            counts = [sum(case["run_status"][run] == "PASS" for case in members) for run in ("nominal", "half")]
            passed += sum(counts)
            coverage.append([cell(family), cell(str(len(members)), True),
                             *[cell(f"{count}/{len(members)}", True) for count in counts]])

    content = [
        para("FunDEMGamma external benchmark comparison", "title"),
        para("Methods", "heading"),
        para("FunDEMGamma ran the pinned configurations on the CPU at the original step Δt and half step Δt/2 "
             "for the same physical duration. Sphere and level-set contacts used the overlap midpoint. "
             "The reference data came from pinned LAMMPS inputs and analytical checks, and the public PFC 7.0 "
             "Md=0 restitution relation. PFC-case restitution used first-apex heights sampled every 0.1 ms."),
        para("Results", "heading"),
        para(f"<b>{passed}/{info['run_count']} runs</b> satisfied all of their acceptance checks."),
        para("<b>Table 1.</b> Passing runs by benchmark and time step", "caption"),
        table(coverage, (.37,.17,.23,.23)),
        para("Each entry gives passing runs over the number of cases at that step size.", "caption"),
    ]

    checks = [[cell("<b>Benchmark</b>"), cell("<b>Quantity</b>"), cell("<b>Error limit</b>", True),
               cell("<b>Original Δt<br/>error</b>", True), cell("<b>Half Δt/2<br/>error</b>", True)]]
    subjects = (("dem05-mindlin-slip", "Mindlin sliding"),
                ("dem05-slip-mu02", "Mindlin sliding, μ = 0.2"))
    for identifier, label in subjects:
        for quantity, name in (("vx", "Final velocity v<sub>x</sub>"), ("wy", "Final spin ω<sub>y</sub>")):
            by_run = {row["run"]: row for row in metrics if row["case"] == identifier and row["quantity"] == quantity}
            if by_run:
                chosen = next(iter(by_run.values()))
                limit = "≤" if chosen["criterion"] == "<=" else "&lt;"
                checks.append([cell(label), cell(name), cell(limit + " " + error_number(chosen["tolerance"], "relative"), True),
                               *[cell(error_number(by_run.get(run, {}).get("error"), "relative"), True)
                                 for run in ("nominal", "half")]])
    pfc_rebound = [row for row in metrics if row["quantity"] == "first_rebound_restitution"]
    if pfc_rebound:
        checks.append([cell("PFC Md=0"), cell("Worst restitution coefficient"),
                       cell("&lt; 0.01", True),
                       *[cell(error_number(max((float(row["error"]) for row in pfc_rebound if row["run"] == run),
                                              default=None), "absolute"), True) for run in ("nominal", "half")]])
    if len(checks) > 1:
        content += [para("<b>Table 2.</b> Selected endpoint errors", "caption"),
                    table(checks, (.26,.25,.15,.17,.17)),
                    para("Mindlin errors are relative percentages. PFC errors are absolute differences in "
                         "the dimensionless restitution coefficient.", "caption")]
    if pfc_rebound:
        accepted = sum(row["outcome"] == "PASS" for row in pfc_rebound)
        content.append(para(f"{accepted}/{len(pfc_rebound)} PFC restitution checks met the published limit."))
    content += [para("Evidence", "heading"),
                para("The case reports give the specified observables, limits, and original reference links. "
                     f"See the {linked('process figures', 'FunDEMGamma-process-figures.pdf')}, "
                     f"{linked('full error tables', 'error-tables.csv')}, "
                     f"{linked('aligned LAMMPS checkpoints', 'checkpoint-differences.csv')} "
                     f"and the {linked('Itasca verification example', PFC_URL)}.")]

    path = directory/"FunDEMGamma-benchmark-comparison.pdf"
    document = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15*mm-6, rightMargin=15*mm-6,
                                 topMargin=19*mm, bottomMargin=18*mm,
                                 title="FunDEMGamma external benchmark comparison", author="FunDEMGamma")
    document.build(content, onFirstPage=frame, onLaterPages=frame)
    print(path)
    build_case_reports(directory, cases, metrics, styles)
    make_atlas(directory, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication", type=Path)
    parser.add_argument("--fonts", type=Path)
    args = parser.parse_args()
    make_report(args.publication, args.fonts)
