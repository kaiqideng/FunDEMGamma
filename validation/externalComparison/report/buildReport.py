#!/usr/bin/env python3
"""Build one FunDEMGamma verification manuscript using the Elsevier LaTeX class."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from manuscriptTables import write_appendix_tables


MAIN_FIGURES = (
    "dem03-hertz-wall",
    "dem05-mindlin-slip",
    "pfc-linear-restitution-md0-sweep",
)


def latex_text(text):
    """Escape data text while preserving common scientific symbols."""
    escapes = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "β": r"$\beta$", "μ": r"$\mu$",
        "ω": r"$\omega$", "δ": r"$\delta$", "≤": r"$\leq$", "≥": r"$\geq$",
        "−": "-", "–": "--", "—": "---", "·": r"$\cdot$", "°": r"$^\circ$",
    }
    parts = re.split(r"(Δt\s*/\s*2|Δt)", str(text))
    return "".join(
        r"$\Delta t/2$" if part.startswith("Δt") and "/" in part else
        r"$\Delta t$" if part == "Δt" else
        "".join(escapes.get(char, char) for char in part)
        for part in parts
    )


def error_row(rows, case, run, quantity):
    """Return the unique matching metric for one physical observable."""
    matches = [row for row in rows if (row["case"], row["run"], row["quantity"]) == (case, run, quantity)]
    if len(matches) != 1:
        raise ValueError(f"Expected one metric for {case}, {run}, {quantity}.")
    return matches[0]


def number(value):
    """Typeset a tabulated value at four significant digits."""
    digits, marker, power = f"{value:.4g}".partition("e")
    return rf"\ensuremath{{{digits}\times 10^{{{int(power)}}}}}" if marker else digits


def write_headline_results(work, data, rows):
    """Derive the manuscript's run counts, summary metrics and principal table."""
    cases = data["cases"]
    primary = [row for row in rows if not row["basis"].startswith("Supplemental")]
    lammps = [row for row in primary if row["family"] == "LAMMPS"]
    pfc = [row for row in primary if row["family"] == "PFC" and row["case"].endswith("-sweep")]
    pfc_max = {
        run: max((row for row in pfc if row["run"] == run), key=lambda row: float(row["error"]))
        for run in ("nominal", "half")
    }
    worst_lammps = max(
        (row for row in lammps if row["run"] == "nominal" and float(row["tolerance"]) > 0),
        key=lambda row: float(row["error"]) / float(row["tolerance"]),
    )
    sensitivity_percent = 100 * max(
        abs(float(error_row(rows, case, "nominal", "vx")["error"]) -
            float(error_row(rows, case, "half", "vx")["error"]))
        for case in ("dem05-mindlin-slip", "dem05-slip-mu02")
    )
    pins = sorted({re.search(r"/blob/([0-9a-f]{40})/", case["reference"]).group(1)
                   for case in cases if case["family"] == "LAMMPS"})
    values = {
        "TotalCases": len(cases),
        "LammpsCases": sum(case["family"] == "LAMMPS" for case in cases),
        "PfcCases": sum(case["family"] == "PFC" for case in cases),
        "TotalRuns": data["run_count"],
        "PassingRuns": sum(status == "PASS" for case in cases for status in case["run_status"].values()),
        "PrimaryChecks": len(primary),
        "SettlingChecks": len(rows) - len(primary),
        "CheckpointCount": f"{data['checkpoint_rows']:,}",
        "PfcNominalMaximum": number(float(pfc_max["nominal"]["error"])),
        "PfcRefinedMaximum": number(float(pfc_max["half"]["error"])),
        "MindlinSensitivity": number(sensitivity_percent),
        "LammpsWorstRatio": number(float(worst_lammps["error"]) / float(worst_lammps["tolerance"])),
        "LammpsWorstCase": rf"\texttt{{{latex_text(worst_lammps['case'])}}}",
        "LammpsReference": " and ".join(
            rf"\href{{https://github.com/lammps/lammps/tree/{pin}/unittest/granular}}{{\texttt{{{pin[:12]}}}}}"
            for pin in pins),
    }
    (work / "run-values.tex").write_text(
        "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in values.items()),
        encoding="utf-8",
    )
    result = [
        r"\begin{table*}[t]\centering",
        r"\caption{Benchmark coverage and passed comparisons. Within each step column, the denominator is the number of configurations in the reference set.}",
        r"\label{tab:coverage}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule",
        r"Reference set & Configurations & Original step & Half step & Primary checks & Settling checks \\",
        r"\midrule",
    ]
    for family in ("LAMMPS", "PFC"):
        family_cases = [case for case in cases if case["family"] == family]
        passes = [sum(case["run_status"][run] == "PASS" for case in family_cases) for run in ("nominal", "half")]
        measured = sum(row["family"] == family for row in rows)
        main = sum(row["family"] == family for row in primary)
        result.append(f"{family} & {len(family_cases)} & {passes[0]}/{len(family_cases)} & "
                      f"{passes[1]}/{len(family_cases)} & {main} & {measured-main} " + r"\\")
    result.extend([
        r"\bottomrule\end{tabular*}\end{table*}",
        r"\begin{table*}[t]\centering",
        r"\caption{Selected relative errors and maximum absolute differences in the restitution coefficient. Each row uses its benchmark limit.}",
        r"\label{tab:principal}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule",
        r"Benchmark & Observable & Limit & Error at $\Delta t$ & Error at $\Delta t/2$ \\",
        r"\midrule",
    ])
    selected = (
        ("dem03-hertz-wall", "peak_energy", r"Elastic Hertz wall", r"Contact energy at the specified checkpoint"),
        ("dem05-mindlin-slip", "vx", r"Mindlin slip, $\mu=0.4$", r"Linear velocity $v_x$"),
        ("dem05-slip-mu02", "vx", r"Mindlin slip, $\mu=0.2$", r"Linear velocity $v_x$"),
        ("dem06-hookehistory-spin", "vx", r"Hooke-history spin", r"Linear velocity $v_x$"),
        ("dem07-hooke-rolling", "wy", r"Rolling resistance", r"Angular velocity $\omega_y$"),
        ("dem13-twist-sds", "wz", r"SDS torsion", r"Angular velocity $\omega_z$"),
    )
    comparators = {"<": "<", "<=": r"\leq"}
    for case, quantity, name, observable in selected:
        a, b = (error_row(rows, case, run, quantity) for run in ("nominal", "half"))
        if (a["criterion"], a["tolerance"], a["error_kind"]) != (b["criterion"], b["tolerance"], b["error_kind"]):
            raise ValueError(f"Inconsistent limits across steps for {case}.")
        operator = comparators[a["criterion"]]
        criterion = r"\(" + operator + r"\) " + number(100 * float(a["tolerance"])) + r"\%"
        result.append(rf"{name} & {observable} & {criterion} & "
                      rf"{number(100 * float(a['error']))}\% & {number(100 * float(b['error']))}\% \\")
    result.extend([
        (r"PFC linear-contact sweep & Absolute difference in $e$ & $<0.01$ & "
         rf"{values['PfcNominalMaximum']} & {values['PfcRefinedMaximum']} \\"),
        r"\bottomrule\end{tabular*}\end{table*}",
    ])
    (work / "main-tables.tex").write_text("\n".join(result) + "\n", encoding="utf-8")


def write_figures(publication, work, cases):
    """Stage every process figure once and prepare main and appendix captions."""
    (work / "figures").mkdir()
    primary = {}
    appendix = []
    for case in cases:
        name = case["id"]
        if not re.fullmatch(r"[a-z0-9-]+", name):
            raise ValueError(f"Invalid case identifier {name!r}.")
        figure = case["figure"]
        file = f"figures/{name}.pdf"
        shutil.copy2(publication / figure["pdf"], work / file)
        title = latex_text(case["title"])
        caption = latex_text(figure["caption"])
        caption = rf"\textbf{{{title}.}} {caption}"
        if name in MAIN_FIGURES:
            primary[name] = rf"\benchmarkfigure{{{file}}}{{{caption}}}{{fig:{name}}}"
        else:
            appendix.append("\n".join([
                r"\noindent\begin{minipage}{\textwidth}\centering",
                rf"\includegraphics[width=0.94\linewidth]{{{file}}}",
                rf"\appendixfigurecaption{{{caption}}}\label{{fig:{name}}}",
                r"\end{minipage}\par\medskip",
            ]))
    (work / "main-figures.tex").write_text(
        "\n".join(primary[name] for name in MAIN_FIGURES) + "\n", encoding="utf-8",
    )
    (work / "appendix-figures.tex").write_text("\n".join(appendix) + "\n", encoding="utf-8")


def main():
    """Typeset the verified benchmark data as one PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication", type=Path)
    parser.add_argument("--latex", help="Path to tectonic or pdflatex.")
    args = parser.parse_args()
    publication = args.publication.resolve()
    engine = args.latex or shutil.which("tectonic") or shutil.which("pdflatex")
    if not engine:
        parser.error("Install Tectonic, or TeX Live with elsarticle and the manuscript packages.")
    data = json.loads((publication / "comparison-index.json").read_text(encoding="utf-8"))
    error_table = publication / "error-tables.csv"
    with error_table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with TemporaryDirectory(prefix="fundemgamma-manuscript-") as temporary:
        work = Path(temporary)
        manuscript = work / "manuscript.tex"
        shutil.copy2(Path(__file__).with_name("manuscript.tex"), manuscript)
        write_headline_results(work, data, rows)
        write_appendix_tables(publication / "comparison-index.json", error_table, work / "appendix-tables.tex")
        write_figures(publication, work, data["cases"])
        if Path(engine).stem.lower() == "tectonic":
            command = [engine, "-X", "compile", "--keep-logs", manuscript.name]
            passes = 1
        else:
            command = [engine, "-halt-on-error", "-file-line-error", "-interaction=nonstopmode",
                       "-no-shell-escape", manuscript.name]
            passes = 3
        for _ in range(passes):
            result = subprocess.run(command, cwd=work, text=True, errors="replace",
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                print(result.stdout[-6000:])
                result.check_returncode()
        for line in manuscript.with_suffix(".log").read_text(encoding="utf-8", errors="replace").splitlines():
            if re.search(r"Overfull|undefined|Label\(s\) may have changed", line, re.I):
                print(line)
        output = publication / "FunDEMGamma-external-validation.pdf"
        shutil.copy2(manuscript.with_suffix(".pdf"), output)
    print(output)


if __name__ == "__main__":
    main()
