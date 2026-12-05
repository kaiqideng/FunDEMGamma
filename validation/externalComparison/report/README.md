# External benchmark presentation

This directory turns fresh FunDEMGamma validation CSVs into numerical tables and process figures for the LAMMPS and PFC cases. Generation reads measured data and the retained FunDEMBeta reference evidence.

Figures use labeled physical quantities and SI units, with vector PDFs for
publication and PNGs for preview. Report tables identify the reference value,
measurement, error type, and criterion. See the
[SI unit conventions](https://physics.nist.gov/cuu/Units/checklist.html) and
[figure and table guidance](https://www.elsevier.com/en-gb/subject/next/guide-for-authors).

## Generate the package

Run from the directory containing the FunDEMGamma and FunDEMBeta repositories. Supply the actual FunDEMGamma run root in place of RUN_ROOT. Each case directory must contain nominal and half subdirectories with trajectory.csv, contacts.csv, comparison.csv, and summary.txt. Gnuplot needs Cairo terminal support. The PDF builder needs ReportLab and pypdf. The default fonts are DejaVu Serif on Linux or Georgia on Windows.

~~~bash
python3 FunDEMGamma/validation/externalComparison/pfcMetrics.py RUN_ROOT
PYTHONDONTWRITEBYTECODE=1 python3 FunDEMGamma/validation/externalComparison/report/evaluateComparison.py \
  --run RUN_ROOT --beta FunDEMBeta --output RUN_ROOT/publication
python3 FunDEMGamma/validation/externalComparison/report/buildReport.py RUN_ROOT/publication
~~~

The report generator takes an optional repeatable --case selector for figure review on a subset. An incomplete run has an incomplete or missing status. The default processes every case.

| Output under publication | Content |
| --- | --- |
| FunDEMGamma-benchmark-comparison.pdf | One-page summary of the method and the principal numerical results |
| case-reports/CASE.pdf | Case setup, numbered process figure, acceptance table and reference links |
| FunDEMGamma-process-figures.pdf | Bookmarked atlas with embedded vector figures and captions |
| figures/CASE/process.pdf | Standalone vector figure at 180 mm width |
| figures/CASE/process.png | Raster figure at 180 mm and 600 dpi |
| error-tables.csv | Per-run targets, measurements, absolute or relative errors, and criterion decisions |
| checkpoint-differences.csv | Time-matched LAMMPS checkpoints with FunDEMGamma values and diagnostic absolute differences |
| comparison-index.json | Case inventory, run decisions, reference links, figure filenames and captions |

The LAMMPS comparison uses the check steps, quantities and limits carried by the native port. For cases whose original validation source lacked a literal check, the same analytic test is applied after reading the FunDEMGamma trace using the corresponding FunDEMBeta case report and pinned LAMMPS source. Refined traces match checkpoints at equal physical times. The source vertical y axis for the stack test maps to FunDEMGamma z. Reference checkpoints are drawn as unconnected markers. For long FunDEMGamma traces, the figure retains each plotting bin's minimum and maximum observations in time order. All measurements in the numerical tables use the original saved samples.

The PFC verifier writes pfcMetrics.csv. The report uses that table for first-rebound estimates and the supplemental late-time checks. The narrow analytical comparison covers the public PFC 7.0 damping mode Md=0. The saved PFC-case observations are sampled every 0.1 ms at both integration steps. Numerical acceptance comes from the stated physical benchmark, not historical PASS labels or closeness to a FunDEMBeta trajectory.
