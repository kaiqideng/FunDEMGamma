# External validation report

Use this guide to regenerate the PDF and tables from an existing
[comparison campaign](../README.md). The report combines FunDEMGamma
results, LAMMPS reference data and the analytical PFC restitution curve. It uses the
[Elsevier `elsarticle` class](https://ctan.org/pkg/elsarticle) with the
`final,5p,times,twocolumn` layout. The main text includes the method,
principal results and selected time histories. The appendices in the
same PDF give the complete error tables and remaining time histories.

## Build the manuscript

Use Python 3, Gnuplot with Cairo support, and a LaTeX engine. The report
uses `elsarticle`, `txfonts`, `amsmath`, `booktabs`,
`array`, `longtable` and `hyperref`. The report script accepts an
explicit `pdflatex` or Tectonic executable through `--latex`.

Run these commands from the FunDEMGamma source root. Replace `RUN_ROOT`
with the output directory of a [completed comparison campaign](../README.md).
If you followed the campaign guide in the same shell, `RUN_ROOT` is the
value of `$run_dir`. You can repeat this step without rerunning the solver.

~~~bash
python3 validation/externalComparison/pfcMetrics.py RUN_ROOT
PYTHONDONTWRITEBYTECODE=1 python3 validation/externalComparison/report/evaluateComparison.py \
  --run RUN_ROOT --output RUN_ROOT/publication
python3 validation/externalComparison/report/buildReport.py RUN_ROOT/publication
~~~

| File under `publication` | Content |
| --- | --- |
| `FunDEMGamma-external-validation.pdf` | Complete manuscript, numerical tables and all process figures |
| `figures/CASE/process.pdf` | Standalone two-panel vector graphic |
| `figures/CASE/process.png` | 600 dpi preview of the figure |
| `error-tables.csv` | Measurements, references, tolerance operators and decisions at both step sizes |
| `checkpoint-differences.csv` | Time-matched LAMMPS states and diagnostic differences |
| `comparison-index.json` | Figure locations, case reference links and run status |

Use `error-tables.csv` to determine which comparisons passed. The state
differences in `checkpoint-differences.csv` help locate discrepancies
in a trajectory. They have no independent pass threshold. Compare the
nominal and half-step results at the same physical time, since the
half-step calculation takes twice as many steps to reach that time.

The standalone figure width is 180 mm. Axes distinguish the quantity
from its unit following [NIST SP 811 §7.1](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-7-rules-and-style-conventions-expressing-values).
Line patterns and markers distinguish the two time steps and references in
grayscale. The full-width appendix tables pair the same physical quantity
and comparison time across the two runs. The report preserves the rule
and precision used to compute each acceptance decision.
