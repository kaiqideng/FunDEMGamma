# LAMMPS and PFC benchmark comparison

This comparison reproduces 35 LAMMPS cases and three PFC cases from FunDEMBeta. It runs each FunDEMGamma scene on one CPU thread at the source time step and at half that time step, with the same physical duration. The PFC sweep covers all 16 damping ratios for the Md = 0 row. Two of those damping ratios also have individual comparison cases.

FunDEMBeta's initial particle states, material-pair coefficients, gravitational loading and wall grid sampling are carried over. The compatibility mapping evaluates the source harmonic restitution at the material pair, where FunDEMGamma stores damping. Wall sampling uses FunDEMGamma's level-set storage, and all trajectories are evaluated using the regular FunDEMGamma `DEMSolver` loop. The drag case uses the `DEMSolver` external-load callback.

Each LAMMPS trajectory is sampled at every integration step. The PFC traces have a fixed 0.1 ms sampling interval at both integration step sizes. The callback finishes the velocity-Verlet kick on its sample copies because integration finishes the second kick after the callback returns. Saved pointwise discrepancies, original physical acceptance criteria and the half-step comparison are tracked separately.

The LAMMPS comparisons use the saved reference observations and original acceptance rules retained with the FunDEMBeta cases. The [LAMMPS granular model documentation](https://docs.lammps.org/pair_granular.html) describes the relevant model conventions. PFC restitution uses the [Itasca PFC 7.0 Md = 0 reference](https://docs.itascacg.com/pfc700/pfc/docproject/source/manual/examples/verification/linear_contact_model/cmlinear_restitution.html). The scripts run FunDEMGamma and compare it with the saved LAMMPS data and analytical PFC reference. Neither external solver is required.

## Reproduction

Run from the FunDEMGamma source root. The comparison scripts read published
reference observations from [FunDEMBeta](https://github.com/kaiqideng/FunDEMBeta).
Place its checkout beside FunDEMGamma, or replace `../FunDEMBeta` in both
commands with the path to your reference checkout. Choose a new output
directory. Install Gnuplot with Cairo support and Python 3. To compile
the manuscript, use a LaTeX engine with the Elsevier article class.

~~~sh
build_dir=../.build/FunDEMGamma/external-comparison-release
cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFUNDEMGAMMA_ENABLE_CUDA=OFF -DFUNDEMGAMMA_BUILD_VALIDATIONS=ON
cmake --build "$build_dir" --target externalComparison --parallel

run_dir="$(mktemp -d /tmp/fundem-external-XXXXXX)/runs"
python3 validation/externalComparison/runCampaign.py \
  "$build_dir/validation/externalComparison/externalComparison" "$run_dir"
python3 validation/externalComparison/pfcMetrics.py "$run_dir"
python3 validation/externalComparison/writeProvenance.py \
  "$run_dir" --build-dir "$build_dir" --beta-root ../FunDEMBeta
python3 validation/externalComparison/report/evaluateComparison.py \
  --run "$run_dir" --beta ../FunDEMBeta --output "$run_dir/publication"
python3 validation/externalComparison/report/buildReport.py "$run_dir/publication"
~~~

The run manifest lists the individual durations and execution status. Each case directory retains its trajectory, contact samples, original numerical checks and completion summary. Each case is defined in `cases/<case-id>/<case-id>.cpp`. The publication folder contains one consolidated manuscript, `FunDEMGamma-external-validation.pdf`, with a concise main text and complete numerical and figure appendices. It also retains the comparison and checkpoint tables, vector PDF graphics and 600 dpi previews. Process figures show the physical response, and the error measures are reported in tables. The source and reference manifests identify the exact build inputs and the retained comparisons.

## Results

In the recorded comparison, all 76 FunDEMGamma simulations completed with the sphere–level-set contact point at the midpoint of the penetration segment. All 35 LAMMPS cases pass the original declared physical criteria at both integration steps. The nominal-step endpoint velocity errors for the Mindlin sliding-to-rolling cases with friction coefficients of 0.4 and 0.2 are 0.6532% and 0.6547%, respectively. Both are within the 1% criterion and change by less than 0.000002 percentage points when the step is halved.

The PFC Md = 0 cases pass all 36 first-apex restitution comparisons and all 12 supplementary late-time equilibrium checks. The greatest absolute first-apex restitution differences at the nominal and refined steps are 0.008267 and 0.007996, respectively. Both occur at a damping ratio of 0.8 (80% of critical damping).
