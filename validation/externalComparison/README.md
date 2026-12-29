# LAMMPS and PFC comparisons

Run 35 LAMMPS benchmarks and three PFC restitution benchmarks with the
FunDEMGamma CPU solver. Each case runs on one CPU thread at the nominal
time step and again at half that step for the same duration. All reference
data needed for the comparison are included here. The scripts do not run
either external solver.

## Reference data

[benchmarks.csv](benchmarks.csv) lists the cases, nominal steps, durations
in steps and upstream sources. Each entry corresponds to
`cases/<case-id>/<case-id>.cpp`. The LAMMPS rows include the SHA-256 of
the upstream YAML file at the linked revision.

- **LAMMPS.** [lammpsCheckpoints.csv](lammpsCheckpoints.csv) contains 139
  particle observations taken from the four vector tables `run_pos`,
  `run_vel`, `run_omega` and `run_torque` in the upstream inputs. Steps are
  cumulative sums of `run_segments`. Atom IDs identify the spheres in
  creation order. In the stack case, the rotation
  `(x, y, z) → (x, −z, y)` maps the vertical axis to Z. The evaluator
  wraps periodic coordinates into each reference box before comparison.
  The planar Hooke case uses reduced units. Other cases use SI units.
  Checkpoint differences are diagnostic. Pass or fail depends on the
  benchmark's physical acceptance criteria.
- **PFC.** [pfcMetrics.py](pfcMetrics.py) evaluates the analytical restitution
  curve from the [PFC 7.0 linear contact model example](https://docs.itascacg.com/pfc700/pfc/docproject/source/manual/examples/verification/linear_contact_model/cmlinear_restitution.html)
  for damping mode 0. The sweep covers 16 damping ratios. The two isolated
  drops repeat the ratios 0.2 and 0.6. The scripts compare the first rebound
  height and check late-time equilibrium separately.

The solver records LAMMPS trajectories at every integration step and PFC
trajectories every 0.1 ms. The sampling callback completes the second
velocity-Verlet half step on copies of the particle velocities. The solver
updates the actual particles after the callback returns.

## Reproduction

From a Git checkout of FunDEMGamma, use CMake, Ninja, a C++17 compiler,
Python 3 and Gnuplot with Cairo support. The final PDF also requires the
[LaTeX tools and packages listed in the report guide](report/README.md).
Choose a new directory for each campaign.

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
  "$run_dir" --build-dir "$build_dir"
python3 validation/externalComparison/report/evaluateComparison.py \
  --run "$run_dir" --output "$run_dir/publication"
python3 validation/externalComparison/report/buildReport.py "$run_dir/publication"
~~~

The run directory contains `runs.csv`, the two trajectories for each case,
contact samples and acceptance checks. `provenance.json` records the
compiler configuration and fingerprints of the inputs and outputs.
`referenceManifest.csv` connects each upstream reference to its local
case definition. The `publication/` directory contains the error tables,
figures and combined PDF. See the [report guide](report/README.md) for the
complete file list.

## Results

In the recorded comparison, all 76 FunDEMGamma simulations completed with the sphere–level-set contact point at the midpoint of the penetration segment. All 35 LAMMPS cases pass the original declared physical criteria at both integration steps. The nominal-step endpoint velocity errors for the Mindlin sliding-to-rolling cases with friction coefficients of 0.4 and 0.2 are 0.6532% and 0.6547%, respectively. Both are within the 1% criterion and change by less than 0.000002 percentage points when the step is halved.

The PFC Md = 0 cases pass all 36 first-apex restitution comparisons and all 12 supplementary late-time equilibrium checks. The greatest absolute first-apex restitution differences at the nominal and refined steps are 0.008267 and 0.007996, respectively. Both occur at a damping ratio of 0.8 (80% of critical damping).
