# LAMMPS and PFC comparisons

Compare FunDEMGamma with 35 published LAMMPS cases and three cases
based on the analytical restitution curve in the PFC documentation. Each case runs on one CPU thread at the nominal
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
  drops repeat the ratios 0.2 and 0.6. The evaluator estimates restitution
  from the square root of the ratio of rebound height to drop height.
  Both heights use the sphere center at first touch as the datum. The
  absolute difference from the analytical coefficient must be below 0.01.

  For damping ratios of 0.6 or greater, the evaluator also checks every
  sample from 0.8 to 1.0 s. The center height must be within 10⁻⁹ m of
  the static equilibrium height, the relative error in the vertical
  contact force must be below 10⁻⁶ and the vertical speed must be below
  10⁻⁸ m/s. At critical damping, a trajectory without a rebound peak
  receives zero restitution only if it passes these checks and ends
  with the spring compressed.

The solver records LAMMPS trajectories at every integration step and PFC
trajectories every 0.1 ms. The sampling callback completes the second
velocity-Verlet half step on copies of the particle velocities. The solver
updates the actual particles after the callback returns.

## Reproduction

From a Git checkout of FunDEMGamma, use CMake, Ninja, a C++17 compiler,
Python 3 and Gnuplot with Cairo support. The final PDF also requires the
[LaTeX tools and packages listed in the report guide](report/README.md).
The commands create a new temporary directory and print its path. Copy
the results you want to keep to permanent storage before removing it.

~~~sh
build_dir=../.build/FunDEMGamma/external-comparison-release
cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFUNDEMGAMMA_ENABLE_CUDA=OFF -DFUNDEMGAMMA_BUILD_VALIDATIONS=ON
cmake --build "$build_dir" --target externalComparison --parallel

campaign_dir="$(mktemp -d /tmp/fundem-external-XXXXXX)" || exit 1
run_dir="$campaign_dir/runs"
printf 'Results directory: %s\n' "$run_dir"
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

The recorded CPU campaign completed 76 simulations across 38 cases.
The sphere–level-set contact point was at the midpoint of the penetration
segment. The table summarizes those runs. Use the generated tables to
evaluate your own build.

| Comparison | Nominal step | Half step |
| --- | ---: | ---: |
| LAMMPS cases meeting the physical acceptance criteria | 35 of 35 | 35 of 35 |
| Largest absolute difference in first-apex restitution, PFC damping mode 0 | 0.008267 | 0.007996 |

The nominal-step endpoint velocity errors for the two Mindlin
sliding-to-rolling cases were 0.6532% (friction coefficient 0.4) and
0.6547% (0.2). Both met the 1% criterion. Halving the step changed each
error by less than 0.000002 percentage points.

Across both step sizes, all 36 first-apex restitution comparisons and
12 supplementary late-time equilibrium checks passed. The largest
restitution differences occurred at a damping ratio of 0.8. Restitution
is dimensionless, so the table reports absolute differences.
