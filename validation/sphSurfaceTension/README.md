# Single-liquid free-surface tension

Set `FluidProperties::surfaceTension_` in N/m. The default is zero. In that
case the CPU backend skips capillary forces, work arrays, native force
registration and the capillary time-step limit. Positive values apply
to one liquid shared by initial particles and circular inlets.

## Reproduce

Follow the [SPH–DEM build guide](../../doc/README.md#build-and-run)
for your platform. Use the pinned SPHinXsys dependency, HDF5 and
`FUNDEMGAMMA_BUILD_VALIDATIONS=ON`. The cases below run on the CPU.
Use Bash from the source root. Replace `/path/to/build` with the absolute
path to your configured build. Python 3 is required for analysis. Install
NumPy, h5py and Pillow for the final plotting command.

```bash
build="/path/to/build"
out=$(mktemp -d "$build/capillary-results.XXXXXX") || exit 1
printf 'Results directory: %s\n' "$out"
cmake --build "$build" --target capillaryDroplet capillaryJet
bin="$build/validation/sphSurfaceTension"
scripts="$PWD/validation/sphSurfaceTension"
cd "$out" || exit 1
for n in 8 10; do
    "$bin/capillaryDroplet" static "r$n/static" "$n" 2
    "$bin/capillaryDroplet" oscillating "r$n/oscillating" "$n" 2
done
python3 "$scripts/summarizeDroplets.py" r8 r10 > droplets.csv
for wave in long short off; do
    "$bin/capillaryJet" "$wave" "jet/r4/$wave" 4 10 4
done
"$bin/capillaryJet" long jet/r5/long 5 10 4
python3 "$scripts/plotCapillaryJet.py" jet/r4/long jet/r4/short jet/r4/off jet/r4 \
    --resolution 4 --refined-long jet/r5/long --refined-resolution 5
```

The droplet summary is saved in `droplets.csv`. For each jet run, the final
command checks `trace.csv` against the fluid frames in `output/visualization/sph/`
and produces a plot under `jet/r4/`.

## Model

The implementation adapts the single-liquid continuum surface force
approach of [Blank et al.](https://doi.org/10.1017/jfm.2024.410).
It reuses the native CK neighbor lists, particle volumes, smoothing kernel
and force history. Particle positions stay fixed inside each advection
window, so the surface force is recomputed when that window opens.

The outward color gradient includes volume support from fixed and moving
walls. A Shepard average supplies the interface direction and strength.
Gradients smaller than 0.1/h do not define a normal. A weighted tangential
fit estimates the sum of principal curvatures from neighboring normals.
Four area-weighted smoothing passes damp lattice noise. The discrete model
uses a one-sided factor of two and regularizes curvature with
`k / (1 + h |k| / 4)` to limit the response of sub-kernel radii.
These choices are specific to this implementation.

Each disconnected free interface with full-rank normal directions receives
an area-weighted correction along the normals to remove its residual net
force. A component touching a wall or a prescribed inlet is left open.
Inlet rows retain their imposed velocity. Solid samples provide kernel
support without prescribing a contact angle. There is no gas phase,
wetting law or explicit capillary adhesion force on DEM particles.

## Droplets

Both cases start at rest at reference density in zero gravity.
R = 1 mm, ρ = 1000 kg/m³, σ = 0.072 N/m, μ = 0.001 Pa·s, sound speed
4 m/s and h = 1.3 Δx. A single adjustment of the cubic pitch matches the
mass to the specified sphere volume. The oscillation starts with an axial
stretch of 1.06 and a reciprocal square-root transverse stretch.

Young–Laplace gives 2σ/R = 144 Pa. Mean pressure uses particles inside
R/2 of the centroid over the last 400 of 1200 steps. The inviscid
[Rayleigh mode](https://link.springer.com/article/10.1007/s00348-024-03926-6)
has period 2π√(ρR³/(8σ)) = 8.279 ms. The measured period uses all
successive zero crossings of the centered quadrupole at distinct
position commit times. The finite-amplitude viscous motion has a
different waveform from the linear inviscid solution.

| Nominal R/Δx | Particles | Pressure (Pa) | Pressure error | Period (ms) | Period error | Mean RMS speed at rest (m/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2,176 | 149.12 | 3.56% | 8.213 | 0.79% | 0.0239 |
| 10 | 4,224 | 146.60 | 1.81% | 8.628 | 4.21% | 0.0260 |

Increasing the nominal resolution from 8 to 10 reduces the mean pressure
error from 3.56% to 1.81%, while the period error rises from 0.79% to
4.21%. The finer static case still shows pressure fluctuations (9.66 Pa
standard deviation) and parasitic motion. These two runs establish
neither convergence of the velocity field nor the accuracy of viscous
damping.

## Rayleigh–Plateau instability

A finite free column in its translating frame isolates capillarity from
injection transients. Its cylindrical length is 45R with hemispherical
ends. R = 1 mm, μ = 0.005 Pa·s, initial relative radius perturbation
0.20 and capillary time τ = √(ρR³/σ) = 3.727 ms. The off case retains
the same reference time units. The
[linear inviscid dispersion relation](https://ocw.mit.edu/courses/18-357-interfacial-phenomena-fall-2010/d77da8d5f1bb8b69a62682bc0dbc5845_MIT18_357F10_Lecture11.pdf#page=4)
predicts instability for kR < 1, where k = 2π/λ. The 9R disturbance
has kR ≈ 0.70 and should grow. The 5R disturbance has kR ≈ 1.26 and
should oscillate.

The driver looks for an empty axial gap wider than 2h with its midpoint
within λ/4 of the origin and at least 40% of the mass on each side.
These conditions must persist for at least 0.25τ. The reported split
time marks the start of that interval. This criterion excludes gaps
near the retracting ends.

| Wavelength | R/Δx | Particles | Center split through 10τ | Max. sampled local density error |
| --- | ---: | ---: | ---: | ---: |
| 9R | 4 | 9,312 | 17.85 ms | 9.89% |
| 9R | 5 | 18,672 | 20.19 ms | 15.37% |
| 5R | 4 | 9,432 | None | 3.95% |
| 9R, σ = 0 | 4 | 9,312 | None | 0.64% |

The central breakup time shifts by 13.13% on refinement. The short-wave
mode first changes sign near 4.40τ versus 2.53τ for a linear inviscid
cylinder. Treat the breakup and oscillatory response as qualitative.
The time of pinch-off, satellite drops and short-wave phase need further
resolution studies. All reported results use the Release CPU build.
