# Circular SPH jets

Follow the [SPH–DEM build guide](../../doc/README.md#build-and-run)
for your platform. Enable HDF5 and set `FUNDEMGAMMA_BUILD_VALIDATIONS=ON`.
The six cases run on one CPU thread, including in a GPU-enabled build.
Run the following commands from the build directory.

```bash
cmake --build . --target sphJet
./validation/sphJet/sphJet all ./jet-results
```

Use a dedicated results directory. Repeating a case replaces its solver output.
To run just one case, replace `all` with the name in the first column.

| Case | Configuration | Quantity checked |
|---|---|---|
| `horizontal` | 0.12 s of injection along +X, zero gravity | Emitted mass, layer spacing and axial speed |
| `gravity` | Same jet with 9.81 m/s² along −Z | Layer centroid trajectory against free fall |
| `fixed` | 0.26 s of injection at a stationary plate | Mean axial reaction from 0.14 to 0.24 s |
| `free` | Same plate, free to translate and rotate | Applied axial impulse and change in plate momentum |
| `restart` | Save the falling jet after step 173 of 560 | Particle IDs, inlet status and final state after reloading |
| `multiple` | Empty start, two separated jets along +X and −Z | Independent activation, release counts and persistent ownership |

The single-threaded solver uses a 0.25 ms DEM step. Water has a reference
density of 1000 kg/m³, dynamic viscosity of 0.001 Pa·s and sound speed of
20 m/s. Smoothing length is 1.3 times the spacing. The main nozzle has a
radius of 26 mm and an axial speed of 1 m/s. Both plate cases use 4 mm
spacing (137 particles per layer). The fixed case also writes 10 mm and
5 mm comparisons under `fixed/10mm/` and `fixed/5mm/`. The other cases
use 10 mm spacing with 21 particles per layer and 1 g per particle. For the two-inlet case the main nozzle
runs from 0.01 to 0.09 s. A second nozzle of radius 16 mm supplies nine
particles per layer at 0.5 m/s from 0.04 to 0.16 s.

## Interpreting the results

Each run stores its frames in `output/visualization/` and its checkpoint
pair in `output/checkpoint/`. The restart case uses separate `continuous/`,
`first/` and `resumed/` directories. The resumed run loads
`first/output/checkpoint/restart.fstart`.

`trace.csv` records the DEM and fluid clocks, released and constrained counts
by source, and the plate response at each completed DEM step. Inlet rows
are already included in the total count. `flight.csv` compares each layer
centroid at the latest position update with the ideal trajectory.
For `horizontal` and `gravity`, the nominal release time of layer $j$ is
$(j+1/2)\Delta x/U$, starting at $j=0$. Subtract this time from
`position_time_s` to obtain the flight time $t$ used in `flight.csv`.
The reference path has $x=Ut$ and either $z=0$ or $z=-gt^2/2$.

The plate is 30 mm thick and 200 mm square. Its upstream face starts 60 mm
from the nozzle. Without gravity, a steady jet fully redirected tangentially
by the plate gives the axial force $F=\rho A U^2$. The driver computes
this force twice, first with the circular area $\pi R^2$ and then with
the sampled area $N_{\mathrm{section}}\Delta x^2$. At 4 mm spacing
the corresponding forces are 2.124 N and 2.192 N. These are momentum
flux estimates for steady inflow. The measured mean covers 0.14–0.24 s
and can vary with the transient flow and spatial resolution.

For the free plate, the driver integrates the axial DEM force over the
full run by the trapezoidal rule. The absolute difference between this
impulse and the change in plate momentum must be below 10⁻¹⁰ N·s.

The restart check compares the final state of each particle with its
counterpart in the uninterrupted run. The maximum differences must be
below 10⁻⁹ m in position, 10⁻⁸ m/s in velocity, 10⁻⁶ kg/m³ in density and
10⁻³ Pa in pressure. Position and velocity differences use vector norms.

The driver reports numerical deviations on standard output. Its exit status
covers the identity, population, activation, plate response, impulse and
continuation checks. The reported trajectory and stationary force errors
are physical comparisons without a prescribed pass threshold.
