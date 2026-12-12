# Water impact on a square column

This CPU example reproduces the geometry and initial water blocks from the
FunDEMSoftware `damBreakSquareColumn.fundem.json` case, titled *Dam break around a square
column*. The source project has SHA-256
`eb0bb613574dd5d51cd66904ddb8fe2ae839e4183ed7f4dac177360016f7f0d8`.

| Setting | Value |
| --- | --- |
| Closed tank interior and center | `(1.60, 0.61, 0.75) m` and `(0.80, 0.305, 0.375) m` |
| Fixed column dimensions and center | `(0.12, 0.12, 0.75) m` and `(0.96, 0.30, 0.375) m` |
| Initial fluid | 80,376 particles at rest in five lattice blocks |
| Fluid and wall particle spacing | `0.01 m` on a lattice with a world origin of `(0, 0, 0)` |
| Smoothing length | `0.013 m` |
| Fluid density, sound speed and viscosity | `1000 kg/m³`, `24.26107994298687 m/s`, `0.001 Pa·s` |
| Gravity | `(0, 0, −9.81) m/s²` |
| DEM step and duration | `20 µs`, 150,000 steps, `3.0 s` |
| Animation output | Every 2,500 steps, or `0.05 s` |

The source case sampled walls within two smoothing lengths of each
physical surface. This example represents that region as bounded LevelSet bands
so FunDEMGamma's interior sampling can use the original world lattice. Each wall
retains the original box surface and DEM pose. The fluid and fluid-wall
interactions use the SPHinXsys backend.

## Build and run

Configure FunDEMGamma with the pinned SPHinXsys source and
`FUNDEMGAMMA_BUILD_EXAMPLES=ON`. Install the HDF5 development files before
configuring to generate fluid and rigid body animations. [Ubuntu and WSL build guide](../../doc/DEMSPH-Ubuntu-WSL.md) · [macOS build guide](../../doc/DEMSPH-macOS.md)

```bash
cmake --build /path/to/build --target sphWaterImpactSquareColumn
mkdir -p square-column-run
cd square-column-run
/path/to/build/sph/example/sphWaterImpactSquareColumn
```

The executable accepts optional positional arguments `[steps] [cpuThreads]
[none|linear]`. Without arguments it runs the complete 3 s case on eight CPU
threads with kernel correction off (`none`). Pass `2500 8` for a 0.05 s run
that writes the initial and final frames. Pass `2500 8 linear` to enable
SPHinXsys linear kernel correction for the same short case. Use separate run
directories to retain both results when comparing `none` and `linear`.

In ParaView 6 or later, select **File → Load State** and open
`output/animation/coupling.pvsm`. The wall-load log is
`output/diagnostics/wall_loads.csv`, where LevelSet row 0 is the tank and
row 1 is the fixed column. With HDF5, the completed run also saves
`output/restart.fstart` and `output/restart.sph.<checkpoint_id>.fstart`.
Keep both files together for a restart and pass the main archive to `loadFastStart()`.

## Water impact on three stacked boxes

This example uses the vertically stacked cube arrangement in Configuration II of
[Canelas et al.](https://doi.org/10.1016/j.cpc.2016.01.006). It uses FunDEMGamma's
LevelSet contact law and an instantaneous gate release. The run is a coarse
demonstration of the coupled dynamics. The experimental gate opened over
0.21 s, and the contact law and discretization differ from the published model.

| Setting | Value |
| --- | --- |
| Flume and gate position | 8.00 m long and 0.70 m wide, with the gate plane at x = 4.50 m |
| Initial water | 4.50 × 0.70 × 0.40 m, at rest with a hydrostatic density profile |
| Initial cube centers | x = 6.275 m, y = 0.35 m, z = 0.075, 0.225, and 0.375 m |
| Cubes | Three moving level-set bodies sharing one 0.15 m cube geometry, density 800 kg/m³ |
| SPH | 80,640 fluid particles, 25 mm fluid and wall spacing, 32.5 mm smoothing length, 40 m/s sound speed, 0.001 Pa·s viscosity, linear correction |
| DEM | 12.5 mm cube SDF and surface spacing, 50 µs step, 32,000 steps to 1.60 s |
| DEM contact | Normal and tangential stiffness per unit area of 2 × 10⁸ and 8 × 10⁷ N/m³. Friction coefficients of 0.35 at the flume and 0.45 between cubes. Restitution input 0.40. |
| Output | Animation every 0.02 s, box motion every 0.005 s, and the main archive and SPH companion at completion |

The numerical flume is a 0.70 m high LevelSet cavity. The cubes are released
with zero velocity and interact with one another, the flume, and the water
through their separate DEM bodies. Each cube is bound as a moving SPH wall.
The three cubes share geometry and use its integrated LevelSet mass properties.
Each cube has its own pose, contact history and fluid reaction.

~~~bash
cmake --build /path/to/build --target sphWaterImpactStackedBoxes
mkdir -p three-box-run
cd three-box-run
/path/to/build/sph/example/sphWaterImpactStackedBoxes
~~~

The executable accepts optional step and CPU thread counts. Pass `400 8` to
run for 0.02 s and record the starting and ending configurations.
The joint ParaView scene is `output/animation/coupling.pvsm`.
`output/diagnostics/box_motion.csv` records the box centroids, velocities,
orientations and held fluid forces. Box IDs 1, 2 and 3 identify the bottom,
middle and top cubes in the initial stack. In `wall_loads.csv`, LevelSet row 0
is the flume and rows 1 through 3 are the cubes in the same order.
