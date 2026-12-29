# FunDEMGamma water impact examples

Both examples run on the CPU. A build with `FUNDEMGAMMA_ENABLE_SPH_GPU=ON`
also accepts `gpu` for GPU 0. Use a fresh working directory for each run.
With HDF5, initialization clears earlier results in `output/` except for
[protected checkpoints](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).

## Water impact on a square column

A 0.40 m long, 0.30 m deep reservoir spans the tank width. At release,
water flows along +X over a 10 mm layer of water and around a fixed
square column. The initial layer outside the reservoir is only one
particle deep. Interpret the early flow over this layer with that
resolution in mind. The [C++ example](waterImpactSquareColumn.cpp)
defines the complete model, including the five initial water blocks.

| Setting | Value |
| --- | --- |
| Closed tank interior and center | `(1.60, 0.61, 0.75) m` and `(0.80, 0.305, 0.375) m` |
| Fixed column dimensions and center | `(0.12, 0.12, 0.75) m` and `(0.96, 0.30, 0.375) m` |
| Initial fluid | 80,376 particles at rest in five lattice blocks |
| Fluid and wall particle spacing | `0.01 m` on a lattice with a world origin of `(0, 0, 0)` |
| Smoothing length | `0.013 m` |
| Reference density, numerical sound speed and dynamic viscosity | `1000 kg/m³`, `24.26107994298687 m/s`, `0.001 Pa·s` |
| Gravity | `(0, 0, −9.81) m/s²` |
| DEM step and duration | `20 µs`, 150,000 steps, `3.0 s` |
| Animation output | Every 2,500 steps, or `0.05 s` |

A level-set field represents each fixed body. Its zero level set on the
fluid side defines the wetted surface. The 26 mm solid band extends
outward from the tank cavity and inward from the column faces. Wall
samples use the same world-space lattice as the fluid. SPHinXsys calculates the
fluid motion and the interaction between fluid and walls.

### Build and run

Configure FunDEMGamma with the pinned SPHinXsys source and
`FUNDEMGAMMA_BUILD_EXAMPLES=ON`. Install the HDF5 development files before
configuring to generate fluid and rigid body animations. [Windows build guide](../../doc/DEMSPH-Windows.md) · [Ubuntu and WSL build guide](../../doc/DEMSPH-Ubuntu-WSL.md) · [macOS build guide](../../doc/DEMSPH-macOS.md)

```bash
cmake --build /path/to/build --target sphWaterImpactSquareColumn
mkdir square-column-run &&
    (cd square-column-run && /path/to/build/sph/example/sphWaterImpactSquareColumn)
```

The optional arguments are `[steps] [cpuThreads|gpu] [none|linear]`.
With no arguments the example requests eight CPU threads and runs for
3 s with kernel correction disabled. For a shorter run, choose one of
these settings. Each covers 0.05 s and writes two frames with HDF5 enabled.

| Arguments | Execution | Kernel correction |
| --- | --- | --- |
| `2500 8` | CPU, eight threads with OpenMP | Off |
| `2500 gpu none` | GPU 0 | Off |
| `2500 8 linear` | CPU, eight threads with OpenMP | Linear |

In ParaView 6 or later, select **File → Load State** and open
`output/visualization/scene.pvsm`. The wall-load log is
`output/time_series/wall_loads.csv`, where level-set row 0 is the tank and
row 1 is the fixed column. For the streamwise force on the column,
filter on `level_set_row = 1` and plot `force_x` (N) against `dem_time` (s).
Use `load_sample_time` to identify repeated samples of the same fluid
load across DEM steps.

With HDF5, the completed run also saves
`output/checkpoint/restart.fstart` and `output/checkpoint/restart.sph.<checkpoint_id>.fstart`.
Keep both files together for a restart and pass the main archive to `loadFastStart()`.

## Water impact on three stacked boxes

The [stacked-box example](waterImpactStackedBoxes.cpp) uses the vertically stacked cube arrangement in Configuration II of
[Canelas et al.](https://doi.org/10.1016/j.cpc.2016.01.006). It uses FunDEMGamma's
level-set contact law and an instantaneous gate release. The run is a coarse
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

The numerical flume is a 0.70 m high level-set cavity. The cubes are released
with zero velocity and interact with one another, the flume, and the water
through their separate DEM bodies. Each cube is bound as a moving SPH wall.
The three cubes share geometry and use its integrated level-set mass properties.
Each cube has its own pose, contact history and fluid reaction.

~~~bash
cmake --build /path/to/build --target sphWaterImpactStackedBoxes
mkdir three-box-run &&
    (cd three-box-run && /path/to/build/sph/example/sphWaterImpactStackedBoxes)
~~~

The arguments are `[steps] [cpuThreads|gpu]`. Pass `400 8` or `400 gpu` to
run for 0.02 s and record the starting and ending configurations with HDF5.
With HDF5 enabled, the joint ParaView scene is `output/visualization/scene.pvsm`.
`output/time_series/box_motion.csv` records the box centroids, velocities,
orientations and the latest fluid forces at each sampled DEM step.
The `sph_fx_n`, `sph_fy_n` and `sph_fz_n` columns exclude gravity and
solid contact forces. Box IDs 1, 2 and 3 identify the bottom,
middle and top cubes in the initial stack. In `wall_loads.csv`, level-set row 0
is the flume and rows 1 through 3 are the cubes in the same order.
