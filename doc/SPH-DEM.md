# SPH–DEM quick start

`fundem::SPHDEMSolver` couples one 3D SPHinXsys fluid body in double
precision to DEM LevelSet bodies on the CPU. It uses the existing DEM time
step and integrates the fluid with SPHinXsys acoustic substeps.

## 1. Build the coupling and example

Run these commands on Ubuntu or WSL from the FunDEMGamma source root. Use
CMake 3.24 or newer and a C++17 compiler. Install HDF5 for result files.
For a Mac, use the [macOS guide](macOS.md) to configure the build.

```bash
sudo apt update
sudo apt install build-essential git cmake ninja-build libhdf5-dev \
    libsimbody-dev libeigen3-dev libtbb-dev libboost-dev libspdlog-dev

sphinxsys_dir="$PWD/../SPHinXsys"
git clone https://github.com/Xiangyu-Hu/SPHinXsys.git "$sphinxsys_dir"
git -C "$sphinxsys_dir" checkout --detach fe6c7ea38f0163d509cfc03e24d66ce955891aad

build_dir="$PWD/../.build/FunDEMGamma/sph-cpu-release"
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DFUNDEMGAMMA_BUILD_EXAMPLES=ON \
    -DFUNDEMGAMMA_SPHINXSYS_SOURCE="$sphinxsys_dir"
cmake --build "$build_dir" --target sphWaterImpactSquareColumn
```

If you already have the pinned SPHinXsys source, set `sphinxsys_dir` to its
absolute path and skip the two Git commands. The FunDEMGamma build checks the
source content against the pinned revision.

## 2. Run the square-column example

From the same shell, launch the example in a dedicated case directory.

```bash
run_dir="$PWD/../square-column-run"
mkdir -p "$run_dir"
cd "$run_dir"
"$build_dir/sph/example/sphWaterImpactSquareColumn" 2500 8
```

The arguments select 2,500 DEM steps and eight CPU threads. With HDF5, this
short run writes paired fluid and rigid frames at `0` and `0.05 s`. Run the
executable without arguments for the full `3 s` case. The [case README](../sph/example/README.md)
lists its physical parameters. An optional third argument selects kernel
correction. Use `none` for the default or `linear` to enable SPHinXsys linear
kernel correction.

## 3. Set up your own coupled case

See the [Configuration API](Configuration.md#sph-and-dem-coupling) for
coupled solver methods and fluid input fields.

If your case lives in a separate CMake project, add the FunDEMGamma source
tree and link your executable to the coupling target. Configure that project
with the CPU and SPHinXsys options from step 1.

```cmake
add_subdirectory("/path/to/FunDEMGamma" fundemgamma)

add_executable(myCoupledCase myCoupledCase.cpp)
target_link_libraries(myCoupledCase PRIVATE FunDEMGamma::sphCoupling)
```

Include `"sph/solver/SPHDEMSolver.h"`, derive your case class from
`fundem::SPHDEMSolver`, and override `configure()`. Follow the setup in the
[complete square-column source](../sph/example/waterImpactSquareColumn.cpp).

1. Select `setExecutionCpu(threads)`. Set the DEM domain, gravity, and time step
   with `setDomain(minimum, maximum)`, `setGravity(gravity)`, and
   `setTimeStep(dt)`. Set the run length in DEM steps with `addSteps(steps)`.
2. Define `FluidProperties` in the order spacing, smoothing length, reference
   density, sound speed, and dynamic viscosity. Pass those properties, the
   SPH domain bounds, and the reference advection speed to
   `setFluidConfig({minimum, maximum, properties, referenceVelocity})`. Allow
   room in the SPH domain for the fluid and walls. The coupled backend uses
   a common set of these five properties for the entire fluid body. An optional
   fifth value, `KernelCorrection::Linear`, enables linear kernel correction.
3. Add initial fluid particles with
   `add(FluidParticleInput{position, velocity, mass, density, std::nullopt})`.
   `std::nullopt` uses the fluid defaults. For a uniform cubic lattice, the
   particle mass is the initial density times the cube of the spacing.
4. Create each `LevelSetParticle` using the existing DEM geometry and material
   interfaces. Add it to the solver and pass its **particle row** to
   `bindLevelSetWall(add(particle))`. Set infinite mass for a stationary wall.
   Call `setWallSampling(latticeOrigin, wallSpacing)` with the common wall spacing
   and world-space lattice corner. The solver samples the bound LevelSet
   geometry to create the SPH wall particles. For an infinite-mass wall
   with prescribed motion, call
   `bindLevelSetWall(row, true)`.
5. Set `setAnimationOutputIntervalSteps(steps)` for both fluid and rigid frames. Enable
   `setWallLoadOutputEnabled(true)` if you need force and torque histories.

In `main()`, construct your case, call `solver.configure()`, then call
`solver.run()`. `solver.result()` gives the last published fluid state and wall
reactions. The return value of `bindLevelSetWall(...)` indexes the reaction in
`result().wallLoads`. The CSV uses the corresponding DEM `level_set_row`.

## 4. View results

| Path under `output/` | Contents |
| --- | --- |
| `animation/coupling.pvsm` | ParaView scene for synchronized fluid and rigid playback |
| `animation/frame_step_*.vtkhdf`, `animation/fluid/frame_step_*.vtkhdf` | Rigid geometry poses and fluid particle frames, indexed by DEM step |
| `restart.fstart` | Main fast-start archive with the DEM model and completed step |
| `restart.sph.<checkpoint_id>.fstart` | Companion with the SPH and wall coupling state for the same checkpoint |
| `diagnostics/wall_loads.csv` | Optional SPH force and torque on each bound LevelSet body |

In ParaView 6, choose **File → Load State** and select `output/animation/coupling.pvsm`
after the solver finishes. Use **Wireframe** for `Ground surfaces` in the
square-column case so the water is visible through the tank walls. On Windows
with WSL, put the animation data on a Windows drive. For existing results on
the WSL filesystem, copy the entire `animation/` directory to that drive and
choose **Search files under specified directory** in ParaView's load-state
options. Select the copied `animation/` directory so the scene can resolve both
series and the geometry library.

The wall-load CSV is off by default. Use `load_sample_time` as the time axis for
the accepted SPH reaction. In the square-column case, `level_set_row=0` is the
tank and `level_set_row=1` is the column.

The default output root is `output/` in the run directory. Set
`setOutputDirectory(path)` before initialization to use another location. With
HDF5 enabled, the first initialization clears earlier animation and diagnostics
from the selected output directory and preserves the latest published checkpoint
and any selected input checkpoint there. Use a separate directory to keep earlier
results.

To continue a coupled run, construct a fresh case with the same application
callbacks. Select CPU execution and an output directory. Pass the main
`restart.fstart` to `loadFastStart(path)`, then call `addSteps(n)` and `run()`.
The solver opens the matching companion in the same directory and restores the
DEM model, SPH state and wall bindings. The checkpoint stores the completed DEM
step and the SPH backend's own accepted time.

When copying or moving a coupled checkpoint, keep both files together and keep
the companion's filename. A new successful run publishes a matching pair and
replaces the previous output checkpoint. For version 2 archives with inline
SPH state, pass the existing archive path directly, including legacy filenames.

The [solver header](../sph/solver/SPHDEMSolver.h) documents the public and protected
interfaces. The [tests directory](../tests) contains the native fluid and
coupling regressions.
