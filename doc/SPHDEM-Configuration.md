# SPH–DEM configuration reference

Use `fundem::SPHDEMSolver` for a single 3D fluid with optional fixed or moving
level-set walls. Start with fluid particles, one or more jets, or both.
All particles and jets share one set of fluid properties. Choose CPU or
single-GPU execution. Hybrid execution is unavailable for SPH–DEM.

[Native Windows build](DEMSPH-Windows.md) · [Ubuntu and WSL build](DEMSPH-Ubuntu-WSL.md) · [macOS build](DEMSPH-macOS.md) ·
[SPHDEMSolver.h](../sph/solver/SPHDEMSolver.h)

[Documentation index](README.md) ·
[Inherited DEM configuration](Configuration.md)

- [Configure a coupled model](#configure-a-coupled-model)
- [Solver settings and wall motion](#solver-setup)
- [Fluid properties and results](#fluid-properties-and-results)
- [Add a circular jet](#add-a-circular-jet)
- [Coupling time and wall loads](#coupling-time-and-wall-loads)
- [View coupled results](#view-coupled-results)
- [Continue a coupled run](#continue-a-coupled-run)

## Solver setup

In your derived solver, call the configuration methods from `configure()`.
For a new model, set the fluid properties and any wall sampling and bindings
before initialization. A [checkpoint](#continue-a-coupled-run) supplies these
settings for a restart.

| Setter or action | Use |
| --- | --- |
| `setExecutionCpu(int cpuThreadCount)` | Request the same positive host thread count for DEM and SPHinXsys. |
| `setExecutionGpu(int gpuDeviceId)` | Run both the fluid and DEM on one NVIDIA GPU. Requires a GPU build on [Windows](DEMSPH-Windows.md) or [Ubuntu and WSL](DEMSPH-Ubuntu-WSL.md#enable-nvidia-gpu-execution). |
| `setGravity(const Vec3& worldGravity)` | Set shared gravity [m/s²] before the fluid backend is initialized. |
| `setFluidConfig(const FluidConfig& config)` | Supply the SPH domain, material defaults, reference advection speed, and kernel-gradient correction. The SPH domain is stored separately from the DEM search domain. |
| `add(const FluidParticleInput& particle)` | Add one initial SPH particle. The returned `std::size_t` is its original particle ID. |
| `add(const FluidJet& jet)` | Add a fixed circular inlet and return its zero-based source index. A model can have initial particles, jets, or both. |
| `setWallSampling(const Vec3& latticeOrigin, Real spacing)` | Set the world-space lattice corner and a common positive sampling spacing [m] for the bound walls. |
| `bindLevelSetWall(std::size_t levelSetRow, bool prescribedMotion = false)` | Bind an existing DEM level-set particle row and return its wall-owner index. Finite-mass owners and walls with nonzero initial linear or angular velocity use moving-wall interactions. Pass `true` for an infinite-mass wall that starts moving later. |
| `setWallLoadOutputEnabled(bool enabled)` | Enable the optional `diagnostics/wall_loads.csv`. It is off by default. |
| `result() const` | Read the last accepted state and wall reactions. Particle fields are collected on demand. The borrowed result is valid until the next successful publication. |

On both CPU and GPU, coupled `run()` calls virtual `step()` once per DEM
step so the solver can exchange wall motion and fluid loads at each step.

### GPU model limits

The GPU supports both `KernelCorrection::None` and `KernelCorrection::Linear`.
Enabling CUDA for DEM alone does not enable SPH on the GPU. Build the
coupling target with `FUNDEMGAMMA_ENABLE_SPH_GPU=ON` using the steps for
[Windows](DEMSPH-Windows.md) or [Ubuntu or WSL](DEMSPH-Ubuntu-WSL.md#enable-nvidia-gpu-execution).

### Wall motion on either backend

For each solid that should interact with the fluid, add a `LevelSetParticle`
and pass its **particle row** to `bindLevelSetWall()`. Multiple particles can
share one geometry. Bind a given particle only once. Call `setWallSampling()`
before initialization if you have any bound walls. A DEM sphere cannot be
bound directly as an SPH wall.

| Wall behavior | Configuration |
| --- | --- |
| Stationary | Set infinite mass and zero velocity and angular velocity. Call `bindLevelSetWall(row)`. |
| Free rigid body | Use a geometry with positive volume and inertia and set a material with positive density. Call `bindLevelSetWall(row)`. Fluid, contact, bond and external loads all contribute to its motion. |
| Prescribed motion | Set infinite mass, call `bindLevelSetWall(row, true)` and update the pose and velocities in `applyPrescribedMotionGpu` on the supplied CUDA stream, including at step zero. |

For a prescribed wall that starts at rest, the explicit flag keeps its
samples in the moving wall group. The CPU equivalent uses
`applyPrescribedMotionCpu`. To apply an additional force or torque to a
free body, use the external load callback for the chosen backend. The
coupling adds its contribution after that callback. Both [GPU callbacks](Configuration.md#gpu-callbacks)
receive a device pointer to the current DEM step. Read its value in a kernel
on the supplied stream.

Both backends support circular jets and free-surface tension, separately or
together. A coupled checkpoint written on either backend can resume on
either backend. Select the destination device in a fresh solver. For an
in-memory continuation, keep the original execution mode and call
`addSteps()` and `run()`. Fluid inputs, wall bindings, sampling and shared gravity stay fixed.

## Fluid properties and results

The SPH inputs are aggregates with public fields. Assign or read them directly. [SPHTypes.h](../sph/SPHTypes.h)

| Type | Fields | Constraints and units |
| --- | --- | --- |
| `FluidConfig` | `domainMinimum_`, `domainMaximum_` | Finite increasing bounds for the SPH domain [m]. |
| `FluidConfig` | `defaultProperties_`, `referenceVelocity_`, `kernelCorrection_` | Common fluid properties, nonnegative reference advection speed [m/s], and `KernelCorrection::None` (default) or `KernelCorrection::Linear`. |
| `FluidProperties` | `spacing_`, `smoothingLength_`, `referenceDensity_`, `soundSpeed_`, `dynamicViscosity_` | Positive spacing and smoothing length [m], positive reference density [kg/m³], positive sound speed [m/s], and nonnegative dynamic viscosity [Pa·s]. |
| `FluidProperties` | `surfaceTension_` | Finite, nonnegative coefficient [N/m], shared by all blocks and jets. Defaults to zero. |
| `FluidParticleInput` | `position_`, `velocity_`, `mass_`, `density_`, `properties_` | World position [m] inside the SPH domain, velocity [m/s], positive mass [kg] and density [kg/m³]. An empty optional `properties_` uses `defaultProperties_`. All fluid particles must resolve to the same six properties in the current backend. |

Set `properties.surfaceTension_ = 0.072;` for a liquid with a free-surface
tension of 0.072 N/m on either backend.
A positive coefficient enables a continuum surface force and limits the
advection and acoustic steps to `0.6 * sqrt(rho0 * h^3 / (2 * pi * sigma))`.
Solid samples supply missing kernel support at walls. No contact angle,
wetting law or surrounding gas is modeled. The inlet keeps its prescribed
velocity until each jet layer is released.

Zero skips the capillary operators, their particle arrays and their time-step
limit. Checkpoints written without the coefficient load with zero tension.
An active checkpoint includes the previous capillary force so a restart
inside an advection window preserves the force balance. See the
[droplet and jet cases](../validation/sphSurfaceTension/README.md).

Read `result().fluid_` by original particle ID. Each `FluidState` contains
`originalId_`, `position_` [m], `velocity_` [m/s], `density_` [kg/m³], and
`pressure_` [Pa]. Read `result().wallLoads_` by the owner index from
`bindLevelSetWall(...)`. Each `WallLoad` contains `force_` [N], `torque_`
[N·m] about `torqueCenter_` [m], `sampleTime_` [s], and `wallMotionTime_` [s].
`SPHCouplingResult` also reports `DEMEndpointTime_`, `acceptedTime_`, and
`positionCommitTime_` in seconds.

## Add a circular jet

After `setFluidConfig(...)`, add a nozzle in `configure()`. With 10 mm
spacing, the example injects 12 layers of 21 particles along +X. The total
supply is 252 particles. Leave space for the upstream buffer at negative X
when placing the outlet at the origin.

```cpp
fundem::FluidJet jet;
jet.outletCenter_ = {0, 0, 0};
jet.direction_ = {1, 0, 0};
jet.radius_ = 0.026;
jet.speed_ = 1;
jet.startTime_ = 0;
jet.duration_ = 0.12;
add(jet);
```

The center is on the outlet plane [m]. The solver normalizes the nonzero
direction. Radius [m], axial speed [m/s] and duration [s] must be positive.
Start time [s] is nonnegative and stays on the original fluid clock after
a restart. If the tank starts empty, the fluid frame has zero rows until
the first jet starts. All jets use the same fluid properties as the tank.

For spacing `dx` and smoothing length `h`, the solver clips a square lattice
to the circular section and injects `floor(jet.speed_ * jet.duration_ / dx)` complete
layers. The supply must cover at least one layer. Each particle has mass
`properties.referenceDensity_ * dx³`. The discrete mass flow is the number of section
points times `properties.referenceDensity_ * dx² * jet.speed_`. A small nozzle may require
finer spacing to approximate the circular area.

Leave room upstream for up to `ceil(2*h/dx) + 1` layers and keep the
inlet clear of walls and other inlets. The first layer starts half a
spacing behind the outlet. SPHinXsys applies its native `EmitterInflowConditionCK`
velocity constraint only to particles still in the inlet. FunDEMGamma releases
layer `j` (starting at zero) at `jet.startTime_ + (j + 0.5) * dx / jet.speed_` on the
fluid clock and supplies fresh particles upstream. This keeps the prescribed
release time independent of the next position update. The buffer counts
toward the prescribed supply.
The solver reserves space for the full supply at initialization.
It does not remove downstream particles. Include the flow path in the SPH domain.

`result().jetCount_` includes scheduled sources. Each `FluidState` retains
its `originalId_` and `jetIndex_` after sorting. Initial fluid has `jetIndex_ == -1`.
Filter out `isJetInlet_` rows to count only free particles. Jet frames add
`jet_index` and `is_jet_inlet` to the VTKHDF point data. The paired
`.fstart` files preserve the inlet schedule and active layers.

See the [jet validation cases](../validation/sphJet/README.md) for free
flight, plate impact, restart and staggered multiple jets.

## Coupling time and wall loads

The solver groups whole DEM steps within the estimated acoustic time limit.
Between exchanges, DEM keeps the last accepted wall reaction. When one DEM
step needs several acoustic steps, the final substep ends at the DEM endpoint.
The solver weights each force and torque by its substep duration and expresses
all torques about the same point before applying the average to the body.

Wall velocities come from the translation and rotation over the exchange
interval. The solver updates wall geometry and both neighbor lists together
at the start of an advection window. Wall speed includes the outermost rotating
sample. With zero reference speed, gravity also limits the initial window.

Read position at `positionCommitTime_` and velocity and density at
`acceptedTime_`. The reported pressure uses that same density and the native
equation of state. Frame time follows the DEM clock and can be ahead of
either fluid time. Repeated load timestamps in the CSV indicate a held reaction.

## Configure a coupled model

If your case lives in a separate CMake project, add the FunDEMGamma source
tree and link your executable to the coupling target. Select the CPU or GPU
build options in the build guide for your platform.

```cmake
add_subdirectory("/path/to/FunDEMGamma" fundemgamma)

add_executable(myCoupledCase myCoupledCase.cpp)
target_link_libraries(myCoupledCase PRIVATE FunDEMGamma::sphCoupling)
```

Include `"sph/solver/SPHDEMSolver.h"`, derive your case class from
`fundem::SPHDEMSolver`, and override `configure()`.

1. Select `setExecutionCpu(threads)` or `setExecutionGpu(0)`. Set the DEM domain, gravity, and time step
   with `setDomain(minimum, maximum)`, `setGravity(gravity)`, and
   `setTimeStep(dt)`. Set the run length in DEM steps with `addSteps(steps)`.
2. Define `FluidProperties` in the order spacing, smoothing length, reference
   density, sound speed, dynamic viscosity, and optional surface tension. Pass those properties, the
   SPH domain bounds, and the reference advection speed to
   `setFluidConfig({minimum, maximum, properties, referenceVelocity})`. Allow
   room in the SPH domain for the fluid and walls. The coupled backend uses
   a common set of these six properties for the entire fluid body. The optional
   fifth field of `FluidConfig`, `KernelCorrection::Linear`, enables linear kernel correction.
3. Add a jet as shown above, or supply initial fluid particles with
   `add(FluidParticleInput{position, velocity, mass, density, std::nullopt})`.
   `std::nullopt` uses the fluid defaults. For a uniform cubic lattice, the
   particle mass is the initial density times the cube of the spacing.
4. Create each `LevelSetParticle` using the existing DEM geometry and material
   interfaces. Add it to the solver and pass its **particle row** to
   `bindLevelSetWall(add(particle))`. Set infinite mass for a stationary wall.
   Call `setWallSampling(latticeOrigin, wallSpacing)` with the common wall spacing
   and world-space lattice corner. The solver samples the bound level-set
   geometry to create the SPH wall particles. For an infinite-mass wall
   with prescribed motion, call
   `bindLevelSetWall(row, true)`.
5. Call `setAnimationOutputIntervalSteps(interval)` for both fluid and rigid frames. Enable
   `setWallLoadOutputEnabled(true)` if you need force and torque histories.

In `main()`, construct your case, call `solver.configure()`, then call
`solver.run()`. `solver.result()` gives the last published fluid state and wall
reactions. The return value of `bindLevelSetWall(...)` indexes the reaction in
`result().wallLoads_`. The CSV uses the corresponding DEM `level_set_row`.
For diagnostics in a derived solver, `wallLoads()` returns just the latest
reactions in binding order without collecting the full fluid state. The
list is empty until the first accepted exchange.

## View coupled results

Use `setOutputDirectory(path)` before initialization to select a dedicated
directory for each run. The default is `output/` in the working directory.
**With HDF5, the first initialization clears this directory, including
unrelated files.** It preserves the last published checkpoint, any selected
input checkpoint and their companion files.

Animation and restart files require HDF5. The optional wall-load CSV also
works without HDF5.

| Path under `output/` | Contents |
| --- | --- |
| `animation/coupling.pvsm` | ParaView scene for synchronized fluid and rigid playback |
| `animation/frame_step_*.vtkhdf`, `animation/fluid/frame_step_*.vtkhdf` | Rigid geometry poses and fluid particle frames, indexed by DEM step |
| `restart.fstart` | Main fast-start archive with the DEM model and completed step |
| `restart.sph.<checkpoint_id>.fstart` | Companion with the SPH and wall coupling state for the same checkpoint |
| `diagnostics/wall_loads.csv` | Optional SPH force and torque on each bound level-set particle |

In ParaView 6 or later, choose **File → Load State** and select `output/animation/coupling.pvsm`
after the solver finishes.

The animation interval controls both frame sequences. The optional CSV
records available wall reactions at each completed DEM step, independently
of the frame interval. Until the first exchange the file may contain only
the column headings. Use `load_sample_time` for the time of the accepted
SPH reaction. The `level_set_row` column identifies the DEM particle.

## Continue a coupled run

Construct a fresh case with the application callbacks you want to use.
Call `loadFastStart(path)` with the main `restart.fstart` before adding any
model inputs. The solver opens the matching companion in the same directory
and restores the DEM model, SPH state and wall bindings. In `configure()`,
select the destination backend and a separate output directory. For example,
this resumes the checkpoint on GPU 0 for 1,000 DEM steps.

```cpp
void configure() override
{
    setExecutionGpu(0);
    setOutputDirectory("continued");
    loadFastStart("output/restart.fstart");
    addSteps(1000);
}
```

Use `setExecutionCpu(threads)` for a host run. Call `configure()` and `run()`
as for a new case. The same pair of files works in both directions. The
loader restores the native particle order and the open advection window,
including previous capillary forces and any held reaction. Jet release
times stay on the original physical clock, including for a checkpoint
written before the first layer enters an empty domain.

To change wall-load logging on restart, call `setWallLoadOutputEnabled()`
**after** `loadFastStart()` and before initialization. Otherwise the saved
logging setting applies.

The new DEM run starts at step and time zero. The checkpoint records the
source DEM step and time, and the SPH backend shifts its internal times to
keep the same fluid phase relative to the new DEM time origin.

When copying or moving a coupled checkpoint, keep both files together and keep
the companion's filename. A new successful run publishes a matching pair and
replaces the previous output checkpoint. For version 2 archives with inline
SPH state, pass the existing archive path directly, including legacy filenames.
