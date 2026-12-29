# DEM configuration reference

<a id="configuration-api"></a>

Implement `configure()` in a class derived from
[`fundem::DEMSolver`](../src/solver/DEMSolver.h). From `main()`, construct the
case, call `configure()`, then call `run()`. Follow the
[C++ case setup guide](Model-Setup.md) for a complete minimal program.

Use SI units. Positions, linear and angular velocities, and applied loads
are in world coordinates unless a row specifies another frame.
[Documentation index](README.md) · [SPH–DEM configuration](SPHDEM-Configuration.md)

- [Solver settings](#solver) · [GPU execution](#continuous-gpu-execution) · [Callbacks](#gpu-callbacks)
- [Contact search and periodic boundaries](#contact-search-caches)
- [Output settings and configuration locks](#output-settings-and-configuration-locks)
- [Registration order and row indices](#registration-order-and-row-indices)
- [Materials and contact laws](#materials)
- [Level-set geometry](#level-set-geometry)
- [Particles](#particles)
- [Bonds](#bonds)
- [Animation output fields](#animation-output-fields)
- [Common input types](#common-input-types)

## Solver

Choose one way to advance the case after `configure()`.

- **Automatic** — Call `run()`. It handles initialization, stepping and
  finalization. With HDF5 and at least one step to advance, it schedules
  animation frames and writes the final checkpoint.
- **Manual** — Call `initialize()`, advance with the protected `step()`
  method in your derived solver, then call `finalize()`. See the
  [manual loop](#manual-stepping) for the output differences.

The solver's configuration setters, table accessors and `add()` overloads are protected.
`configure()`, `loadFastStart()`, `initialize()`, `finalize()`, `run()` and
`state()` are public. See [DEMSolver.h](../src/solver/DEMSolver.h).

| Setter or action | Getter | Use |
| --- | --- | --- |
| `setExecutionCpu(int cpuThreadCount)` | `executionMode()` | CPU is the default. Pass a positive thread count to set OpenMP parallelism when available. |
| `setExecutionGpu(int gpuDeviceId)` | `executionMode()` | Select a zero-based CUDA device. Standalone DEM `run()` advances continuously on the GPU. |
| `setExecutionHybrid(int cpuThreadCount, int gpuDeviceId)` | `executionMode()` | Select a visible CUDA device for sphere integration and contacts involving spheres. The CPU integrates level-set particles and handles level-set–level-set contacts. |
| `setDomain(const Vec3& minimumBoundary, const Vec3& maximumBoundary)` | `minimumBoundary()`, `maximumBoundary()` | Set finite search bounds [m] with minimum ≤ maximum on each axis. A periodic axis needs positive length. These bounds do not create physical walls. |
| `setPeriodicAxes(bool periodicX, bool periodicY, bool periodicZ)` | | Enable periodic images per axis. All three axes default to off. |
| `setGravity(const Vec3& gravity)` | `gravity()` | Set gravity [m/s²]. The default is `(0, 0, −9.81)`. |
| `setTimeStep(Real timeStep)` | `timeStep()` | Set a positive finite DEM time step [s]. The default is `1e-6` s. |
| `setSphereSphereVerletSkin(Real particleVerletSkin)` | | Set the sphere-pair candidate skin [m]. The default of zero uses the direct search. Rebuild when the sum of the two largest center displacements of distinct spheres reaches the skin. |
| `setSphereLevelSetVerletSkin(Real particleVerletSkin)` | | Set the sphere–level-set candidate skin [m]. Zero selects direct search by default. Rebuild when the largest sphere displacement plus the largest level-set center displacement reaches the skin. |
| `setLevelSetParticleVerletSkin(Real particleVerletSkin, Real surfaceNodeVerletSkin)` | | Override the automatic LevelSetParticle Verlet buffers with finite nonnegative particle-pair and surface-node distances [m]. Pass `(0, 0)` to disable both caches. A positive particle buffer with a zero node buffer enables pair caching alone. A positive node buffer requires a positive particle buffer. Explicit values must satisfy the periodic search reach check. |
| `addSteps(std::size_t stepCount)` | `stepIndex()`, `totalSteps()`, `time()` | Set the stopping step to the current step plus `stepCount`. A second call recomputes the stopping step from the current step. |
| `setOutputDirectory(const std::string& directory)` | `outputDirectory()` | Set the output root for visualization, checkpoints and time series. The default is `output/`. |
| `loadFastStart(const std::filesystem::path& path)` | `stepIndex()`, `time()`, `timeStep()` | With HDF5, restore the saved model, state and time step into a fresh solver. The new run starts at step and time zero. Set execution and output options, then schedule steps with `addSteps(n)`. |
| `setAnimationOutputIntervalSteps(std::size_t intervalSteps)` | `animationOutputIntervalSteps()` | Set the interval between animation frames in positive steps. |
| `setAnimationOutputFields(const AnimationOutputFields& extraFields)` | | Replace the selection of optional animation columns. |

<a id="gpu-step-batches"></a>

### Continuous GPU execution

GPU and Hybrid builds require CUDA Toolkit 12.0 or newer. Every GPU contact
search uses CUDA Device Graph Launch. Call `setExecutionGpu(0)` in
`configure()` to select the first GPU. For standalone DEM, `run()` advances
on the GPU to the next scheduled animation frame or the final step.
Without HDF5 the target is always the final step.

For example, with output every 100 steps, a 250-step run from zero advances
to steps 100, 200 and 250. Frames are written at steps 0, 100 and 200.
The GPU sizes the active lists after each scan. If a reservation is exhausted,
the solver automatically grows storage and resumes at contact search. No
motion, spring update or bond evolution is repeated.

CPU, Hybrid and coupled SPH–DEM runs call virtual `step()` once per DEM
step. This also applies to SPH–DEM on the GPU.

For an interactive pure DEM GPU session, a derived solver can call
`advanceGpuSteps(targetStepIndex, shouldYield)` between `initialize()`
and `finalize()`. The target is an absolute step within the configured run.
The optional host predicate should return promptly. A request stops the
graph at a complete step. Read `stepIndex()` to determine the actual progress
before continuing or calling `step()`. The caller is responsible for scheduling output.

`applyStepEndpointGpu(evaluationStepDevice, stream)` records optional
kernels after the final velocity update of each continuous GPU step.
Use it for endpoint constraints or per-step device observations. It runs
before the device advances its clock. Explicit step overrides handle
their own endpoint work after `DEMSolver::step()`.

#### GPU callbacks

Override either callback once for initialization, explicit `step()` and
continuous GPU `run()`.

| Callback | When its kernels execute |
| --- | --- |
| `applyPrescribedMotionGpu` | Before contact search |
| `applyExternalLoadsGpu` | After contact and bond assembly, before coupled loads |

The GPU step argument is `const std::size_t* evaluationStepDevice`. Pass it
to a kernel on the supplied stream. Read `*evaluationStepDevice` inside
the kernel. A new run evaluates the initial loads at step 0 and advances to
step 1. An in-memory continuation initializes at its current step. A case
loaded from `checkpoint/restart.fstart` starts again at zero. CPU and Hybrid
callbacks receive the step by value.

Standalone DEM captures the kernels for continuous GPU execution. The GPU
updates the index on each step. The host callback runs during capture and
may run again after storage growth. Avoid host-side time calculations,
counters, transfers or synchronization inside a callback that will be
captured. Allocate scratch space before capture and use the pointers
provided on each call.
See the [device graph requirements](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-c-programming-guide/index.html#device-graph-requirements).

### Manual stepping

If you need a host decision or a `step()` override on every step, use this
loop inside your derived DEM solver after configuration in place of `run()`.

```cpp
initialize();
while (stepIndex() < totalSteps())
{
    step();
}
finalize();
```

Each explicit `step()` invokes the callbacks on the host. In an HDF5 build,
`initialize()` still writes the initial frame at step zero when steps are
scheduled. The manual loop skips the later scheduled frames and the final
`checkpoint/restart.fstart` archive that `run()` would write.

[Graph execution and capacity recovery](design/Solver-Workflow.md#continuous-gpu-execution)

### Contact search caches

A Verlet skin is an extra distance used to collect nearby candidates. It does
not increase physical overlap. Configure each cache independently before
initialization.
Use finite, nonnegative skins. Each enabled periodic axis must accommodate the
buffered reach of every eligible pair. Start with direct search when choosing a
skin. A larger skin reduces rebuild frequency but can increase the number of
candidates checked every step.

For a mixed model, `setSphereLevelSetVerletSkin(0.0005)` adds a 0.5 mm buffer
to the sphere–level-set search. This caches particle indices only. Rotation
does not change a shape's bounding sphere. Each candidate still uses the current
relative position, orientation and signed-distance field. Prescribed translation
of a fixed wall counts toward the rebuild distance.

When `setLevelSetParticleVerletSkin()` is omitted, the solver sizes both
level-set buffers at each initialization. The particle buffer is 5% of the
smallest mobile level-set particle's equivalent-sphere diameter. A geometry
without solid volume uses twice its surface-node bounding radius. The node
buffer is half the smaller of the effective particle buffer and the smallest
SDF grid spacing among possible query targets, including fixed walls. The
solver shortens automatic buffers as needed to keep the search reach below
half of each enabled period. Cases without an eligible level-set pair use
zero buffers in automatic mode.

Set `GeometryInput::setVerletEnvelopeAxis(LevelSetVerletEnvelopeAxis::X)`
before adding a rotating wall geometry to select a conservative search envelope
around its local X axis through the geometry origin. The Y and Z axes are
available as well. The default is `LevelSetVerletEnvelopeAxis::None`.
Verlet search uses the envelope for infinite-mass LevelSetParticle walls.
Translation and axis tilt still consume the buffer. Every contact uses the
current wall pose, original signed-distance field and wall velocity.
Fast-start files save the selected axis and rebuild the envelope from the grid.
When spheres are present, the same axis also defines a separate sphere-center
search envelope up to the largest configured sphere radius.
The solver builds its candidate caches from the current model at initialization,
including after a checkpoint load. Configure the skin for each new solver.

Before a run with periodic boundaries, size each periodic domain axis so
that the maximum contact-search reach is strictly less than half its length.
The solver considers distinct particles with at least one mobile body. It
adds the active buffer to the reach of each eligible pair type. For two
spheres of radii 0.10 m and 0.20 m in a 0.70 m period, a 0.01 m skin gives
0.31 m and passes. A 0.06 m skin gives 0.36 m and fails.
A level-set target contributes its conservative search radius. For two level-set
particles, the master contributes its surface-node bounding radius and
the larger of the two active buffers applies.
For models containing spheres and level-set geometry, build the signed-distance
grid with enough padding to satisfy the [sphere-query boundary requirement](#level-set-geometry).
[Contact search](design/Solver-Workflow.md#contact-detection)

### Output settings and configuration locks

**Use a dedicated output folder.** With HDF5, the first initialization
[clears its contents except for protected checkpoints](Model-Setup.md#continue-from-a-fast-start-archive).

For a standalone DEM run with HDF5, paths are relative to the output folder.

| Path | Contents |
| --- | --- |
| `visualization/scene.pvsm` | ParaView state file for playback |
| `visualization/dem/geometry.vtkhdf` | Shared geometry for the level-set particles |
| `visualization/dem/step_<step>.vtkhdf` | Particle, contact and bond data at the recorded step |
| `checkpoint/restart.fstart` | Final solver state for continuation |

Frame names use the global DEM step padded to at least 12 digits, for example
`step_000000000050.vtkhdf` at step 50. Cases that record additional time
histories can write them under `time_series/`. See the
[coupled output layout](SPHDEM-Configuration.md#view-coupled-results) for SPH data.

The ParaView state file stores the original data paths. If you move the
results, copy the entire `visualization/` folder. When loading the state,
choose **Search files under specified directory** and select the copied
`visualization/` folder.

The animation interval defaults to 1,000,000 steps. The first successful
initialization fixes execution settings, output settings, all domain bounds
and the periodic axes. Loading a checkpoint immediately fixes the restored
periodic axes and their bounds. The bounds on other axes can be changed before
the first successful initialization.
[Solver lifecycle](design/Solver-Workflow.md#solver-framework) · [Fast-start format](design/Solver-Workflow.md#fast-start-archives)

### Registration order and row indices

The model owns a copy of each registered input. Use row IDs returned from
the same solver. Set properties on a local object and then register it.

| Register in this order | Calls on the solver | Read an existing input |
| --- | --- | --- |
| Particle and bond materials | `add(const ParticleMaterial&)`, `add(const BondMaterial&)` | `particleMaterials().host(row)`, `bondMaterials().host(row)` |
| Contact laws for existing particle material pairs | `add(const LinearContactMaterial&)`, `add(const LevelSetContactMaterial&)` | Keep a local copy to inspect the configured values. |
| Level-set shapes | `add(const GeometryInput&)` | `geometries().geometry(row)` for grid and mass properties. |
| Bound particles | `add(const Sphere&)`, `add(const LevelSetParticle&)` | `spheres().host(row)`, `levelSetParticles().host(row)` |
| Bonds between existing particles | `add(const Bond&)` | The return value is a row in that bond's interaction batch. |

`add(const GeometryInput&)` returns an `int` geometry index. The other DEM
registration methods return `std::size_t` indices. A contact-law index belongs
to its material-pair table. `size()` on the borrowed tables returns a row count.
The solver also uses these const table accessors as binding arguments for
particle, contact-law, and bond setters.

For ongoing prescribed motion, override `applyPrescribedMotionCpu(...)`.
For persistent force or torque, override `applyExternalLoadsCpu(...)`. The
corresponding GPU and Hybrid callbacks follow the same order. For the
device step argument, see [GPU callbacks](#gpu-callbacks).
These hooks are part of run-time load and motion evaluation. In the CPU
load callback, `sphereStates[i].force_` refers to the force on sphere `i`.
Use `sphereStates[i].force_.x` to access its x component.
[Callback declarations](../src/solver/DEMSolver.h) · [Solver workflow](design/Solver-Workflow.md#solver-framework)

## Materials

Configure these `fundem` classes with SI values and register each record with
the matching `DEMSolver::add(...)` overload while the model is
being configured. `add(...)` returns a `std::size_t` row index. Add each
`ParticleMaterial` before a particle or contact pair references it. Add each
`BondMaterial` before assigning it to a bond. The solver exposes the read-only
tables through `particleMaterials() const noexcept` and
`bondMaterials() const noexcept`, returning `const ParticleMaterialStorage&`
and `const BondMaterialStorage&`, respectively. Use `host(row)` on either table
to read a registered material. The solver stores a copy at `add(...)`.
[Solver declarations](../src/solver/DEMSolver.h)

The setters below return `void`. Scalar and Boolean setters are `noexcept`.
Getters and `isValid()` are `const noexcept`. The two contact-pair setters
check their material indices immediately, and registration checks the entire
material through `isValid()`.

### `ParticleMaterial`

Defines mass density and elastic properties for spheres and level-set
particles. Density is used when assigning particle mass from the material.
The elastic properties enter the default Hertz–Mindlin law for sphere
contacts. Set positive density and Young's modulus before adding the record.
[ParticleMaterial.h](../src/material/types/ParticleMaterial.h)

| Setter | Getter | Meaning and valid range |
| --- | --- | --- |
| `setDensity(Real)` | `Real density()` | Mass density [kg/m³], finite and greater than zero. |
| `setYoungModulus(Real)` | `Real youngModulus()` | Young's modulus [Pa], finite and greater than zero. |
| `setPoissonRatio(Real)` | `Real poissonRatio()` | Dimensionless Poisson's ratio in `(-1, 0.5)`, default `0`. |
| | `bool isValid()` | Checks all three values before registration. |

### `BondMaterial`

Defines the elastic and fracture properties shared by bonds. Fracture starts
disabled. Call `setFractureEnabled(true)` before
`setStiffnessSofteningEnabled(true)`. Disabling fracture clears the softening
mode, and disabling softening alone keeps fracture active. Re-enabling
fracture while it is already active preserves the selected mode.
[BondMaterial.h](../src/material/types/BondMaterial.h)

| Setter | Getter | Meaning and valid range |
| --- | --- | --- |
| `setYoungModulus(Real)` | `Real youngModulus()` | Bond Young's modulus [Pa], finite and greater than zero. |
| `setPoissonRatio(Real)` | `Real poissonRatio()` | Dimensionless Poisson's ratio in `(-1, 0.5)`, default `0`. |
| `setCohesion(Real)` | `Real cohesion()` | Shear strength at zero normal stress [Pa]. |
| `setTensileStrength(Real)` | `Real tensileStrength()` | Tensile strength for damage initiation [Pa]. |
| `setInternalFrictionCoefficient(Real)` | `Real internalFrictionCoefficient()` | Finite, nonnegative internal friction coefficient. |
| `setInternalFrictionAngle(Real)` | `Real internalFrictionAngle()` | Internal friction angle [rad] in `[0, π/2)`. The setter stores its tangent and the getter computes the angle from the stored coefficient. |
| `setModeICriticalEnergy(Real)` | `Real modeICriticalEnergy()` | Critical energy release rate for opening [J/m²], finite and nonnegative. |
| `setModeIICriticalEnergy(Real)` | `Real modeIICriticalEnergy()` | Critical energy release rate for shear [J/m²], finite and nonnegative. |
| `setModeMixityExponent(Real)` | `Real modeMixityExponent()` | Positive, finite Benzeggagh–Kenane mixed-mode exponent, default `1.75`. |
| `setFractureEnabled(bool)` | `bool isFractureEnabled()` | Enables strength-based fracture. With fracture enabled, cohesion and tensile strength must both be finite and positive. Otherwise they may be zero. |
| `setStiffnessSofteningEnabled(bool)` | `bool isStiffnessSofteningEnabled()` | Selects progressive stiffness loss while fracture is active. With softening enabled and both critical energies zero, the bond breaks at damage onset. |
| | `bool isValid()` | Checks the stored properties and the selected fracture mode. |

`setInternalFrictionCoefficient(...)` and `setInternalFrictionAngle(...)`
write the same property. The last call determines its value. An out-of-range
angle gives an invalid material.
[Bond material implementation](../src/material/types/BondMaterial.cpp)

### Contact material pairs

Choose the law by the two particle types. A material pair can have **both**
records when the same material is used for spheres and level-set particles.

| Particle types | Contact material | Behavior if omitted |
| --- | --- | --- |
| Sphere–sphere or sphere–level set | [`LinearContactMaterial`](#linearcontactmaterial) | Hertz–Mindlin stiffness, zero friction and damping |
| Two level-set particles | [`LevelSetContactMaterial`](#levelsetcontactmaterial) | Zero stiffness, friction and damping. Set a positive normal stiffness per unit area to resist penetration. |

Both contact classes use
`setParticleMaterialIndices(const ParticleMaterialStorage&, int, int)`.
Pass `particleMaterials()` and the two registered material indices. The setter
accepts either order, including equal indices, stores them in ascending
order, and throws `std::out_of_range` for an invalid index.
`int firstParticleMaterialIndex()` and `int secondParticleMaterialIndex()`
read those indices. Both return `-1` before the pair is bound.

Add the contact record after binding its pair. The returned index belongs to
the contact table. Adding another record of the same contact class for the
same unordered pair replaces the entire previous record. The two contact
tables are independent.
[Linear contact table](../src/material/storage/LinearContactMaterialStorage.cpp) ·
[Level-set contact table](../src/material/storage/LevelSetContactMaterialStorage.cpp)

For either law, `setRestitutionCoefficient(Real)` converts normal restitution
in `[0, 1]` to the stored dimensionless damping ratio read by
`dissipationCoefficient()`. `setDissipationCoefficient(Real)` sets that ratio
directly. The last call determines the value used when prescribed dashpots
are disabled. Restitution `1` gives zero damping ratio, restitution `0` gives
one, and out-of-range restitution makes the record invalid.

### `LinearContactMaterial`

Configures sphere–sphere and sphere–level-set contacts. The default uses
Hertz–Mindlin stiffness derived from particle elasticity and contact
geometry. Call `setStiffnessEnabled(true)` to use the four prescribed spring
stiffnesses. Call `setDashpotDampingEnabled(true)` to use the four prescribed
dashpots. When this switch is false, the solver computes dashpots from the
dissipation coefficient, effective mass, and active stiffnesses.
[LinearContactMaterial.h](../src/material/types/LinearContactMaterial.h)

| Setter | Getter | Meaning |
| --- | --- | --- |
| `setNormalStiffness(Real)` | `Real normalStiffness()` | Normal spring stiffness [N/m]. |
| `setSlidingStiffness(Real)` | `Real slidingStiffness()` | Sliding spring stiffness [N/m]. |
| `setRollingStiffness(Real)` | `Real rollingStiffness()` | Length-scaled rolling spring stiffness [N/m]. |
| `setTorsionalStiffness(Real)` | `Real torsionalStiffness()` | Length-scaled torsional spring stiffness [N/m]. |
| `setNormalDampingCoefficient(Real)` | `Real normalDampingCoefficient()` | Normal dashpot [N·s/m]. |
| `setSlidingDampingCoefficient(Real)` | `Real slidingDampingCoefficient()` | Sliding dashpot [N·s/m]. |
| `setRollingDampingCoefficient(Real)` | `Real rollingDampingCoefficient()` | Length-scaled rolling dashpot [N·s/m]. |
| `setTorsionalDampingCoefficient(Real)` | `Real torsionalDampingCoefficient()` | Length-scaled torsional dashpot [N·s/m]. |
| `setSlidingFrictionCoefficient(Real)` | `Real slidingFrictionCoefficient()` | Dimensionless sliding friction. |
| `setRollingFrictionCoefficient(Real)` | `Real rollingFrictionCoefficient()` | Dimensionless rolling friction. |
| `setTorsionalFrictionCoefficient(Real)` | `Real torsionalFrictionCoefficient()` | Dimensionless torsional friction. |
| `setDissipationCoefficient(Real)`, `setRestitutionCoefficient(Real)` | `Real dissipationCoefficient()` | Stored dimensionless damping ratio. |
| `setStiffnessEnabled(bool)` | `bool isStiffnessEnabled()` | Selects prescribed stiffnesses when true. Default `false`. |
| `setDashpotDampingEnabled(bool)` | `bool isDashpotDampingEnabled()` | Selects prescribed dashpots when true. Default `false`. |
| | `bool isValid()` | Requires a bound pair and finite, nonnegative stored coefficients. |

The getters report stored coefficients even when the corresponding switch
is off. Rolling and torsional spring deformations are measured in metres.
The solver converts relative angular velocity to linear speed using the
effective radius for rolling and twice that radius for torsion. It uses the
same lengths to convert the resulting forces to torques. The effective
radius is `r₁r₂/(r₁ + r₂)` for two spheres and the sphere radius for a
sphere in contact with a level-set particle.

### `LevelSetContactMaterial`

Configures nodal contacts between two level-set particles. Multiplying a
stiffness per unit area [N/m³] by the master node's tributary area [m²]
gives the nodal stiffness [N/m]. For a penetrating node with area `Aᵢ`,
the nodal effective mass is `m_eff Aᵢ / A₊`, where `m_eff` is the pair's
effective mass and `A₊` sums the areas of nodes with positive overlap. Nodes at zero overlap carry
no load.

By default, the solver computes each nodal damping coefficient from the
damping ratio, nodal effective mass and nodal stiffness. With
`setDashpotDampingEnabled(true)`, the solver distributes the prescribed
pair coefficients using the same area fractions as for the effective mass.
[LevelSetContactMaterial.h](../src/material/types/LevelSetContactMaterial.h)

| Setter | Getter | Meaning |
| --- | --- | --- |
| `setNormalStiffnessPerUnitArea(Real)` | `Real normalStiffnessPerUnitArea()` | Normal stiffness per tributary area [N/m³]. |
| `setTangentialStiffnessPerUnitArea(Real)` | `Real tangentialStiffnessPerUnitArea()` | Tangential stiffness per tributary area [N/m³]. |
| `setNormalDampingCoefficient(Real)` | `Real normalDampingCoefficient()` | Normal pair dashpot [N·s/m]. |
| `setTangentialDampingCoefficient(Real)` | `Real tangentialDampingCoefficient()` | Tangential pair dashpot [N·s/m]. |
| `setTangentialFrictionCoefficient(Real)` | `Real tangentialFrictionCoefficient()` | Dimensionless tangential friction. |
| `setDissipationCoefficient(Real)`, `setRestitutionCoefficient(Real)` | `Real dissipationCoefficient()` | Stored dimensionless damping ratio. |
| `setDashpotDampingEnabled(bool)` | `bool isDashpotDampingEnabled()` | Selects prescribed pair dashpots when true. Default `false`. |
| | `bool isValid()` | Requires a bound pair and finite, nonnegative stored coefficients. |

## Level-set geometry

A level-set representation describes the geometry of an irregular particle
or wall using a signed-distance field (SDF) in local coordinates. The zero
level set is the surface. The field is negative inside the solid and
positive outside. For contact between two level-set particles, the solver
samples one particle's field at surface nodes of the other.

In `configure()`, build or populate a `fundem::GeometryInput`. Calling
`add(geometry)` copies the shape into solver storage and returns its
`int` index. Register the particle material, then bind each
`LevelSetParticle` with
`setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, particleMaterialIndex)`.
Set the pose and call `add(particle)`. Particles that share a geometry
retain independent poses. [Solver configuration API](../src/solver/DEMSolver.h) · [LevelSetParticle](../src/particle/types/LevelSetParticle.h)

### Building a shape

`fundem::myLevelsetGeometry` derives from `GeometryInput` and provides the signed-distance grid builder. Built-in shapes and generators are in `fundem::levelset`. Distances, coordinates and dimensions use metres. [Shape declarations](../src/geometry/types/myLevelsetGeometry.h)

| Method | Behavior |
| --- | --- |
| `buildLevelsetGrid(int intervalCountOnLongestAxis)` | Derives grid spacing from the longest sampling extent divided by a positive interval count. Uses the shape's default mode and at least two padding nodes per side. |
| `buildLevelsetGrid(int intervalCountOnLongestAxis, bool isFixed)` | Same resolution and padding, with explicit fixed or movable mode. |
| `buildLevelsetGrid(Real sdfGridSpacing, int paddingNodeCountPerSide = 2)` | Uses a finite positive spacing and nonnegative padding, in the shape's default mode. |
| `buildLevelsetGrid(Real sdfGridSpacing, int paddingNodeCountPerSide, bool isFixed)` | Uses explicit spacing, padding and mode. |
| `centroidOffset() const` | Returns the centroid of a movable shape in source coordinates [m]. A fixed build returns zero. |

The builder samples the signed-distance field and surface. Fixed mode preserves the source frame and sets volume and unit-density inertia to zero. Movable mode integrates those properties and shifts the grid origin and surface nodes into the centroidal frame. The particle's `setPosition` then locates that centroid in world coordinates. To retain the original placement of an imported movable shape, include the rotated `centroidOffset()` in the particle position. A successful shape or surface-resolution change clears the generated samples, so call `buildLevelsetGrid` again before a new registration. [Grid and mass integration](../src/geometry/types/myLevelsetGeometry.cpp)

`myLevelsetGeometry` can also be subclassed. Implement `samplingBounds(Vec3& minimumSamplingPosition, Vec3& maximumSamplingPosition) const`, `evaluateSignedDistance(const Vec3& position) const`, and `sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real sdfGridSpacing) const`. The bounds must be finite and have positive extent on each axis. The distance query receives source-frame positions and may run concurrently. `sampleSurface` fills initially empty vectors with source-frame positions and local triangle indices. Override `isFixedByDefault() const noexcept` to change the default build mode. Call `clearBuiltGeometry()` after changing the source parameters. [Custom builder interface](../src/geometry/types/myLevelsetGeometry.h)

### Shape constructors and parameters

The following tables give the parameterized constructors and shape-specific setters and getters. `TriangleMesh` has an empty constructor for `loadOBJ`. The concrete polyhedra and curved solids also expose an empty constructor and can be configured with their `setParameter` before building. [Shape API](../src/geometry/types/myLevelsetGeometry.h)

| Type and constructor | Shape-specific methods and parameters |
| --- | --- |
| `TriangleMesh(std::vector<Vec3> positions, std::vector<SurfaceTriangle> triangles)` | `loadOBJ(const std::string& fileName)` loads a closed mesh. OBJ polygon faces must be convex and planar. `refineSurfaceMesh()` splits each source triangle once with shared edge midpoints. The constructor validates closed connectivity and orients each connected shell outward. |
| `PlaneWall(const Vec3& outwardNormal, Real sideLength)` | `setParameter(const Vec3& outwardNormal, Real sideLength)` sets the normal direction and full side length of the square surface patch. The field is the distance to its supporting plane and is negative behind the normalized outward normal. |
| `BoxWall(const Vec3& dimensions)` | `setParameter(const Vec3& dimensions)` and `dimensions() const` set and return the three full side lengths of a closed rectangular solid. |
| `BoxParticle(const Vec3& dimensions)` | Inherits `BoxWall` dimensions and methods. `setTargetSurfaceSpacing(Real targetSurfaceSpacing)` sets the positive face sampling spacing, which follows the SDF grid by default. `meanSurfaceNodeArea() const` returns the analytic surface area divided by the number of built nodes [m²], or zero when there are none. |
| `CylinderWall(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real radius)` | `setParameter(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real radius)` sets distinct cap centers and a positive radius. `setCircumferentialSegments(int circumferentialSegmentCount)` sets the number of edges along each rim. The default is 360 and the minimum is 3. |
| `ConeWall(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real bottomRadius, Real topRadius)` | `setParameter(const Vec3& bottomCapCenter, const Vec3& topCapCenter, Real bottomRadius, Real topRadius)` sets a capped frustum. Centers must be distinct and radii nonnegative, with at least one positive. One zero radius gives an apex. `setCircumferentialSegments(int circumferentialSegmentCount)` sets the rim count. The default is 360 and the minimum is 3. |

`PlaneWall`, `BoxWall`, `CylinderWall` and `ConeWall` build fixed by default. `BoxParticle`, `TriangleMesh`, the polyhedra and the curved solids build movable by default. [Build defaults](../src/geometry/types/myLevelsetGeometry.cpp)

The `ConvexPolyhedron` base provides `setTargetSurfaceSpacing(Real targetSurfaceSpacing)`. Set the shape parameters first. This positive length specifies the largest requested surface edge for refinement and defaults to the grid spacing. For custom subclasses, the protected `setPolyhedron(std::vector<Vec3> vertices, std::vector<SurfaceTriangle> triangles)` assigns a closed convex boundary. The regular prism axis is local Z. A prism's `circumradius` is measured from the cross-section center to a vertex. [Polyhedra API](../src/geometry/types/myLevelsetGeometry.h)

| Type and constructor | Shape setter and dimensions |
| --- | --- |
| `RegularPolygonPrism(Real circumradius, Real height, int sideCount)` | `setParameter(Real circumradius, Real height, int sideCount)`. `sideCount` is the number of sides in the regular cross-section. |
| `HexagonalPrism(Real circumradius, Real height)` | `setParameter(Real circumradius, Real height)`. Regular hexagonal cross-section. |
| `TriangularPrism(Real circumradius, Real height)` | `setParameter(Real circumradius, Real height)`. Equilateral triangular cross-section. |
| `Tetrahedron(Real circumradius)` | `setParameter(Real circumradius)`. Center-to-vertex distance. |
| `Dodecahedron(Real circumradius)` | `setParameter(Real circumradius)`. Center-to-vertex distance. |
| `Icosahedron(Real circumradius)` | `setParameter(Real circumradius)`. Center-to-vertex distance. |
| `Octahedron(const Vec3& halfLengths)` | `setParameter(const Vec3& halfLengths)`. The six vertices lie at the corresponding positive and negative distances on the coordinate axes. |
| `Pyramid(Real baseSizeX, Real baseSizeY, Real height)` | `setParameter(Real baseSizeX, Real baseSizeY, Real height)`. Full base lengths and perpendicular height. |

| Type and constructor | Shape-specific methods and parameters |
| --- | --- |
| `Sphere(Real radius)` | `setParameter(Real radius)`, `radius() const`, `setSurfaceSubdivisionCount(int subdivisionCount = 4)`. This is the level-set builder `fundem::levelset::Sphere`. The separate `fundem::Sphere` type configures a DEM sphere particle directly. |
| `Superellipsoid(Real semiAxisX, Real semiAxisY, Real semiAxisZ, Real equatorialExponent, Real polarExponent)` | `setParameter(Real semiAxisX, Real semiAxisY, Real semiAxisZ, Real equatorialExponent, Real polarExponent)` and `setSurfaceSubdivisionCount(int subdivisionCount = 4)`. Positive semi-axes are lengths and positive exponents are dimensionless. The equatorial exponent applies in the XY plane. |
| `CutSphere(Real radius, Real cutPlaneZ)` | `setParameter(Real radius, Real cutPlaneZ)` and `setTargetSurfaceSpacing(Real targetSurfaceSpacing)`. Keeps the part at local `z <= cutPlaneZ`, with a flat cap. Requires `-radius < cutPlaneZ < radius`. |
| `Link(Real centerlineBendRadius, Real tubeRadius, Real straightSectionLength)` | `setParameter(Real centerlineBendRadius, Real tubeRadius, Real straightSectionLength)` and `setTargetSurfaceSpacing(Real targetSurfaceSpacing)`. The tube follows a stadium in the XY plane. The bend radius must exceed the positive tube radius, and the straight length can be zero. |
| `Torus(Real majorRadius, Real tubeRadius)` | `setParameter(Real majorRadius, Real tubeRadius)` and `setTargetSurfaceSpacing(Real targetSurfaceSpacing)`. The major radius measures to the centerline in the XY plane and must exceed the positive tube radius. |
| `Capsule(Real radius, Real cylinderLength)` | `setParameter(Real radius, Real cylinderLength)` and `setTargetSurfaceSpacing(Real targetSurfaceSpacing)`. The cylinder lies along Z. The full tip-to-tip length is `cylinderLength + 2 * radius`. A zero cylinder length gives a sphere. |

`Sphere` and `Superellipsoid` choose surface subdivisions from the grid spacing unless set explicitly. The explicit count can be 0 through 8. Calling the setter with no argument selects 4. The four remaining curved solids accept a finite positive `targetSurfaceSpacing` and follow the grid spacing by default. [Curved shapes](../src/geometry/types/myLevelsetGeometry.cpp)

Two overloads generate a seeded, star-shaped `std::unique_ptr<TriangleMesh>`. The offsets are radial lengths in metres. Build the returned mesh before registering it with `add(*mesh)`. [Mesh generators](../src/geometry/types/myLevelsetGeometry.h)

```cpp
std::unique_ptr<TriangleMesh> makeRandomShape(
    Real radius, Real minimumRadialOffset, Real maximumRadialOffset,
    int subdivisionLevel = 3, std::uint64_t seed = 0);
std::unique_ptr<TriangleMesh> makeRandomShape(
    const Vec3& semiAxes, Real equatorialExponent, Real polarExponent,
    Real minimumRadialOffset, Real maximumRadialOffset,
    int subdivisionLevel = 3, std::uint64_t seed = 0);
```

### Supplying a custom signed-distance grid

Use `GeometryInput` directly when a grid and surface samples are already available. Assemble the following fields before adding the input to the solver. Array setters replace their entire corresponding vectors. [GeometryInput](../src/geometry/types/GeometryInput.h)

| Setter | Getter | Input |
| --- | --- | --- |
| `setGrid(const Vec3& sdfGridOrigin, const FixedArray<int, 3>& sdfGridNodeCountsPerAxis, Real sdfGridSpacing)` | `gridOrigin()`, `gridNodeCountsPerAxis()`, `gridSpacing()` | Local position of the first node [m], node counts in X/Y/Z order, and a single positive uniform spacing [m]. Each axis requires at least two nodes. |
| `setSignedDistances(std::vector<Real> signedDistances)` | `signedDistances()` | One finite value [m] per grid node, negative in the solid, zero on the surface and positive outside. |
| `setSurfaceNodes(std::vector<SurfaceNode> surfaceNodes)` | `surfaceNodes()` | Local positions on the surface with positive area weights. A level-set particle acting as master needs surface nodes to sample the other shape. |
| `setSurfaceTriangles(std::vector<SurfaceTriangle> surfaceTriangles)` | `surfaceTriangles()` | Zero-based indices into this geometry's surface-node vector. Use outward winding for a closed surface mesh. |
| `setVolume(Real volume)` | `volume()` | Solid volume [m³]. Use zero with zero inertia for an infinite-mass geometry. |
| `setUnitDensityInertiaTensor(const Mat3& unitDensityInertiaTensor)` | `unitDensityInertiaTensor()` | Centroidal inertia per unit density [m⁵] in the geometry frame. For positive volume it must be symmetric positive definite. |

For counts `(nx, ny, nz)`, write exactly `nx * ny * nz` values. At local grid index `(ix, iy, iz)` the position is the grid origin plus `(ix, iy, iz)` scaled by the spacing, and the flat index is `ix + nx * (iy + ny * iz)`. All grid metadata and samples must be finite, and the spacing must have a finite reciprocal. Use one local frame for the grid and the surface. For movable geometry supply the grid and surface positions relative to the centroid. Binding the particle computes `mass = density * volume` and `inertiaTensor = density * unitDensityInertiaTensor` from the registered particle material. [Grid validation and ordering](../src/geometry/storage/GeometryStorage.cpp) · [Mass assignment](../src/particle/types/LevelSetParticle.cpp)

Store distances directly in metres, for example `samples[i] = distance;`. `GeometryStorage::add()` rejects non-finite samples. `signedDistance(geometryIndex, localIndex)` returns a read-only `Real` reference.

| Record | Setters and getters | Requirements |
| --- | --- | --- |
| `SurfaceNode` | `setLocalPosition(const Vec3& localPosition)`, `localPosition() const`, `setArea(Real area)`, `area() const` | `isValid()` requires a finite position [m] and finite positive represented area [m²]. For a triangular mesh, the built-in generators assign one third of each triangle's area to each incident node. The record has no normal field. Contact normals are derived from the local signed-distance field. [SurfaceNode](../src/geometry/types/SurfaceNode.h) · [Contact geometry](../src/execution/sharedCore/contactDetection.h) |
| `SurfaceTriangle` | `setNodeIndices(const NodeIndices& nodeIndices)`, `nodeIndices() const`, with `NodeIndices = int[3]` | `isValid()` requires three distinct nonnegative indices. Geometry registration also checks that each index is within this shape's node vector. [SurfaceTriangle](../src/geometry/types/SurfaceTriangle.h) |

When the solver contains spheres, every strictly positive SDF sample on
the six boundary faces of each registered grid must exceed the largest
sphere radius. Zero and negative boundary samples are skipped by this
initialization check.
[Boundary validation](../src/geometry/storage/GeometryStorage.cpp)

### Inspecting registered geometry

`geometries()` returns the solver's read-only `GeometryStorage`. `geometry(geometryIndex)` returns the packed `LevelSetGeometry` metadata, including `gridOrigin()`, `gridNodeCountsPerAxis()`, `gridSpacing()`, `inverseGridSpacing()`, `volume()`, `unitDensityInertiaTensor()`, `boundingRadius()` and `searchBoundingRadius()`. `signedDistance(geometryIndex, localIndex)`, `surfaceNode(geometryIndex, localIndex)` and `surfaceTriangle(geometryIndex, localIndex)` read shape-local rows. `signedDistanceCount(geometryIndex)`, `surfaceNodeCount(geometryIndex)`, `surfaceTriangleCount(geometryIndex)` and `size()` give table sizes. `signedDistanceOffset()`, `surfaceNodeOffset()`, and `surfaceTriangleOffset()` identify the associated packed slices. The solver derives radii and offsets at registration. Obtain fresh references after adding another geometry. [GeometryStorage](../src/geometry/storage/GeometryStorage.h) · [LevelSetGeometry](../src/geometry/types/LevelSetGeometry.h)

## Particles

Add `Sphere` and `LevelSetParticle` objects in `configure()`. Both derive from
`RigidBody`, which derives from `PointMass`. Register the particle materials
and any level-set geometries first. Use rows from the same solver to bind and
then add each particle. `add()` returns a zero-based row in that particle's
table. [Solver registration and storage access](../src/solver/DEMSolver.h)

### Shared position, motion and loads

| Class | Setter | Getter | Quantity |
| --- | --- | --- | --- |
| `PointMass` | `setPosition(const Vec3& position)` | `position()` | Body origin in world coordinates [m]. For a finite-mass particle, this is its center of mass. |
| `PointMass` | `setVelocity(const Vec3& velocity)` | `velocity()` | Linear velocity in world coordinates [m/s] |
| `PointMass` | `setForce(const Vec3& force)`, `addForce(const Vec3& force)` | `force()` | Accumulated world force [N] |
| `PointMass` | `setMass(Real mass)` | `inverseMass()` | Supply mass [kg]. The stored reciprocal has units of [1/kg]. |
| `PointMass` | `setInfiniteMass()` | `inverseMass()` | Zero inverse mass represents infinite mass. |
| `RigidBody` | `setOrientation(const Quaternion& orientation)` | `orientation()` | Body-to-world unit rotation. Components are `(w, x, y, z)`. |
| `RigidBody` | `setAngularVelocity(const Vec3& angularVelocity)` | `angularVelocity()` | Angular velocity in world coordinates [rad/s] |
| `RigidBody` | `setTorque(const Vec3& torque)`, `addTorque(const Vec3& torque)` | `torque()` | Accumulated torque about the body origin in world coordinates [N·m] |
| `RigidBody` | `setMassAndInertia(const Mat3& inertiaTensor, Real mass)` | `inverseMass()`, `inertiaTensor()`, `inverseInertiaTensor()` | Mass [kg] and centroidal body-frame inertia [kg·m²]. The inverse tensor is computed. |
| `RigidBody` | `setInfiniteMass()` | `inverseMass()`, `inertiaTensor()`, `inverseInertiaTensor()` | Clears inverse mass and both inertia tensors. |

Start from a finite pose. `setOrientation()` normalizes a quaternion when it
can compute a unit rotation. The default orientation is the identity. The
derived particle types expose their own `isValid()` for checking the saved
state before insertion. In a running case, the solver clears and reassembles
force and torque. Supply persistent loads through the solver's external-load
callback. [PointMass](../src/particle/types/PointMass.h) ·
[RigidBody](../src/particle/types/RigidBody.h) ·
[CPU load evaluation](../src/solver/DEMSolverCpu.cpp)

### Sphere and LevelSetParticle

| Class | Binding function | Getters and derived values |
| --- | --- | --- |
| [`Sphere`](../src/particle/types/Sphere.h) | `setRadiusAndParticleMaterialIndex(const ParticleMaterialStorage& particleMaterialStorage, Real radius, int particleMaterialIndex)` | `radius()` [m] and `particleMaterialIndex()`. Binding computes the mass from density and spherical volume, and the isotropic centroidal inertia from mass and radius. |
| [`LevelSetParticle`](../src/particle/types/LevelSetParticle.h) | `setGeometryAndParticleMaterialIndices(const GeometryStorage& geometryStorage, const ParticleMaterialStorage& particleMaterialStorage, int geometryIndex, int particleMaterialIndex)` | `geometryIndex()` and `particleMaterialIndex()`. Binding multiplies the geometry's volume and unit-density inertia by material density. A geometry with zero volume and zero inertia gives infinite mass. |

Use the solver's `particleMaterials()` and `geometries()` accessors when
binding. `RigidBody` hides the standalone `PointMass::setMass()` setter, and
both concrete particle classes hide `setMassAndInertia()`. Read calculated
mass properties through the inherited getters. To fix an otherwise finite
particle, call `setInfiniteMass()` after its binding call. Leave the linear
and angular velocities at zero for a stationary particle.

## Bonds

Add a `BondMaterial` and register both endpoint particles at their intended
reference poses before constructing a [`Bond`](../src/interaction/types/Bond.h).
Use the material row and the two particle rows returned by `add()`. Finish
the bond geometry and stiffness before calling `add(bond)`.

### Choose the particle pair

All three `setParticlePair` overloads take a world reference midpoint [m], a
finite nonzero world normal pointing **from slave to master**, and the two
ordered particle row indices. The function normalizes the direction and
constructs the local anchors and frames from the registered particle poses.

~~~cpp
void setParticlePair(const SphereStorage& spheres,
                     const Vec3& referenceMidpoint, const Vec3& referenceNormal,
                     int masterParticleIndex, int slaveParticleIndex);
void setParticlePair(const LevelSetParticleStorage& levelSetParticles,
                     const Vec3& referenceMidpoint, const Vec3& referenceNormal,
                     int masterParticleIndex, int slaveParticleIndex);
void setParticlePair(const SphereStorage& spheres, const LevelSetParticleStorage& levelSetParticles,
                     const Vec3& referenceMidpoint, const Vec3& referenceNormal,
                     int masterParticleIndex, int slaveParticleIndex);
~~~

Use `spheres()` and `levelSetParticles()` for the tables. The mixed overload
uses a sphere master and a level-set slave. Same-table endpoints must be
distinct. Read the binding with `pairType()`, `masterParticleIndex()`,
`slaveParticleIndex()`, `isMasterFirstInPairOrder()` and `bondMaterialIndex()`.
`pairType()` identifies `SphereSphere`, `SphereLevelSet` or `LevelSetLevelSet`.

### Set material, geometry and stiffness

| Setter | Getter | Meaning |
| --- | --- | --- |
| `setBondMaterialIndexAndCrossSectionArea(const BondMaterial& bondMaterial, int bondMaterialIndex, Real crossSectionArea)` | `bondMaterialIndex()`, `crossSectionArea()` | Select an existing material row and a finite nonnegative area [m²]. Fracture requires positive area. |
| `setReferenceLength(Real referenceLength)` | `referenceLength()` | Undeformed endpoint separation [m]. Set a finite nonnegative value. The setter shifts anchors on an already-bound pair. |
| `setReferenceMidpoint(const Vec3& referenceMidpoint)` | `referenceMidpoint()` | Undeformed world midpoint [m]. Call `setParticlePair()` with the new midpoint to rebuild the local anchors. |
| `setReferenceNormal(const Vec3& referenceNormal)` | `referenceNormal()` | Unit world direction from slave to master. Call `setParticlePair()` with the new direction to rebuild the local frames. |
| `setStiffness(Real axialStiffness, Real shearStiffness, Real bendingStiffness, Real torsionalStiffness)` | `axialStiffness()`, `shearStiffness()`, `bendingStiffness()`, `torsionalStiffness()` | Finite nonnegative manual stiffnesses. Axial and shear stiffnesses are in [N/m]. Bending and torsional stiffnesses are in [N·m/rad]. |
| `setBeamStiffness(const BondMaterialStorage& bondMaterialStorage, Real crossSectionRadius, Real referenceLength)` | `crossSectionArea()`, `referenceLength()` and the four stiffness getters | Set a circular section using positive radius and undeformed length [m]. Use `bondMaterials()` and bind the material first. This call sets the area, length and all four stiffnesses. It returns without changes when the material row is unavailable. |

[`BondMaterial`](#bondmaterial) supplies the elastic
and fracture properties. `setBeamStiffness()` uses its positive Young's
modulus and Poisson ratio in `(-1, 0.5)`. Enable fracture on the material
before enabling stiffness softening. Fracture requires positive tensile
strength and cohesion. [Bond setup and calculation](../src/interaction/types/Bond.cpp)

For a circular beam between two registered spheres at `(0, 0, 0)` and
`(0.4, 0, 0)` m, use the following sequence inside `configure()`. `material`
is the `BondMaterial` used to obtain `materialRow`, and `masterRow` and
`slaveRow` are the corresponding sphere rows.

~~~cpp
fundem::Bond bond;
const fundem::Real radius = 0.2;
bond.setBondMaterialIndexAndCrossSectionArea(material, materialRow, fundem::k_pi * radius * radius);
bond.setBeamStiffness(bondMaterials(), radius, 0.4);
bond.setParticlePair(spheres(), {0.2, 0, 0}, {-1, 0, 0}, masterRow, slaveRow);
add(bond);
~~~

### Read the bond state

`Bond::isValid()` checks only that the pair type is assigned and the material
index is nonnegative. `setParticlePair()` checks the supplied particle rows.
`DEMSolver::add(bond)` checks that the endpoint and material indices exist
in the receiving solver.

The `masterEndpointLocalPosition()` and `slaveEndpointLocalPosition()` getters
return the reference anchors in body coordinates [m]. The corresponding
`masterEndpointLocalNormal()`, `slaveEndpointLocalNormal()`,
`masterEndpointLocalTangent1()`, `masterEndpointLocalTangent2()`,
`slaveEndpointLocalTangent1()` and `slaveEndpointLocalTangent2()` getters give
the local reference directions.

`point()` and `normal()` report the latest world bond midpoint [m] and unit
direction. `force()` and `sectionTorque()` report force [N] and direct
bending and torsion torque [N·m] on the master. `setForce(const Vec3&)` and
`setSectionTorque(const Vec3&)` set stored load values. The next force
evaluation updates those values. `axialElasticEnergy()`,
`shearElasticEnergy()`, `bendingElasticEnergy()` and
`torsionalElasticEnergy()` report the stored energies [J]. Their matching
setters are `setAxialElasticEnergy(Real)`, `setShearElasticEnergy(Real)`,
`setBendingElasticEnergy(Real)` and `setTorsionalElasticEnergy(Real)`.

Read fracture history through `hasDamageStarted()`, `damageFactor()` (zero
for intact, one for broken), `onsetEffectiveStress()` [Pa],
`onsetEffectiveDisplacement()` [m], `maximumEffectiveDisplacement()` [m],
`failureEffectiveDisplacement()` [m] and
`mixedModeCriticalEnergyReleaseRate()` [J/m²].
[Complete bonded cantilever example](../validation/bondCantilever/bondCantilever.cpp)

## Animation output fields

Construct `AnimationOutputFields` and pass it to `setAnimationOutputFields(...)`.
The default frames already include positions and velocities, sphere radii,
level-set geometry IDs and orientations, contact points, normals and signed
normal forces, and bond points, normals and damage. The selections below
add columns to these defaults. See the
[animation format](design/Solver-Workflow.md#animation-file-output) for
the file layout and sign conventions.

| Member | Stored records |
| --- | --- |
| `spheres_` | `Sphere` |
| `levelSetParticles_` | `LevelSetParticle` |
| `sphereRelatedContacts_` | `SphereRelatedContact` in sphere–sphere and sphere–level-set batches |
| `levelSetContacts_` | `LevelSetContact` in level-set–level-set batches |
| `bonds_` | `Bond` in each bond batch |

Each selection has `add<Field>(std::string name)` for a stored member exposed
as a field tag, `empty() const` to check the selection, and
`visit(visitor)` to inspect the registered names and
field readers. Use a single HDF5 dataset name unique in the group. Check
[AnimationOutput.h](../src/data/AnimationOutput.h) for the reserved names.

~~~cpp
fundem::AnimationOutputFields fields;
fields.spheres_.add<fundem::PointMass::InverseMassField>("inverse_mass");
setAnimationOutputFields(fields);
~~~

## Common input types

| Type | Construction and readback |
| --- | --- |
| [`Vec3`](../src/math/Vec3.h) | Use `{x, y, z}` and access `x`, `y`, `z` directly or use `operator[]`. `zero()` and `unitX()`, `unitY()`, `unitZ()` provide common vectors. |
| [`Quaternion`](../src/math/Quaternion.h) | Use `{w, x, y, z}` for body-to-world orientation. Use `identity()` or `tryFromAxisAngle(orientation, axis, angle)`, which writes a unit rotation and returns whether construction succeeded. Angles are in radians. |
| [`Mat3`](../src/math/Mat3.h) | Use `diagonal(Vec3)` for principal inertia and `identity()` or `zero()` for common values. Read elements with `operator()(row, column)`. |

## SPH and DEM coupling

The [SPH–DEM configuration reference](SPHDEM-Configuration.md) covers the
fluid API in a separate page. Use these links to open the relevant section.

- <a id="add-a-circular-jet"></a>[Add a circular jet](SPHDEM-Configuration.md#add-a-circular-jet)
- <a id="coupling-time-and-wall-loads"></a>[Coupling time and wall loads](SPHDEM-Configuration.md#coupling-time-and-wall-loads)
- <a id="configure-a-coupled-model"></a>[Configure a coupled model](SPHDEM-Configuration.md#configure-a-coupled-model)
- <a id="view-coupled-results"></a>[View coupled results](SPHDEM-Configuration.md#view-coupled-results)
- <a id="continue-a-coupled-run"></a>[Continue a coupled run](SPHDEM-Configuration.md#continue-a-coupled-run)
