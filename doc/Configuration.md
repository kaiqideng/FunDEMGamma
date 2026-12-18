# Configuration API

Use this reference to configure a FunDEMGamma simulation. Implement `configure()`
in a class derived from
[`fundem::DEMSolver`](../src/solver/DEMSolver.h) or
[`fundem::SPHDEMSolver`](../sph/solver/SPHDEMSolver.h). From `main()`,
construct the case, call `solver.configure()`, then call `solver.run()`.
Use SI units. Positions, linear and angular velocities, and applied loads
are in world coordinates unless a row explicitly says otherwise.

[Solver](#solver) · [Materials](#materials) · [Geometry](#level-set-geometry) ·
[Particles](#particles) · [Bonds](#bonds) · [Output fields](#animation-output-fields) ·
[SPH–DEM](#sph-and-dem-coupling)

## Solver

Setters and model registration methods are available inside the derived case.
`loadFastStart()`, `run()` and `state()` are public.
See the [Ubuntu and WSL quick start](QuickStart-Ubuntu-WSL.md) for a complete minimal case and
[DEMSolver.h](../src/solver/DEMSolver.h) for full declarations.

| Setter or action | Getter | Use |
| --- | --- | --- |
| `setExecutionCpu(int cpuThreadCount)` | | Select CPU execution. Use a positive OpenMP thread count. |
| `setExecutionGpu(int gpuDeviceId)` | | Select a visible CUDA device in a CUDA build. IDs are zero-based. |
| `setExecutionHybrid(int cpuThreadCount, int gpuDeviceId)` | | Select a visible CUDA device for sphere integration and contacts involving spheres. The CPU integrates level-set particles and handles level-set–level-set contacts. |
| `setDomain(const Vec3& minimumBoundary, const Vec3& maximumBoundary)` | `minimumBoundary()`, `maximumBoundary()` | Order the finite world-space search bounds [m] on every axis. A periodic axis needs positive length. |
| `setPeriodicAxes(bool periodicX, bool periodicY, bool periodicZ)` | | Enable periodic images per axis. All three axes default to off. |
| `setGravity(const Vec3& gravity)` | `gravity()` | Set gravity [m/s²]. The default is `(0, 0, −9.81)`. |
| `setTimeStep(Real timeStep)` | `timeStep()` | Set a positive finite DEM time step [s]. The default is `1e-6` s. |
| `setSphereSphereVerletSkin(Real skin)` | | Set the sphere-pair candidate skin [m]. The default of zero uses the direct search. A positive skin lets the solver reuse the candidate table and sphere grid until a sphere center has moved half the skin. The skin must satisfy the periodic search reach check. |
| `setLevelSetParticleVerletSkin(Real particleSkin, Real surfaceNodeSkin)` | | Override the automatic LevelSetParticle Verlet buffers with finite nonnegative particle-pair and surface-node distances [m]. Pass `(0, 0)` to disable both caches. A positive particle buffer with a zero node buffer enables pair caching alone. A positive node buffer requires a positive particle buffer. Explicit values must satisfy the periodic search reach check. |
| `addSteps(std::size_t stepCount)` | `stepIndex()`, `totalSteps()`, `time()` | Set the stopping step to the current step plus `stepCount`. A second call recomputes the stopping step from the current step. |
| `setOutputDirectory(const std::string& directory)` | `outputDirectory()` | Set the fast-start and animation output root. The default is `output/`. |
| `loadFastStart(const std::filesystem::path& path)` | `stepIndex()`, `time()`, `timeStep()` | With HDF5, restore the saved model, state and time step into a fresh solver. The new run starts at step and time zero. Set execution and output options, then schedule steps with `addSteps()`. |
| `setAnimationOutputIntervalSteps(std::size_t intervalSteps)` | `animationOutputIntervalSteps()` | Set the interval between animation frames in positive steps. |
| `setAnimationOutputFields(const AnimationOutputFields& extraFields)` | | Replace the selection of optional animation columns. |

### Contact search caches

Set the cache controls while configuring the solver. Sphere–sphere caching is
opt-in. The benchmark uses a 0.5 mm skin for 5 mm spheres.
[Sphere-pair benchmark](Performance.md#sphere-pair-cache-benchmark)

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
For models containing spheres and level-set geometry, build the signed-distance
grid with enough padding to satisfy the [sphere-query boundary requirement](#level-set-geometry).
[Contact search](../DESIGN.md#contact-detection)

The animation interval defaults to 1,000,000 steps. The first successful
initialization fixes execution settings, output settings, all domain bounds
and the periodic axes. Loading a checkpoint immediately fixes the restored
periodic axes and their bounds. The bounds on other axes can be changed before
the first successful initialization.
[Solver lifecycle](../DESIGN.md#solver-framework) · [Fast-start format](../DESIGN.md#fast-start-archives)

The model owns a copy of each registered input. Use row IDs returned from
the same solver. Set properties on a local object and then register it.

| Register in this order | Calls on the solver | Read an existing input |
| --- | --- | --- |
| Particle and bond materials | `add(const ParticleMaterial&)`, `add(const BondMaterial&)` | `particleMaterials().host(row)`, `bondMaterials().host(row)` |
| Contact laws for existing particle material pairs | `add(const LinearContactMaterial&)`, `add(const LevelSetContactMaterial&)` | Keep the configured contact-law record to inspect its setters and getters. |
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
solver calls the corresponding GPU or Hybrid callbacks on those backends.
These hooks are part of run-time load and motion evaluation.
[Callback declarations](../src/solver/DEMSolver.h) · [Solver workflow](../DESIGN.md#solver-framework)

## Materials

Configure these `fundem` classes with SI values and register each record with
the matching `DEMSolver::add(const MaterialType&)` overload while the model is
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

Defines mass density and elastic properties for spheres and LevelSet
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
| `setStiffnessSofteningEnabled(bool)` | `bool isStiffnessSofteningEnabled()` | Selects progressive stiffness loss while fracture is active. A bond breaks at the strength threshold when both critical energies are zero. |
| | `bool isValid()` | Checks the stored properties and the selected fracture mode. |

`setInternalFrictionCoefficient(...)` and `setInternalFrictionAngle(...)`
write the same property. The last call determines its value. An out-of-range
angle gives an invalid material.
[Bond material implementation](../src/material/types/BondMaterial.cpp)

### Contact material pairs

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
[LevelSet contact table](../src/material/storage/LevelSetContactMaterialStorage.cpp)

For either law, `setRestitutionCoefficient(Real)` converts normal restitution
in `[0, 1]` to the stored dimensionless damping ratio read by
`dissipationCoefficient()`. `setDissipationCoefficient(Real)` sets that ratio
directly. The last call determines the value used when prescribed dashpots
are disabled. Restitution `1` gives zero damping ratio, restitution `0` gives
one, and out-of-range restitution makes the record invalid.

### `LinearContactMaterial`

Configures sphere–sphere and sphere–LevelSet contacts. The default uses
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

An unconfigured pair defaults to Hertz–Mindlin stiffness with zero
friction and dissipation. The coefficient getters report stored values.

### `LevelSetContactMaterial`

Configures nodal contacts between two LevelSet particles. The solver
multiplies the prescribed stiffness per unit area by each node's
tributary area. `setDashpotDampingEnabled(true)` selects prescribed
particle-pair dashpots distributed over the contact nodes. The default
computes nodal dashpots from the dissipation coefficient, nodal effective
mass, and nodal stiffness. An unconfigured pair has zero stiffness, friction,
and dissipation.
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

Build or populate a `fundem::GeometryInput` before calling `add(const GeometryInput& geometry)` in `configure()`. The returned `int` identifies a shared shape. After registering the particle material, bind each `LevelSetParticle` with `setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, particleMaterialIndex)`, set its pose, then call `add(particle)`. Several particles can use the same geometry with independent poses. Geometry registration copies the shape data into solver storage. [Solver configuration API](../src/solver/DEMSolver.h) · [LevelSetParticle](../src/particle/types/LevelSetParticle.h)

### Building a shape

`fundem::myLevelsetGeometry` derives from `GeometryInput` and provides the grid builder. Built-in shapes and generators are in `fundem::levelset`. Distances, coordinates and dimensions use metres. [Shape declarations](../src/geometry/types/myLevelsetGeometry.h)

| Method | Behavior |
| --- | --- |
| `buildLevelsetGrid(int intervalCountOnLongestAxis)` | Derives grid spacing from the longest sampling extent divided by a positive interval count. Uses the shape's default mode and at least two padding nodes per side. |
| `buildLevelsetGrid(int intervalCountOnLongestAxis, bool isFixed)` | Same resolution and padding, with explicit fixed or movable mode. |
| `buildLevelsetGrid(Real gridSpacing, int paddingNodeCountPerSide = 2)` | Uses a finite positive spacing and nonnegative padding, in the shape's default mode. |
| `buildLevelsetGrid(Real gridSpacing, int paddingNodeCountPerSide, bool isFixed)` | Uses explicit spacing, padding and mode. |
| `centroidOffset() const` | Returns the built origin in source coordinates. A fixed build returns zero. |

The builder samples the signed-distance field and surface. Fixed mode preserves the source frame and sets volume and unit-density inertia to zero. Movable mode integrates those properties and shifts the grid origin and surface nodes into the centroidal frame. The particle's `setPosition` then locates that centroid in world coordinates. To retain the original placement of an imported movable shape, include the rotated `centroidOffset()` in the particle position. A successful shape or surface-resolution change clears the generated samples, so call `buildLevelsetGrid` again before a new registration. [Grid and mass integration](../src/geometry/types/myLevelsetGeometry.cpp)

`myLevelsetGeometry` can also be subclassed. Implement `samplingBounds(Vec3& minimumSamplingPosition, Vec3& maximumSamplingPosition) const`, `evaluateSignedDistance(const Vec3& position) const`, and `sampleSurface(std::vector<Vec3>& positions, std::vector<SurfaceTriangle>& triangles, Real gridSpacing) const`. The bounds must be finite and have positive extent on each axis. The distance query receives source-frame positions and may run concurrently. `sampleSurface` fills initially empty vectors with source-frame positions and local triangle indices. Override `isFixedByDefault() const noexcept` to change the default build mode. Call `clearBuiltGeometry()` after changing the source parameters. [Custom builder interface](../src/geometry/types/myLevelsetGeometry.h)

### Shape constructors and parameters

The following tables give the parameterized constructors and shape-specific setters and getters. `TriangleMesh` has an empty constructor for `loadOBJ`. The concrete polyhedra and curved solids also expose an empty constructor and can be configured with their `setParameter` before building. [Shape API](../src/geometry/types/myLevelsetGeometry.h)

| Type and constructor | Shape-specific methods and parameters |
| --- | --- |
| `TriangleMesh(std::vector<Vec3> positions, std::vector<SurfaceTriangle> triangles)` | `loadOBJ(const std::string& fileName)` loads a closed mesh. OBJ polygon faces must be convex and planar. `refineSurfaceMesh()` splits each source triangle once with shared edge midpoints. The constructor validates closed connectivity and orients each connected shell outward. |
| `PlaneWall(const Vec3& outwardNormal, Real sideLength)` | `setParameter(const Vec3& outwardNormal, Real sideLength)` sets the normal direction and full side length of the square surface patch. The field is the distance to its supporting plane and is negative behind the normalized outward normal. |
| `BoxWall(const Vec3& dimensions)` | `setParameter(const Vec3& dimensions)` and `dimensions() const` set and return the three full side lengths of a closed rectangular solid. |
| `BoxParticle(const Vec3& dimensions)` | Inherits `BoxWall` dimensions and methods. `setTargetSurfaceSpacing(Real targetSurfaceSpacing)` sets the positive face sampling spacing, which follows the SDF grid by default. `meanSurfaceNodeArea() const` returns the analytic surface area divided by the number of built nodes [m^2], or zero when there are none. |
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
| `setGrid(const Vec3& gridOrigin, const FixedArray<int, 3>& gridNodeCountsPerAxis, Real gridSpacing)` | `gridOrigin()`, `gridNodeCountsPerAxis()`, `gridSpacing()` | Local position of the first node [m], node counts in X/Y/Z order, and a single positive uniform spacing [m]. Each axis requires at least two nodes. |
| `setSignedDistances(std::vector<SignedDistance> signedDistances)` | `signedDistances()` | One finite value [m] per grid node, negative in the solid, zero on the surface and positive outside. |
| `setSurfaceNodes(std::vector<SurfaceNode> surfaceNodes)` | `surfaceNodes()` | Local positions on the surface with positive area weights. LS-LS contact sampling uses these nodes, so a grid-only shape has no nodes to supply as the sampled side of a contact. |
| `setSurfaceTriangles(std::vector<SurfaceTriangle> surfaceTriangles)` | `surfaceTriangles()` | Zero-based indices into this geometry's surface-node vector. Use outward winding for a closed surface mesh. |
| `setVolume(Real volume)` | `volume()` | Solid volume [m^3]. Use zero with zero inertia for an infinite-mass geometry. |
| `setUnitDensityInertiaTensor(const Mat3& unitDensityInertiaTensor)` | `unitDensityInertiaTensor()` | Centroidal inertia per unit density [m^5] in the geometry frame. For positive volume it must be symmetric positive definite. |

For counts `(nx, ny, nz)`, write exactly `nx * ny * nz` values. At local grid index `(ix, iy, iz)` the position is the grid origin plus `(ix, iy, iz)` scaled by the spacing, and the flat index is `ix + nx * (iy + ny * iz)`. All grid metadata and samples must be finite, and the spacing must have a finite reciprocal. Use one local frame for the grid and the surface. For movable geometry supply the grid and surface positions relative to the centroid. Binding the particle computes `mass = density * volume` and `inertiaTensor = density * unitDensityInertiaTensor` from the registered particle material. [Grid validation and ordering](../src/geometry/storage/GeometryStorage.cpp) · [Mass assignment](../src/particle/types/LevelSetParticle.cpp)

| Record | Setters and getters | Requirements |
| --- | --- | --- |
| `SignedDistance` | `setValue(Real value)`, `value() const` | `isValid()` checks for a finite scalar. [SignedDistance](../src/geometry/types/SignedDistance.h) |
| `SurfaceNode` | `setLocalPosition(const Vec3& localPosition)`, `localPosition() const`, `setArea(Real area)`, `area() const` | `isValid()` requires a finite position [m] and finite positive represented area [m^2]. For a triangular mesh, the built-in generators assign one third of each triangle's area to each incident node. The record has no normal field. Contact normals are derived from the local signed-distance field. [SurfaceNode](../src/geometry/types/SurfaceNode.h) · [Contact geometry](../src/execution/sharedCore/contactDetection.h) |
| `SurfaceTriangle` | `setNodeIndices(const NodeIndices& nodeIndices)`, `nodeIndices() const`, with `NodeIndices = int[3]` | `isValid()` requires three distinct nonnegative indices. Geometry registration also checks that each index is within this shape's node vector. [SurfaceTriangle](../src/geometry/types/SurfaceTriangle.h) |

When the solver contains spheres, every strictly positive SDF sample on
the six boundary faces of each registered grid must exceed the largest
sphere radius. Zero and negative boundary samples are skipped by this
initialization check.
[Boundary validation](../src/solver/DEMSolver.cpp)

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
| `PointMass` | `setPosition(const Vec3& position)` | `position()` | Center of mass in world coordinates [m] |
| `PointMass` | `setVelocity(const Vec3& velocity)` | `velocity()` | Linear velocity in world coordinates [m/s] |
| `PointMass` | `setForce(const Vec3& force)`, `addForce(const Vec3& force)` | `force()` | Accumulated world force [N] |
| `PointMass` | `setMass(Real mass)` | `inverseMass()` | Supply mass [kg]. The stored reciprocal has units of [1/kg]. |
| `PointMass` | `setInfiniteMass()` | `inverseMass()` | Zero inverse mass represents infinite mass. |
| `RigidBody` | `setOrientation(const Quaternion& orientation)` | `orientation()` | Body-to-world unit rotation. Components are `(w, x, y, z)`. |
| `RigidBody` | `setAngularVelocity(const Vec3& angularVelocity)` | `angularVelocity()` | Angular velocity in world coordinates [rad/s] |
| `RigidBody` | `setTorque(const Vec3& torque)`, `addTorque(const Vec3& torque)` | `torque()` | Accumulated world torque about the center of mass [N·m] |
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
| `setBondMaterialIndexAndCrossSectionArea(const BondMaterial& bondMaterial, int bondMaterialIndex, Real crossSectionArea)` | `bondMaterialIndex()`, `crossSectionArea()` | Select an existing material row and a finite section area [m²]. Fracture requires positive area. |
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

`isValid()` checks the stored pair type, material index, and endpoint IDs before adding the bond.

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
The object exposes five `OutputFields<Row>` selections as public members.

| Member | Stored records |
| --- | --- |
| `spheres` | `Sphere` |
| `levelSetParticles` | `LevelSetParticle` |
| `sphereRelatedContacts` | `SphereRelatedContact` in sphere–sphere and sphere–level-set batches |
| `levelSetContacts` | `LevelSetContact` in level-set–level-set batches |
| `bonds` | `Bond` in each bond batch |

Each selection has `add<Field>(std::string name)` for a stored member exposed
as a field tag, `empty() const` to check the selection, and
`visit(const Visitor& visitor) const` to inspect the registered names and
field readers. Use a single HDF5 dataset name unique in the group. Check
[AnimationOutput.h](../src/data/AnimationOutput.h) for the reserved names.

~~~cpp
fundem::AnimationOutputFields fields;
fields.spheres.add<fundem::PointMass::InverseMassField>("inverse_mass");
setAnimationOutputFields(fields);
~~~

## SPH and DEM coupling

`SPHDEMSolver` inherits the DEM setup, registration and output API. It uses
one 3D fluid body and CPU execution. Set shared gravity, add the fluid
configuration and initial particles, and register each LevelSet wall owner
before initialization.
[Ubuntu and WSL build](DEMSPH-Ubuntu-WSL.md) · [macOS build](DEMSPH-macOS.md) ·
[SPHDEMSolver.h](../sph/solver/SPHDEMSolver.h)

| Setter or action | Use |
| --- | --- |
| `setExecutionCpu(int cpuThreadCount)` | Request the same positive host thread count for DEM and SPHinXsys. |
| `setGravity(const Vec3& worldGravity)` | Set shared gravity [m/s²] before the fluid backend is initialized. |
| `setFluidConfig(const FluidConfig& config)` | Supply the SPH domain, material defaults, reference advection speed, and kernel-gradient correction. The SPH domain is stored separately from the DEM search domain. |
| `add(const FluidParticleInput& particle)` | Add one initial SPH particle. The returned `std::size_t` is its original particle ID. |
| `add(const FluidJet& jet)` | Add a fixed circular inlet and return its zero-based source index. A model can have initial particles, jets, or both. |
| `setWallSampling(const Vec3& latticeOrigin, Real spacing)` | Set the world-space lattice corner and a common positive sampling spacing [m] for the bound walls. |
| `bindLevelSetWall(std::size_t levelSetRow, bool prescribedMotion = false)` | Bind an existing DEM LevelSet row and return its wall-owner index. Finite-mass owners and walls with nonzero initial linear or angular velocity use moving-wall interactions. Pass `true` for an infinite-mass wall that starts moving later. |
| `setWallLoadOutputEnabled(bool enabled)` | Enable the optional `diagnostics/wall_loads.csv`. It is off by default. |
| `result() const` | Read the last accepted state and wall reactions. Particle fields are collected on demand. The borrowed result is valid until the next successful publication. |

The SPH inputs are aggregate types with public fields. Assign or read the
fields directly.
[SPHTypes.h](../sph/SPHTypes.h)

| Type | Fields | Constraints and units |
| --- | --- | --- |
| `FluidConfig` | `domainMinimum`, `domainMaximum` | Finite increasing bounds for the SPH domain [m]. |
| `FluidConfig` | `defaultProperties`, `referenceVelocity`, `kernelCorrection` | Common fluid properties, nonnegative reference advection speed [m/s], and `KernelCorrection::None` (default) or `KernelCorrection::Linear`. |
| `FluidProperties` | `spacing`, `smoothingLength`, `referenceDensity`, `soundSpeed`, `dynamicViscosity` | Positive spacing and smoothing length [m], positive reference density [kg/m³], positive sound speed [m/s], and nonnegative dynamic viscosity [Pa·s]. |
| `FluidProperties` | `surfaceTension` | Finite, nonnegative coefficient [N/m], shared by all blocks and jets. Defaults to zero. |
| `FluidParticleInput` | `position`, `velocity`, `mass`, `density`, `properties` | World position [m] inside the SPH domain, velocity [m/s], positive mass [kg] and density [kg/m³]. An empty optional `properties` uses `defaultProperties`. All fluid particles must resolve to the same six properties in the current backend. |

Set `properties.surfaceTension = 0.072;` for a liquid with a free-surface
tension of 0.072 N/m. Only the single-liquid CPU backend is involved.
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

Read `result().fluid` by original particle ID. Each `FluidState` contains
`originalId`, `position` [m], `velocity` [m/s], `density` [kg/m³], and
`pressure` [Pa]. Read `result().wallLoads` by the owner index from
`bindLevelSetWall(...)`. Each `WallLoad` contains `force` [N], `torque`
[N·m] about `torqueCenter` [m], `sampleTime` [s], and `wallMotionTime` [s].
`SPHCouplingResult` also reports `DEMEndpointTime`, `acceptedTime`, and
`positionCommitTime` in seconds.

### Add a circular jet

After `setFluidConfig(...)`, add one or more nozzles in `configure()`. With
a 10 mm spacing, this example injects 12 layers of 21 particles along +X.

```cpp
fundem::FluidJet jet;
jet.outletCenter = {0, 0, 0};
jet.direction = {1, 0, 0};
jet.radius = 0.026;
jet.speed = 1;
jet.startTime = 0;
jet.duration = 0.12;
add(jet);
```

The center is on the outlet plane [m]. The solver normalizes the nonzero
direction. Radius [m], axial speed [m/s] and duration [s] must be positive.
Start time [s] is nonnegative and stays on the original fluid clock after
a restart. If the tank starts empty, the fluid frame has zero rows until
the first jet starts. All jets use the same fluid properties as the tank.

For spacing `dx` and smoothing length `h`, the solver clips a square lattice
to the circular section and injects `floor(speed * duration / dx)` complete
layers. The supply must cover at least one layer. Each particle has mass
`referenceDensity * dx³`. The discrete mass flow is the number of section
points times `referenceDensity * dx² * speed`. A small nozzle may require
finer spacing to approximate the circular area.

Leave room upstream for up to `ceil(2*h/dx) + 1` layers and keep the
inlet clear of walls and other inlets. The first layer starts half a
spacing behind the outlet. SPHinXsys applies its native `EmitterInflowConditionCK`
velocity constraint only to particles still in the inlet. FunDEMGamma releases
layer `j` (starting at zero) at `startTime + (j + 0.5) * dx / speed` on the
fluid clock and supplies fresh particles upstream. This keeps the prescribed
release time independent of the next position update. The buffer counts
toward the prescribed supply.
The solver reserves space for the full supply at initialization.
It does not remove downstream particles. Include the flow path in the SPH domain.

`result().jetCount` includes scheduled sources. Each `FluidState` retains
its `originalId` and `jetIndex` after sorting. Initial fluid has `jetIndex == -1`.
Filter out `isJetInlet` rows to count only free particles. Jet frames add
`jet_index` and `is_jet_inlet` to the VTKHDF point data. The paired
`.fstart` files preserve the inlet schedule and active layers.

See the [jet validation cases](../validation/sphJet/README.md) for free
flight, plate impact, restart and staggered multiple jets.

### Coupling time and wall loads

The solver groups whole DEM steps within the estimated acoustic time limit.
Between exchanges, DEM keeps the last accepted wall reaction. When one DEM
step needs several acoustic steps, the final substep ends at the DEM endpoint.
The solver weights each force and torque by its substep duration and expresses
all torques about the same point before applying the average to the body.

Wall velocities come from the translation and rotation over the exchange
interval. The solver updates wall geometry and both neighbor lists together
at the start of an advection window. Wall speed includes the outermost rotating
sample. With zero reference speed, gravity also limits the initial window.

Read position at `positionCommitTime` and velocity and density at
`acceptedTime`. The reported pressure uses that same density and the native
equation of state. Frame time follows the DEM clock and can be ahead of
either fluid time. Repeated load timestamps in the CSV indicate a held reaction.

### Configure a coupled model

If your case lives in a separate CMake project, add the FunDEMGamma source
tree and link your executable to the coupling target. Use the CPU and
SPHinXsys CMake options in the build guide for your platform.

```cmake
add_subdirectory("/path/to/FunDEMGamma" fundemgamma)

add_executable(myCoupledCase myCoupledCase.cpp)
target_link_libraries(myCoupledCase PRIVATE FunDEMGamma::sphCoupling)
```

Include `"sph/solver/SPHDEMSolver.h"`, derive your case class from
`fundem::SPHDEMSolver`, and override `configure()`.

1. Select `setExecutionCpu(threads)`. Set the DEM domain, gravity, and time step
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

### View coupled results

| Path under `output/` | Contents |
| --- | --- |
| `animation/coupling.pvsm` | ParaView scene for synchronized fluid and rigid playback |
| `animation/frame_step_*.vtkhdf`, `animation/fluid/frame_step_*.vtkhdf` | Rigid geometry poses and fluid particle frames, indexed by DEM step |
| `restart.fstart` | Main fast-start archive with the DEM model and completed step |
| `restart.sph.<checkpoint_id>.fstart` | Companion with the SPH and wall coupling state for the same checkpoint |
| `diagnostics/wall_loads.csv` | Optional SPH force and torque on each bound LevelSet body |

In ParaView 6 or later, choose **File → Load State** and select `output/animation/coupling.pvsm`
after the solver finishes.

The wall-load CSV is off by default. Use `load_sample_time` for the time of
the accepted SPH reaction. The `level_set_row` column identifies the DEM body.

The default output root is `output/` in the run directory. Set
`setOutputDirectory(path)` before initialization to use another location. With
HDF5 enabled, the first initialization clears earlier animation and diagnostics
from the selected output directory and preserves the latest published checkpoint
and any selected input checkpoint there. Use a separate directory to keep earlier
results.

### Continue a coupled run

Construct a fresh case with the application callbacks you want to use.
Call `loadFastStart(path)` with the main `restart.fstart` before adding any
model inputs. The solver opens the matching companion in the same directory
and restores the DEM model, SPH state and wall bindings. In `configure()`,
select CPU execution and an output directory and schedule the new run with
`addSteps(n)`. Then call `run()`.

The new DEM run starts at step and time zero. The checkpoint records the
source DEM step and time, and the SPH backend shifts its internal times to
keep the same fluid phase relative to the new DEM time origin.

When copying or moving a coupled checkpoint, keep both files together and keep
the companion's filename. A new successful run publishes a matching pair and
replaces the previous output checkpoint. For version 2 archives with inline
SPH state, pass the existing archive path directly, including legacy filenames.

## Common input types

| Type | Construction and readback |
| --- | --- |
| [`Vec3`](../src/math/Vec3.h) | Use `{x, y, z}` and access `x`, `y`, `z` directly or use `operator[]`. `zero()` and `unitX()`, `unitY()`, `unitZ()` provide common vectors. |
| [`Quaternion`](../src/math/Quaternion.h) | Use `{w, x, y, z}` for body-to-world orientation. Use `identity()` or `tryFromAxisAngle(orientation, axis, angle)`, which writes a unit rotation and returns whether construction succeeded. Angles are in radians. |
| [`Mat3`](../src/math/Mat3.h) | Use `diagonal(Vec3)` for principal inertia and `identity()` or `zero()` for common values. Read elements with `operator()(row, column)`. |
