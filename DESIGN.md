# FunDEMGamma Design

This document describes the numerical models, data layouts, solver workflow, file formats and code conventions of FunDEMGamma. For case setup and the public interface, see the [Ubuntu and WSL quick start](doc/QuickStart-Ubuntu-WSL.md) and [Configuration API](doc/Configuration.md).

## 1. Physical models and numerical methods

FunDEMGamma uses the FunDEM physical models and numerical methods as its baseline.

The solver uses SI units throughout. Length is in metres (m), mass in kilograms (kg), time in seconds (s) and angles in radians (rad). Derived quantities follow the same convention, including force in newtons (N) and stress in pascals (Pa).

Convert inputs to SI before passing them to the solver. For example, a particle radius entered as 3 mm reaches the solver as 0.003 m. Convert results from SI when an output requests another unit. This gives each physical quantity one consistent unit across solver calculations.

The DEM solver supports sphere and level-set particles. See [contact materials](#contact-materials) for the contact laws, [contact detection](#contact-detection) for how the solver defines the world-space contact normal, and [the solver framework](#solver-framework) for periodic boundaries and time integration.

The `FunDEMGamma` CMake target disables implicit multiply-add contraction on the CPU and GPU. The GNU/Clang host options are `-fno-fast-math -ffp-contract=off` (MSVC uses `/fp:strict`). NVCC uses `--fmad=false` for device code and forwards the host options through `-Xcompiler`. Targets that link `FunDEMGamma` inherit the options when compiling shared numerical headers. Out-of-tree callers that compile the headers directly must use equivalent settings. This preserves separate rounding for ordinary products and sums. Geometry import uses ordinary multiplication and addition for its conservative search radius. Level-set lookup uses explicit `fma` for the subcell displacement and physical face coordinate.

## 2. Core objects and data organization

Discrete element objects share a three-level state hierarchy. Each derived layout appends its fields to the base layout.

| Type | State introduced |
| --- | --- |
| `PointMass` | World position, linear velocity, net force and inverse mass. |
| `RigidBody : PointMass` | Unit orientation from body to world, world angular velocity and torque, and body-frame centroidal inertia and its inverse. |
| `Sphere : RigidBody` | Radius and particle material index. A homogeneous sphere of radius `r` and density `rho` has mass `m = (4/3) pi rho r³` and equal principal moments of inertia `I = (2/5) m r²`. |
| `LevelSetParticle : RigidBody` | Indices into the geometry and particle material tables. Particles can share the same `LevelSetGeometry`. |

Particle members have explicit in-class defaults. Position, velocity, force, angular velocity and torque start at zero. The initial orientation is the identity quaternion, both inertia tensors are zero, and inverse mass is zero. A sphere starts with zero radius. Every particle material or geometry index starts at `-1` until bound.

Each particle type exposes a read-only `isValid()` check on its host state. `PointMass` accepts finite position, velocity and force and a finite, nonnegative inverse mass. `RigidBody` also requires a unit orientation, finite angular velocity and torque, and consistent body-frame mass properties. For finite mass the inertia tensor must be symmetric positive definite and its stored inverse must agree within rounding tolerance. For infinite mass both tensors must be zero. `Sphere` additionally requires a finite, positive radius and a nonnegative particle material index. Its host binding function `setRadiusAndParticleMaterialIndex(particleMaterialStorage, radius, particleMaterialIndex)` reads the selected particle material's density and sets radius, particle material index, mass and inertia together.

A `LevelSetParticle` starts with both indices set to `-1`. Its `isValid()` requires valid rigid-body state and two nonnegative indices. Use `setGeometryAndParticleMaterialIndices(geometryStorage, particleMaterialStorage, geometryIndex, particleMaterialIndex)` to bind both rows in one call. Mass is `density * volume` and body-frame inertia is `density * unitDensityInertiaTensor`. A configured shape with zero volume and zero inertia gives the particle infinite mass.

Both binding functions read the selected host rows. The storage accessor throws `std::out_of_range` for a missing row. The model can check particle materials and particles independently with their respective `isValid()` methods. Call the setter again to apply a change to the selected particle material. After table rows are removed or reordered, the model maintains particle references.

`PointMass::setMass()` stores the reciprocal mass. A zero input stores signed infinity, which `isValid()` rejects. `RigidBody::setOrientation()` normalizes a supplied quaternion when possible and retains the supplied components otherwise. `setMassAndInertia()` stores the mass and inertia and computes the inverse tensor. If inversion fails, the stored inverse is zero. The rigid body's `isValid()` checks the resulting state.

### Source directories

The `particle`, `material`, `geometry`, `interaction` and `spatialGrid` directories under `src/` each have two subdirectories.

| Subdirectory | Contents | Examples |
| --- | --- | --- |
| `types/` | Individual domain objects, their inputs and domain formulas. | `particle/types/Sphere.h`, `geometry/types/GeometryInput.h`, `material/types/ContactDissipation.h` |
| `storage/` | Tables of records, composite table owners and their storage operations. | `material/storage/ParticleMaterialStorage.h`, `geometry/storage/GeometryStorage.h`, `interaction/storage/LevelSetInteractionStorage.h` |

Keep each class's header, C++ and CUDA implementations together. For example, `interaction/types/NeighborRange.cu` implements the GPU scan declared by `interaction/types/NeighborRange.h`. Cross-directory includes use paths relative to `src/`. Shared math headers are in `src/math/`, and the generic storage templates are in `src/data/`.

Solver execution code lives under `src/execution/`. The `cpu/` directory holds CPU implementations, `gpu/` holds GPU kernels and their launch code, and `sharedCore/` holds computation shared by both backends. Store numerical operations used by both backends in the corresponding `sharedCore/` header. Each backend owns its data access, parallel traversal and accumulation.

Keep class and struct definitions outside `src/execution/`. Execution files define numerical functions and use types declared by their owning modules. Particle records and their storage follow the `particle/types/` and `particle/storage/` layout.

### Grid and pair indices

`math/Indexing.h` provides zero-based indexing on the host and device. `linearGridIndex(countsPerAxis, x, y, z)` uses the three axis counts from a grid, including `LevelSetGeometry::gridNodeCountsPerAxis()`. The result is `(z * sizeY + y) * sizeX + x`, with x contiguous. For a grid of size `{4, 3, 2}`, coordinate `(1, 2, 1)` gives index 21. The function returns `-1` for an invalid coordinate, a nonpositive dimension or a result above `INT_MAX`. Spatial grids use `spatialGridCellHash(countsPerAxis, x, y, z)` for the same x-first ordering with a signed 64-bit result. Grid configuration supplies the dimensions and callers pass in-bounds coordinates.

`unorderedPairIndex(firstIndex, secondIndex)` numbers the pairs `(0,0), (0,1), (1,1), (0,2), (1,2), (2,2)` as 0 through 5. For valid indices the formula is `higher * (higher + 1) / 2 + lower`. Swapping the inputs or introducing a new higher-numbered object preserves existing pair indices. The signed 64-bit result covers every pair of nonnegative 32-bit indices. A negative input returns `-1`. A table using these pair indices as physical row numbers must store its rows in this order.

### Material defaults

Declare each material member with its explicit default, including `{0}` for a numeric zero and `{false}` for a disabled boolean switch. Preallocated contact material rows use the property defaults below and carry the ordered particle material indices for their row.

| Record | Default state |
| --- | --- |
| `ParticleMaterial` | Density, Young's modulus and Poisson's ratio are zero. |
| `BondMaterial` | The mixed-mode exponent is 1.75. The seven other numerical properties are zero. Fracture and stiffness softening are both disabled. |
| `LinearContactMaterial` | Both particle material indices are `-1`. All four stiffnesses, four dashpot coefficients, three friction coefficients and the dissipation coefficient are zero. Both switches are off. |
| `LevelSetContactMaterial` | Both particle material indices are `-1` (unassigned). Both stiffnesses per unit area, both dashpot coefficients, the tangential friction coefficient and the dissipation coefficient are zero. The dashpot damping switch is off. |

### Material properties

A `ParticleMaterial` is shared by particles through a particle material index. It stores mass density [kg/m³], Young's modulus [Pa] and Poisson's ratio. Density and Young's modulus must be positive and Poisson's ratio must be strictly between -1 and 0.5. All three values must be finite. A default particle material has zero for each property and becomes valid once positive density and Young's modulus have been set. Each property is a separate field for host/device transfers.

`ParticleMaterialStorage` uses `HostDeviceStorage<ParticleMaterial>`. The particle material index selects the same row on the host and in each device column. Use `host(particleMaterialIndex)` to access a host particle material.

A `BondMaterial` stores eight numerical elastic and fracture properties plus a fracture activation mode shared by bonds. Use `BondMaterialStorage` for its table. Each numerical property has its own `Real` device column and a host setter that assigns the supplied value.

| Property | Meaning and unit | Range accepted by `isValid()` |
| --- | --- | --- |
| `youngModulus_` | Bond Young's modulus [Pa] | Positive |
| `poissonRatio_` | Bond Poisson's ratio [1] | Strictly between -1 and 0.5 |
| `cohesion_` | Shear strength at zero normal stress [Pa] | Nonnegative |
| `tensileStrength_` | Tensile initiation strength [Pa] | Nonnegative |
| `internalFrictionCoefficient_` | Internal friction coefficient [1] | Nonnegative |
| `modeICriticalEnergy_` | Opening-mode critical energy release rate [J/m²] | Nonnegative |
| `modeIICriticalEnergy_` | Shear-mode critical energy release rate [J/m²] | Nonnegative |
| `modeMixityExponent_` | Benzeggagh–Kenane mixed-mode exponent [1] | Positive |

All values must be finite. The mixed-mode exponent defaults to 1.75, following FunDEMBeta, and the other properties default to zero. Zero strengths and fracture energies allow an elastic-only material to be specified. With fracture enabled, `BondMaterial::isValid()` requires positive tensile strength and cohesion. Adding a bond material validates its own properties through `BondMaterialStorage::add`. Add the bond material to the solver before adding a bond that uses it. `Bond::setBondMaterialIndexAndCrossSectionArea(bondMaterial, index, area)` assigns the material index and cross-sectional area together. Fracture requires a valid material and a positive, finite area.

Set the dimensionless internal friction coefficient directly with `setInternalFrictionCoefficient(mu)` or supply an angle in radians with `setInternalFrictionAngle(phi)`. For `0 <= phi < π/2` the stored coefficient is `tan(phi)`. An out-of-domain angle yields a NaN coefficient, which `isValid()` rejects. The angle getter derives `atan(mu)` on demand. The coefficient defaults to zero and transfers through `BondMaterial::InternalFrictionCoefficientField`.

Bond fracture and stiffness softening both start disabled. Call `setFractureEnabled(true)` before `setStiffnessSofteningEnabled(true)`. A request to enable softening while fracture is disabled leaves both switches off. Disabling softening keeps fracture active. Disabling fracture clears both switches, and subsequently enabling fracture starts with softening off.

The ninth device column, `BondMaterial::FractureModeField`, transfers both switches together. Its three values are `FractureMode::Disabled`, `FractureMode::FractureOnly` and `FractureMode::StiffnessSoftening`. Use `isFractureEnabled()` and `isStiffnessSofteningEnabled()` on the material to read the switches.

### Contact materials

Each contact material defines the response for an unordered pair of `ParticleMaterialStorage` rows. Both types store `firstParticleMaterialIndex_` and `secondParticleMaterialIndex_`. The two indices default to `-1`. The host setter `setParticleMaterialIndices(particleMaterials, a, b)` requires both indices to be in `[0, particleMaterials.size())`. An invalid index raises `std::out_of_range` before either stored index changes. Valid pairs are stored in ascending order, including equal indices. `isValid()` checks the stored indices and coefficients.

| Contact material | Stiffness | Explicit damping | Friction | Activation switches |
| --- | --- | --- | --- | --- |
| `LinearContactMaterial` for sphere–sphere and sphere–level-set pairs | Normal, sliding, rolling and torsional [N/m] | Same four directions [N·s/m] | Sliding, rolling and torsional [1] | Stiffness and dashpot damping independently |
| `LevelSetContactMaterial` for level-set–level-set pairs | Normal and tangential per unit area [N/m³] | Normal and tangential for the particle pair [N·s/m] | Tangential [1] | Dashpot damping |

The rolling and torsional coefficients use the length-scaled spring displacements of `SphereRelatedContact`. With prescribed linear stiffness disabled, the sphere-related law uses the Hertz–Mindlin defaults. The level-set law always multiplies each prescribed stiffness per unit area by the active node's tributary area. Its normal and tangential stiffnesses per unit area both default to zero. Explicit level-set damping is distributed by the node's share of the pair's active area.

Both contact material types store a dimensionless `dissipationCoefficient_` for the pair, with an explicit default of `0`. Use `setDissipationCoefficient(beta)` to assign a finite nonnegative ratio directly. Alternatively, `setRestitutionCoefficient(e)` converts a normal restitution coefficient in [0, 1] to the same field. The conversion gives `beta = -ln(e) / sqrt(pi² + ln(e)²)` for 0 < e < 1, `beta = 1` at e = 0 and `beta = 0` at e = 1. An out-of-range or nonfinite restitution input gives a NaN coefficient, which `isValid()` rejects.

The switches default to false. With `dashpotDampingEnabled_` off, the contact law uses the pair's dissipation coefficient to derive damping. When on, it uses the prescribed directional dashpot coefficients. Toggling the switch preserves both sets of values, and setting a coefficient leaves the switch unchanged. `LinearContactMaterialStorage` and `LevelSetContactMaterialStorage` expose 16 and 9 device columns respectively. The coefficient and switch can be transferred independently with `DissipationCoefficientField` and `DashpotDampingEnabledField`.

- What state belongs to a particle, geometry, material or interaction? Which data can multiple particles share?
- How is a contact identified across time steps, and who owns its history when particles move or storage is reordered?
- How is physical state represented in memory on each execution backend?

### Host and device storage

`HostDeviceStorage` keeps objects in host rows and each registered field in a separate device column. Each record publishes a named field alias for each stored member. Bind the alias to the address of a public `constexpr` member-pointer constant so NVCC can name the field when generating a kernel launch stub. Its `Layout` lists those aliases in device-column order, with inherited columns first. `add(object)` appends a host row and returns its index. `removeAt(objectIndex)` checks the index and shifts later rows down by one. The model maintains references to affected rows, including particle material indices.

`resizeHost(n)` retains the first `min(oldSize, n)` rows and default-constructs any appended rows. Call `upload(stream)` before first device use, including for empty storage, and after a change in row count or order. Several host edits can share one full upload. Until it succeeds, field uploads, all downloads and device views are unavailable, even when the final row count matches the previous count. Once the row layout is synchronized, editing an existing object's properties permits field transfers such as `upload<ParticleMaterial::DensityField>(stream)` and `download<ParticleMaterial::PoissonRatioField>(stream)`.

GPU work takes an explicit `cudaStream_t` on the selected GPU. Pass the same stream through uploads, range scans, count reads, contact fills, history capture and downloads. Order dependent work on different streams with CUDA events. Transfers that expose host results and storage operations that borrow host memory wait for the supplied stream before returning.

The first nonempty upload or device allocation binds storage to the current GPU. Subsequent transfers and kernel launches use that GPU. A full upload copies the current host rows, growing device columns as needed and retaining capacity after removal. Each device view exposes its logical device row count. For GPU-generated rows, `ensureRowsDevice(n, stream)` completes any pending full host upload and then grows the device to at least `n` rows. Device growth preserves existing device values and leaves the host row count alone. `resizeRowsDevice(n, stream)` sets the logical device length exactly and retains allocated capacity on shrink. An explicit download resizes the host rows to that length, including zero. Finish kernels using a borrowed view before changing the row layout, growing device rows, uploading or destroying the storage. Download any device results that must survive a row edit before making that edit.

### Level-set geometry

The four geometry classes store fixed-size values inline. Host setters write the supplied data. Each record exposes an explicit `isValid()` check. Read-only accessors are available on both host and device.

| Class | Stored values | Validity |
| --- | --- | --- |
| `SignedDistance` | One signed-distance sample `value_` [m]. | Any finite value. Zero denotes the surface. |
| `SurfaceNode` | Local position `localPosition_` [m] and tributary area `area_` [m²]. | Finite coordinates and a finite, positive area. |
| `SurfaceTriangle` | Three ordered local surface-node indices `nodeIndices_`, initially `{-1, -1, -1}`. | Set all three together. They must be nonnegative and distinct. Their order defines winding. |
| `LevelSetGeometry` | Local origin, grid node counts, physical grid spacing and its reciprocal, three element offsets, surface-node bounding radius, search bounding radius, volume and centroidal inertia per unit density. | A configured grid, nonnegative offsets, finite nonnegative radii and valid optional mass properties. |

`GeometryInput` owns the host data for one shape, including its grid origin, node counts along each axis in a `cuda::std::array<int, 3>`, physical grid spacing [m], volume [m³], centroidal inertia per unit density [m⁵], and vectors of signed distances, surface nodes and surface triangles. Its setters allow the caller to assemble the data in any order. `GeometryStorage::add(const GeometryInput& input)` validates the completed input and returns a stable zero-based geometry index for `LevelSetParticle`.

`GeometryStorage` stores the accepted shape in four `HostDeviceStorage` tables. It stores the input spacing and its reciprocal in the descriptor and sets `signedDistanceOffset_`, `surfaceNodeOffset_` and `surfaceTriangleOffset_` from the existing row counts. The surface-node radius `boundingRadius()` [m] is the greatest distance from a surface node to the shape's local origin, or zero for an empty node list. It determines the size band and which mobile level-set particle supplies the contact nodes.

Geometry import also computes `searchBoundingRadius()` [m] for broad-phase queries. For each grid node, let `p` be its local position and `d` its signed distance. The field bound is the smaller of the farthest grid-node radius and the largest value of `norm(p) - d` across the grid. The final search radius covers this bound and the surface nodes, with an outward allowance for roundoff. Trilinear interpolation uses the same nonnegative weights for positions and signed distances. Therefore, any sampled point with interpolated distance at most the query sphere radius lies within the sum of the search and query radii. A surface-node query has zero query radius.

Each shape supplies one finite distance per grid node. Surface ranges can be empty. Triangle indices are local to the shape and must be within its supplied surface-node count. Grid products and cumulative table sizes must fit in an `int`. The storage validates all records and reserves room in all four tables before appending any rows. A rejected insertion preserves existing shapes and indices.

Host accessors take a geometry index and, for a sample, node or triangle, a local index. The next shape's offset ends each range, with the table size ending the final range. After adding one or more shapes, call `upload(stream)` to transfer all four tables. `device()` then returns a single read-only view of the four field arrays. In a kernel, add the shape's surface-node offset to a triangle's local vertex index to read the corresponding node.

`setGrid(gridOrigin, gridNodeCountsPerAxis, gridSpacing)` stores the physical spacing [m] in `gridSpacing_` and its reciprocal in `inverseGridSpacing_` [1/m]. A configured grid has a finite origin, at least two nodes along each axis, and a finite positive spacing with a finite positive reciprocal. For a zero spacing, `setGrid()` stores signed infinity and `isValid()` rejects the grid. Updating the grid preserves the stored volume and inertia tensor. The default inverse spacing is zero, so an unconfigured record fails `isValid()`.

Solid volume [m³] and centroidal inertia per unit density [m⁵] have independent accessors, `volume()` / `setVolume()` and `unitDensityInertiaTensor()` / `setUnitDensityInertiaTensor()`. Either property can be set before the grid. For `isValid()`, both radii must be finite and nonnegative. The mass properties must be either zero volume and zero inertia (for example, a fixed wall), or finite positive volume and a finite symmetric positive-definite tensor.

### Interaction defaults

Every data member in `src/interaction/types` has an explicit in-class initializer. Unassigned row indices start at `-1`, counts and end offsets at `0`, scalar physical quantities at `0` and vectors at `{0, 0, 0}`. A new bond starts with `pairType_` set to `PairType::Unassigned` and `damageStarted_` set to `false`.

### Global surface nodes

A `GlobalSurfaceNode` maps one surface node of a level-set particle to its shared geometry. Its row in `GlobalSurfaceNodeStorage` identifies the expanded node. Its two fields are `geometrySurfaceNodeIndex_`, a row in the combined geometry surface-node table, and `ownerParticleIndex_`, a row in the level-set particle table. Both default to `-1` and are set together with `setIndices(geometrySurfaceNodeIndex, ownerParticleIndex)`.

Particles that share a geometry can reference the same geometry surface-node row. To obtain the node index local to the owner, look up the geometry referenced by that particle and call `computeParticleSurfaceNodeIndex(geometry.surfaceNodeOffset())`. It returns `geometrySurfaceNodeIndex_ - surfaceNodeOffset`. For a nodal contact, `LevelSetContact::globalSurfaceNodeIndex_` stores the row of the master's sampling node in the `GlobalSurfaceNode` table. Particles sharing the same geometry surface node have distinct rows in this table.

### Contacts

Each contact point has an ordered master and slave. The 9 fields of `Contact::Layout` are, in order, `MasterParticleIndexField`, `SlaveParticleIndexField`, `ForceField`, `PointField`, `NormalField`, `OverlapField`, `EffectiveMassField`, `NormalForceMagnitudeField` and `NormalElasticEnergyField`. The indices address the endpoint tables for the pair. The model checks bounds and excludes self-contact. Each setter returns `void`.

The point, normal and force are in world coordinates. The normal points from slave to master and positive overlap means penetration. For a nodal level-set contact, the torque on the master about its center is `cross(point - masterPosition, force)`. A sphere-related contact adds its world-frame direct torque (`TorqueField`) to this value to account for rolling and torsional resistance.

| Concrete type | Particle pairs | Fields appended to the base layout |
| --- | --- | --- |
| `SphereRelatedContact` | Sphere–sphere and sphere–level-set, with the sphere as master in the mixed pair. | Direct torque (`TorqueField`), effective radius, and sliding, rolling and torsional spring deformations and elastic energies. |
| `LevelSetContact` | Level-set–level-set, with one record per contacting master surface node. | `globalSurfaceNodeIndex_` (default `-1`), tributary area of the master node, `tangentialElasticEnergy_` and `tangentialSpringDeformation_`. |

`SphereRelatedContact::area()` computes the estimated contact area [m²] on demand as `k_pi * (effectiveRadius * overlap)` when both inputs are positive, and returns zero otherwise. The effective radius is the reduced radius for two spheres and the sphere's radius for a sphere–level-set pair. A kernel can pass its two field values to `SphereRelatedContact::computeArea(effectiveRadius, overlap)`.

A penetrating level-set node's effective mass equals the pair's effective mass multiplied by the node's share of the total penetrating node area. A touching node retains its contact row and area and receives zero effective mass. Each node retains its own tangential spring history, keyed by the two ordered particle indices and the global surface-node row. If that table is reordered, remap the row before reusing the contact history.

Use separate `SphereRelatedContactStorage` batches for sphere–sphere and sphere–level-set contacts so the batch identifies the slave particle table. Each row uses 17 device fields. A `LevelSetContactStorage` batch uses 13 device fields per row.

### Bonds

A `Bond` records a persistent connection between two particles. A new row starts with `PairType::Unassigned` and both particle indices and the bond material index at `-1`. The remaining numerical and Boolean fields start at zero or false. The particle storage types determine the pair type when connecting the bond. On both host and device, `Bond::isValid()` requires an assigned particle pair and a nonnegative bond material index.

| Particle pair | Host call |
| --- | --- |
| Sphere–sphere | `setParticlePair(spheres, referenceMidpoint, referenceNormal, masterParticleIndex, slaveParticleIndex)` |
| Sphere–level-set | `setParticlePair(spheres, levelSetParticles, referenceMidpoint, referenceNormal, masterParticleIndex, slaveParticleIndex)` |
| Level-set–level-set | `setParticlePair(levelSetParticles, referenceMidpoint, referenceNormal, masterParticleIndex, slaveParticleIndex)` |

`spheres` is a `SphereStorage` and `levelSetParticles` is a `LevelSetParticleStorage`. The sphere is master in a mixed pair. At binding, the bond records which endpoint comes first by particle type (sphere first) and then by row within the same table. This order supplies a direction if the two anchors, their normals and the particle centres all coincide. The setter reads both particles' current host poses and normalizes the supplied world normal from slave to master. Given the world reference midpoint `p`, unit normal `n` and reference length `L`, the master and slave anchors are `p + L*n/2` and `p - L*n/2`. The endpoint normals are `-n` and `n`, and both endpoints share the same two world tangents. Each local anchor is relative to its particle centre.

The master stores its local directions in `masterEndpointLocalNormal_`, `masterEndpointLocalTangent1_` and `masterEndpointLocalTangent2_`. The slave stores `slaveEndpointLocalNormal_`, `slaveEndpointLocalTangent1_` and `slaveEndpointLocalTangent2_` in its own body frame. Each direction is a `Vec3` with its own getter and device column.

Bond setters validate their inputs before changing the record. A same-table pair requires two distinct rows. A mixed pair can use the same row number in both tables. The endpoint positions and world reference point must be finite, particle orientations must be unit quaternions, and a supplied reference normal must be finite and nonzero. Both normal-setting paths store a unit direction. Force and torque accept finite components of either sign. Manual length, area, stiffnesses and elastic energies must be finite and nonnegative. A manually assigned material index must be nonnegative.

The circular beam calculation requires finite positive radius, length and Young's modulus, and a Poisson's ratio strictly between `-1` and `0.5`. Inputs outside their domains throw `std::invalid_argument`. Missing storage rows throw `std::out_of_range`. A rejected call preserves the bond's prior state.

Use `setReferenceLength(length)` or `setBeamStiffness(...)` before or after connecting the pair. Changing the length of a connected bond shifts its two anchors along the original reference axis about the same midpoint. After editing the world point or normal with `setReferenceMidpoint()` or `setReferenceNormal()`, call `setParticlePair` with the updated geometry and particle poses to rebuild the local anchors, normals and tangents.

Use `setBondMaterialIndexAndCrossSectionArea(bondMaterial, index, area)` to assign the material index and area. For manually supplied stiffnesses, call `setReferenceLength(length)` and `setStiffness(axial, shear, bending, torsional)`. For a circular beam, `setBeamStiffness(bondMaterialStorage, crossSectionRadius, referenceLength)` uses the previously assigned material index and sets the area, length and four undamaged stiffnesses. An unavailable material row leaves the bond unchanged. For radius `r`, section area `A = πr²`, second moment of area `I = Ar²/4`, polar second moment of area `J = 2I` and shear modulus `G = E/(2(1+ν))`, the stiffnesses in setter order are `EA/L`, `12EI/L³`, `EI/L` and `GJ/L`. Call the beam setter again after changing any of its inputs, including the selected material's elastic properties. Both setup paths retain the material row. It supplies the shared strengths, fracture energies and fracture mode.

`BondStorage::add(const Bond&)` checks `Bond::isValid()` before appending a host row. An unassigned particle pair or material index causes `add` to throw `std::invalid_argument` and preserves the existing rows and upload state.

Each bond carries the force on the master, the direct section torque and the axial, shear, bending and torsional elastic energies. Its fracture history comprises the damage factor, an initiation flag, the effective stress and displacement at onset, the maximum effective displacement, the failure displacement and the mixed-mode critical energy release rate `mixedModeCriticalEnergyReleaseRate()` [J/m²] fixed at onset. The seven history values have read-only accessors on `Bond`. The model or solver writes the corresponding `BondStorage` columns through `bonds.host<Field>(row)` or a device view's `get<Field>(row)`. Call `upload(stream)` before first device use and after adding or removing rows. A successful full upload enables field transfers.

### Contact history records

Before rebuilding the contact tables, capture the spring state of the preceding force evaluation. History records are grouped by the owner identified by `ContactHistoryRange`. The record stores the slave particle row within the corresponding batch and the spring displacements needed in the next step.

| History record | Range owner | Stored fields in layout order |
| --- | --- | --- |
| `SphereRelatedContactHistory` | Master sphere row, in separate sphere–sphere and sphere–level-set batches. | `slaveParticleIndex_`, `slidingSpringDeformation_`, `rollingSpringDeformation_`, `torsionalSpringDeformation_`. |
| `LevelSetContactHistory` | `globalSurfaceNodeIndex` of the master sampling node. | `slaveParticleIndex_`, `tangentialSpringDeformation_`. |

On the host, `capture(contact)` copies the slave index and spring state. For a rebuilt contact in the same endpoint order, select its owner's previous range and call `tryRestore(contact)` on the rows in that range until the slave matches. A match copies only the spring displacements. A fresh contact starts with zero spring state, and a failed match preserves its current values. Separate global surface-node ranges keep the histories of different nodes on the same particle pair independent. Use `SphereRelatedContactHistoryStorage` and `LevelSetContactHistoryStorage` for the corresponding history batches.

### Spatial grid records

| Operation | CPU entry points | GPU entry points |
| --- | --- | --- |
| Update particle-to-cell mapping | [updateParticleGridCellMapping.h](src/execution/cpu/updateParticleGridCellMapping.h) | [updateParticleGridCellMappingKernel.h](src/execution/gpu/updateParticleGridCellMappingKernel.h) |
| Search for contacts | [contactSearch.h](src/execution/cpu/contactSearch.h) | [contactSearchKernel.h](src/execution/gpu/contactSearchKernel.h) |

Both backends use the same launcher names. GPU overloads take a CUDA stream as the last argument. Grid cell hashes and search bounds are defined in [Indexing.h](src/math/Indexing.h). The geometric criteria for a candidate pair are defined in [contactDetection.h](src/execution/sharedCore/contactDetection.h).

In `src/spatialGrid/types/`, `GridCell` stores a cell hash and the half-open range `[sortedParticleRowBegin, sortedParticleRowEnd)` into the hash-sorted particle table. Each `SortedGridParticle` row stores the cell hash and the particle's original storage index. Entries with the same hash are contiguous within a grid. Both hashes use `std::int64_t`. Particle indices and sorted row offsets use `int`. All five fields default to `-1` (unassigned).

The solver's `SpatialGridStorage` owns `GridCellStorage` and `SortedGridParticleStorage` for one particle population. Both tables provide const access to their host records. Only the grid configures their row counts. The solver derives the cell dimensions from the particles. Each `SpatialGridStorage::GridLevel` stores the largest actual particle diameter assigned to it in `maximumParticleDiameter`. For a positive maximum diameter D and original axis length L, each level uses `clamp(floor(L / D), 1, 65536)` cells independently on each axis. A short or zero-length axis takes one cell. When an axis reaches the cap, its cells widen automatically to cover the full extent. For every positive L, the actual cell width is L divided by the final cell count. The solver owns this limit. A level with zero maximum diameter has one logical cell per axis. Each level also caches `maximumSearchRadius` for candidate traversal. It is the largest sphere radius or conservative level-set search radius among its particles. Each upper domain bound must be at least its lower bound. Equal bounds expand to a positive width for coordinate mapping and retain one cell on that axis in every level.

Use `build(spheres, minimumBoundary, maximumBoundary)` or `build(particles, geometries, minimumBoundary, maximumBoundary)` for an adaptive grid. Sphere diameters come from their radii and level-set diameters from shared geometry bounding radii. The finite-mass diameter ratio selects one band up to 4, two up to 16 and three above 16. The band thresholds assign particles to levels. After assignment, each populated level uses its own maximum particle diameter to size the cells. Infinite-mass particles occupy a separate final level. Each level preserves the original particle order during assignment and reserves one sparse cell row per particle. Each level can address up to 2^48 logical cells.

For direct grid searches, call `launchUpdateParticleGridCellMapping(grid, particles)` after `build()` and after particle motion. With a positive sphere-pair skin, the sphere candidate rebuild updates the grid mapping. It hashes current host positions within each initialized level, sorts by cell hash and original particle index, and updates the half-open sorted-row range for each occupied cell. The domain, cell dimensions and particle-to-level assignment come from `build()`. Initialize the layout again when the domain, particle sizes, mobility, geometry bounds or population membership change. CPU queries read the last CPU mapping update. Within each sparse level, occupied cells precede unused rows with hash `-1`.

For GPU execution, upload the initialized grid and particles on the owning GPU, then call `launchUpdateParticleGridCellMapping(grid, particles, stream)`. After motion, repeat the mapping update with current device positions. The GPU stably sorts by cell hash within each level, starting from the original particle index order saved by `build()`. CPU and GPU therefore use the same original-index order for ties on every update. The GPU writes the cell ranges and sorted particle rows on the supplied stream. For sparse levels it also publishes each occupied range end. Acquire a fresh `readOnlyDevice()` view for contact search. Update the mapping on the CPU if host queries are needed. A new `build()` or a CPU mapping update invalidates the device tables in their storages. `upload(stream)` copies the current host mapping and publishes the occupied ends of those host rows for GPU use.

### Neighbor search and contact history ranges

Each search owner has one `NeighborRange` row. Counting sets `count_`. An inclusive scan of the counts sets `endOffset_`. Both default to zero. After the scan, `beginOffset()` returns `endOffset_ - count_` and `endOffset()` is one past the last entry. For counts `[2, 0, 3]`, the end offsets are `[2, 2, 5]` and the middle owner has the empty range `[2, 2)`.

After uploading the range table, call `NeighborRange::launchComputePrefixSumOnDevice(ranges, stream)` to scan the current counts in parallel on the owning GPU. The scan and its workspace allocation and release are queued on that stream. It writes the inclusive totals to the device end-offset column in owner order. A negative count or a total exceeding `INT_MAX` marks that offset and all subsequent offsets as `-1`. Contact and candidate storage reject a negative final offset before filling the rows. An empty table has a total of zero. Host code can supply known offsets with `setEndOffset()` or download `NeighborRange::EndOffsetField` to read the GPU offsets.

| Entries in the range | Owner used to index the range table |
| --- | --- |
| Sphere–sphere or sphere–level-set contacts and their history | Master sphere row, with a separate table for each pair type. |
| Level-set–level-set candidate particles | Master level-set particle row. All surface nodes of that particle use its candidate list. |
| Level-set–level-set node contacts and their history | `globalSurfaceNodeIndex`, the sampling node's row in the `GlobalSurfaceNode` table. |

A `ContactHistoryRange` stores only `endOffset_` from the previous step's contact ranges. Its default is zero. The first owner's history starts at zero and every later owner's history starts at the preceding row's end offset. Within that range, the slave particle index identifies the previous contact. These boundaries refer to the previous contact history table throughout the current search.

A `LevelSetParticleNeighbor` stores the slave index and two area sums [m²]. The master's candidate range identifies the master. The slave index defaults to `-1` and both areas start at zero. Each search computes `totalContactArea_` from all detected nodes and `totalPenetratingNodeArea_` from the nodes with positive overlap. A penetrating node receives the fraction `contact.area() / totalPenetratingNodeArea` of the pair's effective mass. A touching node receives zero mass. A pair with only touching nodes has zero penetrating area.

Use `NeighborRangeStorage`, `ContactHistoryRangeStorage` and `LevelSetParticleNeighborStorage` for these three tables. Each concrete interaction record has a matching `<Record>Storage.h` header that defines its public storage type as `HostDeviceStorage<Record>`. The common `Contact` base supplies the fields inherited by the two concrete contact tables.

### Interaction storage design

`SphereRelatedInteractionStorage` and `LevelSetInteractionStorage` own the tables listed below. A model with both particle families uses three instances, `sphereSphereInteractions_` and `sphereLevelSetInteractions_` of type `SphereRelatedInteractionStorage`, and `levelSetInteractions_` of type `LevelSetInteractionStorage`. In both sphere batches the master is a sphere. The batch selects the slave particle table, so the same numeric slave index can refer to a sphere in one batch and a level-set particle in the other.

| Table role | `SphereRelatedInteractionStorage` | `LevelSetInteractionStorage` |
| --- | --- | --- |
| Current contact ranges | `NeighborRangeStorage contactRanges_`, one row per master sphere | `NeighborRangeStorage nodeContactRanges_`, one row per global surface node |
| Current contacts | `SphereRelatedContactStorage contacts_` | `LevelSetContactStorage contacts_` |
| Previous contact ranges | `ContactHistoryRangeStorage contactHistoryRanges_`, one row per master sphere | `ContactHistoryRangeStorage contactHistoryRanges_`, one row per global surface node |
| Previous contact histories | `SphereRelatedContactHistoryStorage contactHistories_` | `LevelSetContactHistoryStorage contactHistories_` |
| Persistent bonds | `BondStorage bonds_` | `BondStorage bonds_` |
| Expanded surface nodes | — | `GlobalSurfaceNodeStorage globalSurfaceNodes_` |
| Candidate particle ranges | — | `NeighborRangeStorage particleNeighborRanges_`, one row per master level-set particle |
| Candidate particles and contact area sums | — | `LevelSetParticleNeighborStorage particleNeighbors_` |

Each class exposes its tables through mutable and const accessors named after the members, such as `contacts()`, `bonds()` and `nodeContactRanges()`. Each table also supports independent transfers. For example, after changing the contact row count, call `contacts().upload(stream)` before using its device view. The model supplies the particle, geometry and material tables and routes each bond to the batch matching its `Bond::PairType`.

After the inclusive scan, the last active owner's `NeighborRange::endOffset()` gives the contact total for the batch. An empty range table gives zero. Sphere batches use `contactRanges()` and level-set batches use `nodeContactRanges()`. `contactCount()` reads the host ranges. A CUDA kernel reads the final offset through the corresponding storage class's static `contactCount(ranges)` member. Once the GPU scan completes, `downloadContactCount(stream)` reads the final integer on the owning GPU, ensures the device contact table has room, and stores and returns the active count. It leaves the host range records untouched. A full upload initializes the cached device count from the host ranges, including when restoring an archive.

Acquire the writable contact view after calling `downloadContactCount(stream)`, since growing a device column can change its address. Existing device contacts survive growth and new rows have the contact type's defaults. A smaller count reuses the current buffer. Force evaluation and history capture use the active prefix `[0, contactCount)`.

Device growth leaves `contacts().size()` and existing host contacts unchanged. A full or selected-field download then extends the host table to the device view's row count. A selected-field download fills only those fields, leaving other fields at their previous values or at their defaults in new host rows. Until then, a selected-field upload writes only the existing host prefix. An explicit full upload makes the host row count authoritative again.

Before the next contact search, call the batch's `captureContactHistory(stream)` while the preceding range ends and contacts are still available. The batch uses the cached device contact count and copies the active rows and all owner end offsets to its history tables on the same stream. Sphere batches copy the slave index and sliding, rolling and torsional spring deformations. The level-set batch copies the slave index and tangential spring deformation for each contacting master node. The snapshot has exactly one device history row per active contact and one range end per owner, including owners with zero contacts. A scan larger than the current contact buffer is rejected before the snapshot changes. Host history rows are refreshed by an explicit download. Keep that previous pair of tables available until history restoration finishes. Contact search leaves persistent bonds and their damage history intact. The level-set batch reuses its global surface-node mapping across steps while particle rows and their surface-node assignments are stable. Appending owners extends the active ranges with empty ranges at their previous end offset. The history ranges resize, and the next capture fills their offsets from the active ranges. When remapping node indices, keep the active contacts and their history aligned with their owners.

### Building and uploading an interaction layout

Call `sphereBatch.build(spheres)` or `levelSetBatch.build(particles, geometries)` when the owner topology changes. Both prepare the host layout without accessing the GPU. Sphere contact and history ranges have one row per sphere. Level-set candidate ranges have one row per particle, and contact and history ranges have one row per surface node. The level-set batch also rebuilds the host node mapping in particle and local-node order. Both builds preserve existing range rows. New contact and candidate ranges start at zero. Each new history range ends at the previous final history offset, or at zero when the history range table was empty. Handle deletions and remap affected ranges and histories before calling `build`. If an owner count is smaller than an existing host or device range, `build` rejects the input before changing the layout.

CPU searches can use these tables immediately. For a GPU search, call `batch.upload(stream)` after `build`. It copies the host rows of every table to the device, including the contacts, ranges, histories and bonds. The level-set batch also uploads its global surface-node mapping, particle neighbor ranges and candidate entries. Each device table takes its host row count, including zero. `batch.download(stream)` copies the same tables back to the host. The solver uses these batch transfers in `initialize()` and `finalize()` for interactions assigned to the GPU.

Every `upload(stream)`, including solver initialization, first checks that corresponding host tables have the required lengths, that each range's device length fits its host length, and that range fields agree in every row present on both sides at upload time. A mismatch throws `std::invalid_argument`. The host layout prepared by `build` remains available. Before editing and re-uploading a running GPU batch, download the device results that must survive, including spring histories, bond damage and their associated range values. After a successful upload, host and device ranges have matching lengths and values. The next search writes owner counts and scans the ranges before reading the active total.

Before CPU contact search, `captureContactHistory()` copies the preceding active spring state and range ends for restoration during the search. When switching backends, explicitly synchronize the particle, interaction and history tables needed by the next backend.

## 3. Solver workflow and execution backends

Write floating-point formulas directly for the physical range of the solver. The caller supplies values within that range. Keep array bounds, index conversions and allocation sizes checked. Host setters and storage insertion functions check their inputs during model construction. Particle, geometry and material row indices supplied to the solver must refer to its corresponding tables. Code in `execution/cpu`, `execution/gpu` and `execution/sharedCore` uses those inputs directly. This includes time steps, particle and material bindings, and material parameter ranges. Branches inside an update implement the physical law or the numerical method, such as prescribed motion at infinite mass, contact separation and irreversible bond fracture.

The shared-core headers are `contactDetection.h`, `contactFunction.h`, `bondFunction.h` and `motionFunction.h`. Each exposes ordinary host/device functions with concrete scalar or math types such as `Real`, `Vec3`, `Mat3` and `Quaternion`. Function templates, domain records and storage views are outside this interface. The CPU or GPU caller selects the fields and passes their values or references. Each call corresponds to a physical update, such as the force on one contact or the advance of bond damage. Mutable output references precede const references and scalar values.

### Particle motion integration

`execution/sharedCore/motionFunction.h` advances linear velocity and position for both point masses and rigid bodies. Rigid bodies also advance angular velocity and orientation. Call `integrateLinearVelocity` and `integratePosition` for translation, and `integrateAngularVelocity` and `integrateOrientation` for rotation. Each function updates its first argument in place.

Start with assembled forces and torques. Apply a half-step velocity update to all particles, advance all positions and orientations by one full step using those velocities, recompute the forces and torques at the new poses, then apply the second half-step velocity update. Gravity is an acceleration added during each velocity update. The rotational update evaluates Euler's equation in body coordinates with the body-frame inertia tensor. The pose update uses the world angular velocity to advance and normalize the body-to-world quaternion.

At a fixed orientation the rotational kick adds the applied torque impulse to world angular momentum. During the anisotropic pose update, the solver holds world angular momentum fixed, advances with the midpoint angular velocity and reconstructs angular velocity from the new orientation. The zero-inverse-mass path preserves both velocities during the force update. Such a body can stay stationary or move at prescribed linear and angular velocities during the pose update. A zero interval leaves the state unchanged.

### Contact detection

`execution/sharedCore/contactDetection.h` evaluates one candidate pair or surface node at a time. The normal points from slave to master in world coordinates. Only candidate searches pad the squared radius for roundoff. Sphere pairs with center distance squared greater than the squared sum of their radii have no contact. For accepted pairs the overlap is `max(0, radiusSum - centerDistance)`. Zero overlap gives zero force, including dashpot damping. Every positive geometric overlap participates in the force calculation. For two spheres the contact point lies halfway between their facing surfaces. Coincident centers have no unique normal and yield no contact.

For a sphere or a master surface node against a slave level set, transform the world query position with `inverseRotateUnit(slaveOrientation, queryPosition - slavePosition)`. Pass this local position to `findLevelSetCell`. Each axis includes its first grid node and excludes its last node, where an interpolation cell would extend beyond the stored samples. For sphere queries, the stored distance field must cover the centers of spheres that can touch the shape. If the lookup succeeds, gather its eight signed distances in the returned order. CPU search borrows each shape's contiguous samples through `GeometryStorage::signedDistanceData(geometryIndex)` and reads the eight local indices. On the device read `SignedDistance::ValueField` at `signedDistanceOffset + localIndex`.

On each axis, cell lookup locates the nearest node at `fma(nodeIndex, gridSpacing, gridOrigin)` and returns the signed offset from that node in grid spacings. Midpoint ties use the lower node. An internal face belongs to the cell starting there. The outer upper face is excluded. Distance and gradient interpolation start at the upper endpoint for a negative offset and the lower endpoint otherwise. This preserves small displacements on both sides of a face without clamping the interpolation coordinate. The two level-set detectors use the trilinear signed distance and its outward gradient. Both detectors reject a negative computed overlap, retain exact zero as touching and preserve every positive overlap. Candidate bounds allow for coordinate transforms and interpolation roundoff, but these margins never enter the overlap calculation. A flat cell has no contact normal. For a sphere, overlap equals radius minus signed distance. The contact point bisects the penetration segment, at an offset of `radius - overlap / 2` from the sphere center toward the slave surface. For a surface node, overlap equals the negative signed distance and the contact point bisects the penetration segment. Search keeps the total touching and penetrating area in `totalContactArea()` and the sum of areas with positive overlap in `totalPenetratingNodeArea()`. Only the positive-overlap area determines the effective mass used by the nodal dashpots.

The CPU entry points in `execution/cpu/contactSearch.h` use the mapping for the current host positions. The overloads in `execution/gpu/contactSearchKernel.h` take a CUDA stream and use current device positions. Both traversals expand the search interval by a roundoff allowance derived from the position relative to the grid origin and the search radius, then convert its endpoints to cell indices. An endpoint close to a grid face can include the adjacent cell. Sphere–level-set pairs use the conservative search radius before sampling the signed distance. For level-set pairs, the master supplies its node extent and the slave supplies its field search bound. These candidate checks include roundoff at tangency. Use a separate sphere contact batch for each of the first two searches.

| Search | Search owner and contact rows |
| --- | --- |
| `launchSearchSphereSphereContacts` | A mobile sphere owns its contact with a fixed sphere. Of two mobile spheres, the smaller radius owns the pair, with equal radii ordered by original sphere index. The owner and spring history stay stable when other particles change the grid bands. Each pair yields at most one contact. |
| `launchSearchSphereLevelSetContacts` | Each sphere queries the level-set grid and remains the master even when it is fixed. The contact uses the sphere center to sample the slave geometry. |
| `launchSearchLevelSetLevelSetContacts` | Each mobile particle starts at its own grid level and visits coarser mobile levels and the final fixed-particle level when present. Of two mobile particles, the smaller surface-node radius supplies the nodes, with ties broken by original index. Features sampled only by the slave can escape this one-sided search. Each penetrating or touching master node yields one contact per matching slave. |

All three searches skip pairs of fixed bodies. On the CPU, OpenMP workers search contiguous blocks of original owner rows. Each interaction batch reuses a buffer for each block in owner order. The search prepares sufficient host capacity for every output table before publishing results. A single block can transfer its allocation directly. A multiple-block merge reuses existing table capacity when possible and publishes large batches in parallel into disjoint row ranges. The interaction layout records each level-set particle's global surface-node range. For a level-set pair, the worker prepares the slave image, field data and pair effective mass once, processes all master nodes and accumulates both areas, then assigns the effective mass to each buffered node. Each candidate node is sampled once per slave. Build the CPU sources with OpenMP enabled to use multiple workers. The same functions also run serially.

On the supplied CUDA stream, each search enqueues counting and the inclusive scan, waits for the final offset read to reserve enough device rows, and fills the active prefix. The level-set search does this for both particle candidates and node contacts. Its count pass completes both area sums for each pair before the fill pass computes the nodal effective masses.

The returned count is the active length. Contact writes are ordered on the same stream. Each reused row starts with zero forces and energies. A matching history restores the spring deformations using the owner range and slave index. Use the returned count as the valid contact length for assembly and output. The next load evaluation captures the updated springs from this active prefix before replacing the contact ranges.

### Verlet candidate caches

A positive sphere-pair skin lets `SphereSphereVerletStorage` retain the
sorted candidate spheres and their build positions. The sphere grid is
updated when the candidate table is built again. Each search evaluates the
current positions and restores contact history using the ordered pair.
The direct path uses a zero skin.

Level-set pairs can reuse particle candidates and master surface-node
candidates in separate tables. The solver checks reference positions and
orientations before reusing them. A rebuilt particle table invalidates the
surface-node table. The candidate tables bound the search. Contact
positions, normals, overlaps and loads use the current poses.

An optional local-axis envelope lets an infinite-mass level-set wall rotate
about the configured axis while its conservative bounds remain valid.
The motion bound adds the translation distance to the bounding radius
multiplied by the full chord length between the reference and current unit
axes. A separate sphere-center envelope uses the largest configured sphere
radius to reject sphere–wall queries before exact SDF sampling.

The solver recreates the caches at initialization, including after a
checkpoint load. Geometry records preserve a selected envelope axis in the
optional `verlet_envelope_axis` checkpoint field.
[Configuration](doc/Configuration.md#contact-search-caches)

### Execution preconditions

Model insertion establishes material and bond bindings. Initialization prepares grid mappings, owner ranges and device storages. CPU, GPU and shared execution functions consume these inputs directly. The solver observes CUDA launch errors at the dispatch boundary. Allocations and CUDA library operations propagate failures when they occur.

Validate finite values and ordinary parameter ranges at insertion, configuration, or once at an external entry point before its step loop. Keep time-stepping loops, particle and pair loops, and their helpers free of extra numerical validation such as `isFinite()`. Keep the checks required to protect divisions and document unchecked denominators.

Execution keeps the branches that handle empty workloads, CUDA thread bounds, contact and fracture criteria, and zero or degenerate divisors. The representable range of computed contact counts belongs to the range type.

### Assembling particle forces and torques

After contact detection restores spring histories, call `launchClearParticleLoads` once per particle storage and call `launchAssembleInteractionForces` once per interaction batch. Add external forces and torques only after all contacts and bonds have contributed to the particles. For sphere–sphere and sphere–level-set pairs pass the particle storage(s), the mutable interaction batch, the particle material table, the linear contact material table, the bond material table and the time step. For level-set–level-set pairs pass the particles, the mutable batch, the level-set contact material table, the bond material table and the time step. On the GPU, pass the active contact count returned by the current batch's detection immediately before the time step and the owning CUDA stream last. The assembler launches threads for that many contacts and independently processes bonds when the count is zero. Order history capture, detection, assembly and integration on the same stream.

Use `ensureParticleMaterialCount(particleMaterialCount)` to size a contact material table for all unordered particle material pairs. Bind a contact material with `setParticleMaterialIndices(particleMaterials, first, second)`, then call `LinearContactMaterialStorage::add` or `LevelSetContactMaterialStorage::add` with that record. The call checks the entire record with `isValid()` before expanding the table or replacing an existing pair. It writes the valid record at `unorderedPairIndex(first, second)` and returns that row. Adding (1,2) or (2,1) targets row 4. If the table is shorter than five rows it grows to five. Repeating the pair leaves the length unchanged and the last record wins. Gaps and explicitly preallocated rows receive their ordered pair indices and valid default coefficients. Default LS pairs have zero normal and tangential stiffness per unit area. The first upload and any upload after growth must transfer the full table. After an in-place replacement in an uploaded table, use a full or selected-field upload to transfer the changed coefficients.

In a force evaluation the CPU loop or CUDA kernel reads the current contact geometry, kinematics and material coefficients, advances its spring state by the supplied time step once, and writes the force, normal force magnitude and elastic energies back to the contact. Sphere-related contacts also write the direct rolling and torsional torque. Call `captureContactHistory` before the next detection to retain the resulting springs.

Each contact contributes the freshly computed world force F to the master and −F to the slave. Their torques about their centers are `cross(masterArm, F) + directTorque` and `cross(slaveArm, -F) - directTorque`, with both arms pointing from the particle center to the contact point. The direct torque is zero for a level-set node. Loads add to each particle's running totals, including reactions on fixed particles. Serial CPU loops add directly. In parallel, each CPU worker combines consecutive level-set node contact contributions to the same master before atomically adding that total. Parallel slave loads and other parallel contact and bond loads use atomic additions. Only rows in the active prefix from the final contact range end offset participate.

For each intact bond in its assigned batch, the CPU loop or GPU thread rotates the endpoint arms and directions, then calls `computeBondForceAndTorques` for the undamaged elastic response. With fracture enabled, `updateBondDamage` uses the material at `bondMaterialIndex` and the trial section loads. `applyBondDamageToResponse` scales the force, endpoint couples and energies before the caller adds each force lever arm and accumulates the particle loads. A bond that breaks contributes zero in that evaluation and retains its damage history on subsequent evaluations. Assembly commits bond damage from the current trial loads even when the contact spring time interval is zero.

### Single-contact updates

`execution/sharedCore/contactFunction.h` calculates sphere-related and level-set contact responses from the contact geometry, particle kinematics, material properties and spring history. Both contact types call `updateContactForceAndSpring` to advance the tangential spring and compute the contact force. Sphere-related contacts call `updateSphereContactTorqueAndSprings` to advance the rolling and torsional springs and compute their torque. The wrappers `updateContactForceAndEnergies` and `updateSphereContactTorqueAndEnergies` also write the corresponding elastic energies. The assembly entry points select the coefficients using the two particle material indices and update the contact and both particles together.

The relative velocity is the master's contact-point velocity minus the slave's. For positive overlap, the signed normal force includes the dashpot. Its absolute value sets the friction limit. Elastic radial return updates each spring history, then only the admissible fraction of the dashpot force is added. In the Hertz model, normal damping uses tangent stiffness and normal elastic energy is two fifths of elastic force times overlap. Nonpositive overlap clears the force, energies and all spring histories. For LS nodes, stiffness uses tributary area, prescribed pair damping uses the node's area fraction and derived damping uses the node's effective mass directly.

Sliding histories for sphere and LS contacts, and rolling histories for sphere contacts, retain their length when projected into the current tangent plane. The update adds the current step's displacement after this projection. If a nonzero history is parallel to the new normal within numerical tolerance, use a deterministic perpendicular direction with the original length. Sphere-related history stores the prior contact normal. Restoring torsion takes its signed component along that normal and carries the same component along the current normal.

### Single-bond updates

`computeBondForceAndTorques` in `execution/sharedCore/bondFunction.h` follows the FunDEMBeta elastic bond formula. It computes the axis from slave to master, axial displacement, four elastic energies, the force on the master, section torque and the two signed endpoint couples. Its four coefficients are `B1 = axialStiffness`, `B2 = shearStiffness * referenceLength²`, `B3 = bendingStiffness - B2/4 - torsionalStiffness/2` and `B4 = torsionalStiffness`. For the final force `F` on the master, the torques about the particle centres are `masterEndpointTorque + cross(masterArm, F)` and `slaveEndpointTorque + cross(slaveArm, -F)`. The bond strength calculation uses the direct section torque from bending and torsion. When the two anchors coincide, the bond axis follows the normalized difference between the slave and master endpoint normals. If the normals also coincide, the axis follows the direction from the slave centre to the master centre. When both centres coincide, the common normal takes a sign fixed at binding: negative for the first endpoint acting as master, positive for the second. With this rule the axis reverses under endpoint exchange and rotates with the pair.

An undamaged bond with fracture disabled responds elastically. Strength-only fracture follows FunDEMBeta. A shear capacity of zero or less causes immediate fracture. For a positive capacity, fracture requires `normalStress > tensileStrength` or `shearStress > shearCapacity`. Equality preserves the bond. CPU and GPU round the products used in endpoint rotation, trial loads and section stresses before summation so the strict comparison sees the same inputs on both backends. With stiffness softening enabled, FunDEMGamma follows FunDEMBeta and checks strength at the end of each step. The first trial state to reach the criterion sets the onset stress, effective displacement and Benzeggagh–Kenane toughness. A step that overshoots the tensile threshold therefore records the overshot stress. If the resulting failure displacement is at or below the onset displacement, the bond breaks in that step. The maximum effective displacement and damage persist across unloading and reloading. A partially damaged bond retains its axial compression stiffness. A fully broken bond transmits zero force and torque and stores zero elastic energy, including on subsequent compression.

### Solver framework

`applyPrescribedMotionCpu()`, `applyPrescribedMotionGpu()` and `applyPrescribedMotionHybrid()` can set position, orientation, linear velocity and angular velocity before the solver searches for contacts. The external-load callbacks later read those fields and write force and torque. On the CPU, index the borrowed view with `sphereStates[i]` or `levelSetParticleStates[i]`. GPU hooks use the borrowed field views and the solver stream. Hybrid gives the device sphere view and host level-set view to each hook. For external loads, it also supplies const sphere-related tables and a host-only const level-set–level-set interaction view. The default Hybrid hooks call the CPU and GPU hooks with empty views for the population handled by the other backend. The solver owns the tables and their lengths throughout each callback.

`DEMSolver` owns two particle tables, four material tables, the geometry, the sphere and level-set grids, and the three interaction tables for sphere–sphere, sphere–level-set and level-set–level-set pairs. CPU operations use the host rows. Single-GPU operations use the device columns of the same storages on the selected stream. Output reads the required fields back into those storages.

Derive from `DEMSolver` and override `configure()` to assemble the model before calling `initialize()`. The protected configuration setters, `add` overloads and const table accessors are available to the derived solver. Register materials and geometry first, then bind particles to the corresponding tables of this solver. The particle mass and inertia then use the same material and geometry rows as contact calculations. The solver checks sphere material indices, level-set material and geometry indices, and both material indices of each contact pair before insertion. An index outside the solver's corresponding table throws `std::out_of_range`.

In `configure()`, bind bond endpoints using this solver's `spheres()` or `levelSetParticles()`. Use the index returned by `add(bondMaterial)` and its material row to configure the bond material and area, then call `add(bond)`. The solver selects the interaction table by pair type and checks the endpoint and material row indices. The actual material row must have a positive bond cross section if its fracture law is enabled. The returned bond index is local to the selected interaction table.

Configure with `FUNDEMGAMMA_ENABLE_CUDA=OFF` to build the host solver
with a C++ compiler. CMake publishes
`FUNDEMGAMMA_HAS_CUDA` through its targets. CUDA device interfaces and sources
are compiled only in CUDA-enabled builds, while shared fixed-size arrays use
the C++ standard library in CPU-only builds. Selecting GPU or Hybrid in a
CPU-only solver reports an unavailable backend during configuration.

Call `setExecutionCpu(cpuThreadCount)`, `setExecutionGpu(gpuDeviceId)` or `setExecutionHybrid(cpuThreadCount, gpuDeviceId)` during configuration. CPU selects host-only execution and sets the requested OpenMP thread count. GPU selects a visible CUDA device and sets one OpenMP thread. Hybrid selects a visible CUDA device and sets the requested OpenMP thread count. These settings take effect on the calling thread. The solver defaults to CPU mode and uses the calling thread's OpenMP setting until configured.

Call initialization, stepping and finalization on the configured host thread while keeping its OpenMP setting and selected CUDA device. Each storage binds its device columns to the first GPU used for them.

`DEMExecutionMode::Hybrid` integrates spheres on the GPU and level-set particles on the CPU. The GPU searches sphere–sphere and sphere–level-set contacts and assembles the contacts and bonds of both batches. The CPU updates the level-set grid, searches level-set–level-set contacts and assembles the loads of that batch. A Hybrid model with no spheres stays in Hybrid mode. In the Hybrid path, the solver uploads the level-set grid and the four level-set kinematic columns for the mixed search and force calculation. It reads the resulting level-set force and torque columns back before adding the CPU level-set–level-set loads. Sphere loads remain on the GPU. The Hybrid external-load callback then updates both particle views.

The execution mode, CPU thread count, GPU device, output directory, animation output interval and extra animation fields are fixed during initialization. The first successful `initialize()` locks these settings for the lifetime of the solver. Initialization prepares the contact material tables, builds both grids and the three interaction layouts, and uploads the tables used by the selected GPU path through their `upload(stream)` methods. It evaluates loads at the current step, including during continuation and after checkpoint restore. This evaluation uses a zero spring interval and keeps the step and time fixed. The first successful initialization fixes all domain bounds and the enabled periodic axes for the lifetime of the solver. A restored solver keeps the saved periodic axes and the bounds on those axes. Before its first successful initialization, the bounds on nonperiodic axes can be adjusted. In Hybrid, the CPU mapping update uploads the level-set grid after filling it.

`Configurating` allows additions, ordinary setters and `initialize()`. Successful initialization enters `Stepping`, which allows integration and finalization. An initialization error returns to `Configurating`. After a failed first preparation, configuration can be corrected and retried. Call lifecycle methods outside the callbacks.

Call `finalize()` in `Stepping` to make the results available on the host. `run()` calls it when the step loop finishes. CPU results are already in the host tables. GPU execution downloads both particle populations, contacts, ranges, histories, bonds and level-set candidates. Hybrid downloads the spheres and both sphere-related interaction batches. The level-set particle states and level-set–level-set results are already in host storage. After downloading results, `finalize()` returns to `Configurating` and unlocks additions and ordinary settings. A failed download leaves the solver in `Stepping` so `finalize()` can be retried. The next initialization rebuilds the spatial grids and prepares the interaction tables. Configure bonds from the latest host particle poses after finalization.

The solver calls prescribed-motion hooks before grid mapping and contact search. Its `updateParticleLoads` functions capture history from the preceding active contact tables before contact search. Large host histories and range tables are copied in parallel. They assemble contact and bond loads and then apply external and coupling loads. The GPU callbacks and history captures use the supplied stream. In Hybrid, sphere-related histories stay on the GPU and level-set–level-set history stays on the host.

The default time step is `1.e-6` s. `setTimeStep()` accepts positive, finite values. `step()` requires `Stepping`. The first step after initialization uses its refreshed forces and torques for the first half kick. Subsequent steps in the same run use the preceding step's loads. Each step advances the poses, captures the preceding contact state, searches and updates loads, and completes the second half kick. An exception during integration or load evaluation propagates to the caller. The step index and time retain their previous values, but particle and interaction tables can contain a partial step. End the solve and discard the solver instance after such an error.

`run()` returns immediately in `Configurating` when the stopping step has already been reached. With steps remaining, it calls `initialize()`, which writes the shared animation geometry in HDF5 builds. An initialization at step zero with steps remaining writes the initial animation frame after evaluating the loads, including after loading a checkpoint. New loads and interactions contribute during initialization and are used for the next half kick. A restored run uses the checkpoint contact tables as the history source for this first search.

After each complete step, `run()` writes an animation frame when the global step index is a multiple of the positive animation interval. `addSteps(stepCount)` sets the stopping step to the current step index plus `stepCount`. Once that step is reached, `run()` calls `finalize()` and publishes a fast-start archive in HDF5 builds. If a scheduled frame fails, the solver preserves the completed step and time, calls `finalize()` and propagates the error. A subsequent run advances to the next step and follows the same animation interval.

### Animation file output

`data/AnimationOutput.h` provides host-side `writeGeometryLibrary()` and `writeAnimationFrame()`. Link `FunDEMGamma::output` when HDF5 development headers and libraries are available. In HDF5 builds, `DEMSolver::initialize()` writes `animation/geometry.vtkhdf` once per initialization from the current geometry table. All frames share the library. Further runs on the same solver retain earlier frames. A solver created from a checkpoint starts a new recording at step zero. Each geometry block keeps its original row ID, local node coordinates, and local triangle connectivity. The solver writes `animation/frame_step_<step>.vtkhdf` with a zero-padded global step number. It reads the available host rows and downloads the GPU-backed particle and interaction tables when writing during a solve. Hybrid uses the host level-set particles and level-set–level-set interactions.

After publishing each animation frame, the solver refreshes `animation/animation.pvsm` using the saved frames and the shared geometry library. `run()` refreshes the scene again after finalization. Open the scene with **File → Load State** in ParaView 6.1 to play the saved geometry and poses.

The particle blocks contain stable body IDs, positions, velocities and either sphere radii or level-set geometry IDs. Level-set orientations are stored as `wxyz` for positioning the mesh. The contact tables contain active contact points, normals and signed normal forces, with traction positive. Bond tables contain the world anchor midpoint and normal stored by the latest bond force evaluation, and the damage factor. A broken bond keeps its last evaluated point and normal. In each interaction `id1` is the slave and `id2` is the master.

Use `AnimationOutputFields` to register additional stored columns by member field tag. For example, `fields.spheres.add<PointMass::InverseMassField>("inverse_mass")` adds the host sphere inverse mass. In `DEMSolver::configure()`, call `setAnimationOutputFields(fields)` to save the extra selections. Field names must be single HDF5 dataset names and unique within their group. Contact and bond extensions also reserve their default dataset names. An empty selection uses the default columns. Field configuration is available in builds without HDF5. Additional particle columns are under `/fundem_gamma/particle_fields` and interaction columns are in their existing interaction groups. The geometry cross-file reference and the bond fields are FunDEMGamma extensions to the ON-DEM prototype.

### Fast-start archives

In an HDF5 build, a successful `run()` with steps publishes `restart.fstart` at the root of the configured output directory, which defaults to `output/`. A DEM checkpoint consists of this file alone. A version 3 coupled checkpoint also has a sibling named `restart.<extension_kind>.<checkpoint_id>.fstart`, with extension kind `sph`. The solver publishes the companion before replacing the stable main archive. Initialization preserves the last published checkpoint and any selected input checkpoint in the output directory. After a new checkpoint is published, the solver removes the previous output companion if neither the current output nor a distinct selected input archive still references it. The animation files follow their own cadence. Use a separate destination to retain earlier animation and diagnostic files.

`data/FastStart.h` declares the native HDF5 archive. The root attribute `format_version` identifies the archive format. Loading checks `solver_kind` against the selected solver. Its value is 0 for DEM and 1 for SPH–DEM. In the main archive, `/simulation` stores the completed DEM step index, time, time step, gravity, domain bounds and enabled periodic axes. `/model` contains materials, geometry and model properties. `/state` contains particle states, persistent bond state and the complete active contact tables with their owner ranges. The runtime history is captured from the active tables before search.

The companion's `/SPH` group preserves the SPH backend and wall coupling state. The reader checks the companion's extension kind, checkpoint ID, solver kind and DEM step against the main archive. The SPH payload preserves its own accepted time, which follows acoustic integration. Version 2 coupled archives store `/SPH` inline and remain readable.

Pass the main archive to `loadFastStart(path)`. The loader resolves the companion in the same directory and restores the saved model into a fresh solver of the matching kind. The new run starts at step and time zero with no steps scheduled. The recorded step and time describe the source checkpoint. Keep both coupled files together with the original companion filename when moving a checkpoint. Configure the execution mode, threads or GPU device, and output settings for the new run. The DEM checkpoint restores the search bounds and periodic axes for continuity. Call `addSteps()` after restoring to set the number of steps in the new run. Any prescribed motion or external-load callbacks come from the application case class.

## 4. External interfaces and data formats

Use the [Configuration API](doc/Configuration.md) for input fields, units and row identifiers. The [solver framework](#solver-framework) defines how to prepare, advance and finalize a model. [Animation files](#animation-file-output) store fields for visualization and analysis. [Fast-start archives](#fast-start-archives) store the state required to continue a run.

## 5. Validation and performance

The [bonded cantilever case](validation/bondCantilever/README.md) compares beam deflection with a reference solution. The [external comparison report](validation/externalComparison/report/README.md) lists observables and errors for FunDEMGamma, LAMMPS and PFC cases.

The [sphere-pair benchmark](doc/Performance.md) records timings
for candidate caching, separates search from whole-step time, and checks
the final contact pairs.

Report the workload and hardware alongside any performance measurement. Include particle and contact counts, time per step and peak memory where relevant.

## 6. Code style

### Naming

- Define domain objects, storage and device views as classes. Reserve `struct` for `Vec3`, `Mat3` and `Quaternion`. Use functions for calculations. Return a single result directly or write multiple results to named output references.
- Use the exact class name, including capitalization, as the base name of both its header and source file. For example, the class `ContactPair` uses `ContactPair.h` and `ContactPair.cpp`.
- Name types with nouns in `PascalCase`, such as `Sphere`, `ContactPair` and `ContactState`. Use `GridLevel` in names for spatial grid levels, for example `GridLevel`, `gridLevelIndex` and `k_maximumGridLevelCount`.
- Prefix every template parameter with `t_` followed by a `lowerCamelCase` name that describes its role, such as `t_hostRow`, `t_field` or `t_readOnly`. Give parameter packs plural names such as `t_selectedFields`. Name class templates and their nested classes in `PascalCase`, such as `HostDeviceStorage` and `FieldView`.
- Use `lowerCamelCase` for functions. Start actions with a verb (`computeEffectiveMass()`, `updatePosition()`). Use the property name for a getter (`mass()`) and `set` for its setter (`setMass()`). Start boolean queries with `is`, `has` or `can`, as in `isActive()` and `hasContact()`.
- Use `compute` to calculate a result from the supplied state. Use `update` when the call advances persistent history, even if it also returns a force or torque. Particle loads include both force and torque.
- Use the same name for the same quantity in CPU and GPU calculations. Distinguish the contact material from a particle pair, and anchor separation from center separation.
- Pair CPU and GPU execution files by operation. For example, use `cpu/updateParticleGridCellMapping.h` and `gpu/updateParticleGridCellMappingKernel.h` for particle-to-cell mapping updates, and `cpu/contactSearch.h` and `gpu/contactSearchKernel.h` for contact search. Use the same launcher name for the same operation on both backends, with the GPU overload taking its CUDA stream.
- Prefix host functions that launch parallel work on CPU or GPU threads with `launch`, as in `launchUpdateParticleGridCellMapping()` and `NeighborRange::launchComputePrefixSumOnDevice()`. This includes launches through CUDA parallel algorithms. Suffix the `__global__` entry point executed by each thread with `Kernel`, as in `computeParticleCellHashesKernel()`. Storage transfers such as `upload(stream)` and `download(stream)` keep their operation names.
- Use nouns in `lowerCamelCase` for variables, parameters and public fields, such as `particleId`, `timeStep` and `normalForce`. Append an underscore to private data members, as in `position_`. When an operand or direction matters, make it explicit. For example, `forceOnA` identifies the receiving particle and `normalFromAToB` identifies the normal direction.
- Use `torque` for any torque, including the torque from a force about a particle center and the section torque in a bond.
- In every function, name each local variable, including short-lived intermediates, for the precise quantity or role it represents. For example, sphere initialization uses `momentOfInertia` for the scalar and `inertiaTensor` for the matrix. Mathematical functions may use conventional notation when its meaning is clear, such as `i` and `j` for matrix indices.
- Prefix fixed named constants with `k_` followed by a `lowerCamelCase` name, such as `k_pi`, `k_defaultTimeStep` or `k_threadsPerBlock`. Use plain `lowerCamelCase` for a local `const` variable that holds a computed result, such as `const Real normalForce = computeNormalForce();`.

### Declarations and definitions

- Within each access section, group member functions that take a `cudaStream_t` first, followed by functions without a stream parameter. Keep this grouping in the corresponding source file. A device view accessor or an inline device query belongs to the second group when it takes no stream argument.
- In storage classes, put upload overloads first in the stream group, followed by downloads and then other stream operations. In the group without a stream, place any constructors, destructor and copy/move declarations first. Then place accessors returning host records or tables by reference (including borrowed host data pointers), followed by `add` overloads, `build` and `set` functions, and the remaining operations, value queries and device views. Keep overloads adjacent within each group, with the writable accessor before its matching const accessor. Order member definitions in each implementation file to match their declarations.
- Setters return `void` and write their properties or compute their derived values. Call `isValid()` explicitly to validate a domain object. The two particle storages, the bond storage and the four material storages call the object's own `isValid()` before inserting or replacing a host row. Rejection throws `std::invalid_argument` and preserves the host data and device upload state. `GeometryStorage::add()` validates its complete geometry input.
- Use `Real` for physical scalars in solver code and examples.
- Use braces for in-class member initializers and spell out special defaults such as `int particleMaterialIndex_{-1};`. In `src/material`, write zero and boolean defaults explicitly, for example `Real density_{0};` and `bool dashpotDampingEnabled_{false};`. Elsewhere, a zero default can use `{}`.
- Put the class definition and member function declarations in the header (`ContactPair.h`). Define the member functions in the matching source file (`ContactPair.cpp`).
- Define templates and `constexpr` functions used in constant evaluation in the header so their definitions are visible at the point of use.
- Put helper functions and constants used by only one `.cpp` file in an anonymous namespace in that file.

### Include order

In a `.cpp` file, arrange `#include` directives in the following order. Separate groups with a blank line and sort each group alphabetically by header path.

1. The matching header, such as `"ContactPair.h"` in `ContactPair.cpp`.
2. Other FunDEMGamma headers.
3. Third-party library headers.
4. C and C++ standard library headers.

Each header includes its own dependencies directly. Including the matching header first in the source file helps expose missing dependencies.

### Formatting

- Indent each level by four spaces. Use Allman braces for namespaces, types, functions, lambdas, and control blocks. Place the opening brace on its own line and align it with the closing brace.
- Start each `else`, `catch`, and trailing `while` clause on its own line after the preceding closing brace. Use braces for `if` and `for` bodies, including single statements. Keep short braced initializers such as `{0}` on the same line as their declaration.
- Keep the return type and function name on the same line. Put `(` immediately after the name and separate parameters with a comma and one space. Mark read-only member functions with `const` after the parameter list.
- Place writable lvalue references (`T&`) first, followed by read-only lvalue references (`const T&`), then all remaining parameters. Preserve the relative order within each group when updating a signature. For example, `Quaternion::tryFromAxisAngle(rotation, axis, angle)` writes to `rotation`, reads `axis` by const reference and takes `angle` by value.
- Keep a function signature on one line when it fits within 120 columns. Otherwise break after `(` and put each parameter on its own line, indented four spaces. Apply the same rule to declarations and definitions.
- Keep a short call on one line within 120 columns. For a long call, break after `(`, indent the arguments four spaces from the statement, and keep the closing `)` with the last argument.
- Group short arguments by physical meaning in signature order. Keep master and slave quantities in separate groups. Put long field accesses or nested calculations on separate lines when needed. Use corresponding group boundaries for the CPU and GPU calls, with the CUDA stream last.
- Use the repository's `.clang-format` settings for brace placement, spacing, and indentation. Group arguments by their physical meaning when formatting long calls.

### Division

- For every `/` or `/=`, establish why the divisor cannot be zero on the path that evaluates it. If zero is possible, handle it before division. Preserve the defined behavior for that case, such as coincident bond endpoints or an invalid input.
- When input validation guarantees a nonzero divisor, name the validating function and the condition in a short comment beside the formula. For a derived divisor, explain how that condition makes the expression nonzero. For example, a positive bond area also gives a positive circular section radius, so their product is positive.
- A visible local guard or an obviously nonzero constant explains itself. One comment can cover adjacent formulas that share the same guarantee. Execution functions rely on the solver's validated inputs.

### Comments

- Write documentation in English. Use Doxygen `///` above declarations or above definitions when there is no separate declaration. Mark each header with `/// @file`. Use implementation comments to explain algorithm choices and special cases.
- Give every class its own description, including nested and private classes. State its responsibility and the data it owns or borrows. Document any lifetime or invalidation rules for persistent state or borrowed views.
- Explain what each template does at its declaration or definition. Use `@tparam` for every template parameter, including type parameters, value parameters and parameter packs. Describe each parameter's role and any requirements it must satisfy.
- Describe what every function does, including constructors, accessors, private functions and file-local functions. A short accessor can use one sentence. For operations with side effects, explain what changes and record relevant preconditions and failure behavior.
- List `@tparam` and `@param` entries in declaration order. Mark an output reference with `@param[out]` and a reference that reads and updates its argument with `@param[in,out]`. Use `@return` when the result needs explanation. Describe what happens to outputs on failure. For stream operations, state which stream orders the work and when the host result is ready.
- Put SI units in square brackets at the end of parameter and member descriptions, as in `Mass density [kg/m³].`.
- Place a short member comment after the declaration with `///<`. Record units, reference frame, sign convention or accumulation interval as appropriate. In `.cpp` files, use `//` to explain the reason for an algorithm choice or special case.

The following header and implementation illustrate the conventions.

```cpp
/// @file ContactPair.h
#pragma once

#include "math/Constants.h"

namespace fundem {
    /// Tracks the interaction between two particles for the lifetime of their contact.
    class ContactPair {
    public:
        /// Accumulates the normal impulse over one time step.
        /// @param normalForce Normal force, positive in compression [N].
        /// @param timeStep Integration interval [s].
        void accumulateNormalImpulse(Real normalForce, Real timeStep);

        /// Returns the normal impulse accumulated since contact began [N·s].
        Real normalImpulse() const;

    private:
        Real normalImpulse_{};  ///< Normal impulse since contact began [N·s].
    };
} // namespace fundem
```

```cpp
#include "ContactPair.h"

namespace fundem {
    void ContactPair::accumulateNormalImpulse(Real normalForce, Real timeStep) {
        normalImpulse_ += normalForce * timeStep;
    }

    Real ContactPair::normalImpulse() const {
        return normalImpulse_;
    }
} // namespace fundem
```
