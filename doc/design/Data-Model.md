# Core objects and data organization

[Design overview](../../DESIGN.md)

Start with the particle state below. For a specific task, see
[material properties](#material-properties), [contact laws](#contact-materials),
[geometry](#level-set-geometry), [contacts](#contacts), [bonds](#bonds)
or [interaction storage](#interaction-storage-design). The
[configuration reference](../Configuration.md) lists the public setters and units.

Particle types share a three-level state hierarchy. Each derived layout appends its fields to the base layout.

| Type | State introduced |
| --- | --- |
| `PointMass` | World position, linear velocity, net force and inverse mass. |
| `RigidBody : PointMass` | Unit orientation from body to world, world angular velocity and torque, and body-frame centroidal inertia and its inverse. |
| `Sphere : RigidBody` | Radius and particle material index. A homogeneous sphere of radius `r` and density `rho` has mass `m = (4/3) pi rho r³` and equal principal moments of inertia `I = (2/5) m r²`. |
| `LevelSetParticle : RigidBody` | Indices into the geometry and particle material tables. Particles can share the same `LevelSetGeometry`. |

Particle members have explicit in-class defaults. Position, velocity, force, angular velocity and torque start at zero. The initial orientation is the identity quaternion, both inertia tensors are zero, and inverse mass is zero. A sphere starts with zero radius. Every particle material or geometry index starts at `-1` until bound.

Each particle type exposes a read-only `isValid()` check on its host state. `PointMass` accepts finite position, velocity and force and a finite, nonnegative inverse mass. `RigidBody` also requires a unit orientation, finite angular velocity and torque, and consistent body-frame mass properties. For finite mass the inertia tensor must be symmetric positive definite and its stored inverse must agree within rounding tolerance. For infinite mass both tensors must be zero. `Sphere` additionally requires a finite, positive radius and a nonnegative particle material index. Its host binding function `setRadiusAndParticleMaterialIndex(particleMaterialStorage, radius, particleMaterialIndex)` reads the selected particle material's density and sets radius, particle material index, mass and inertia together.

A `LevelSetParticle` starts with both indices set to `-1`. Its `isValid()` requires valid rigid-body state and two nonnegative indices. Use `setGeometryAndParticleMaterialIndices(geometryStorage, particleMaterialStorage, geometryIndex, particleMaterialIndex)` to bind both rows in one call. Mass is `density * volume` and body-frame inertia is `density * unitDensityInertiaTensor`. A configured shape with zero volume and zero inertia gives the particle infinite mass.

Both binding functions read the selected host rows. The storage accessor throws `std::out_of_range` for a missing row. The model can check particle materials and particles independently with their respective `isValid()` methods. Call the setter again to apply a change to the selected particle material. The solver exposes read-only tables. If you manage a storage directly, update any indices affected by removing or reordering rows.

`PointMass::setMass()` stores the reciprocal mass. A zero input stores signed infinity, which `isValid()` rejects. `RigidBody::setOrientation()` normalizes a supplied quaternion when possible and retains the supplied components otherwise. `setMassAndInertia()` stores the mass and inertia and computes the inverse tensor. If inversion fails, the stored inverse is zero. The rigid body's `isValid()` checks the resulting state.

## Source directories

The `particle`, `material`, `geometry`, `interaction` and `spatialGrid` directories under `src/` each have two subdirectories.

| Subdirectory | Contents | Examples |
| --- | --- | --- |
| `types/` | Individual domain objects, their inputs and domain formulas. | `particle/types/Sphere.h`, `geometry/types/GeometryInput.h`, `material/types/ContactDissipation.h` |
| `storage/` | Tables of records, composite table owners and their storage operations. | `material/storage/ParticleMaterialStorage.h`, `geometry/storage/GeometryStorage.h`, `interaction/storage/LevelSetInteractionStorage.h` |

Keep each class's header, C++ and CUDA implementations together. For example, `interaction/types/NeighborRange.cu` implements the GPU scan declared by `interaction/types/NeighborRange.h`. Cross-directory includes use paths relative to `src/`. Shared math headers are in `src/math/`, and the generic storage templates are in `src/data/`.

Solver execution code lives under `src/execution/`. The `cpu/` directory holds CPU implementations, `gpu/` holds GPU kernels and their launch code, and `sharedCore/` holds computation shared by both backends. Store numerical operations used by both backends in the corresponding `sharedCore/` header. Each backend owns its data access, parallel traversal and accumulation.

Keep particle and interaction records in their domain modules. The GPU scheduling
types in [`CudaSolverGraph.h`](../../src/execution/gpu/CudaSolverGraph.h) belong to
the execution layer because they manage CUDA graph replay and progress.

## Grid and pair indices

`math/Indexing.h` provides zero-based indexing on the host and device. `linearGridIndex(countsPerAxis, x, y, z)` uses the three axis counts from a grid, including `LevelSetGeometry::gridNodeCountsPerAxis()`. The result is `(z * sizeY + y) * sizeX + x`, with x contiguous. For a grid of size `{4, 3, 2}`, coordinate `(1, 2, 1)` gives index 21. The function returns `-1` for an invalid coordinate, a nonpositive dimension or a result above `INT_MAX`. Spatial grids use `spatialGridCellHash(spatialCellCountsPerAxis, x, y, z)` for the same x-first ordering with a signed 64-bit result. Grid configuration supplies the dimensions and callers pass in-bounds coordinates.

`unorderedPairIndex(firstIndex, secondIndex)` numbers the pairs `(0,0), (0,1), (1,1), (0,2), (1,2), (2,2)` as 0 through 5. For valid indices the formula is `higher * (higher + 1) / 2 + lower`. Swapping the inputs or introducing a new higher-numbered object preserves existing pair indices. The signed 64-bit result covers every pair of nonnegative 32-bit indices. A negative input returns `-1`. To recover the two indices in ascending order, use
`tryUnorderedPairIndices(firstIndex, secondIndex, pairIndex)`. It returns
`false` and leaves the outputs unchanged if the row exceeds the last possible
pair of nonnegative `int` indices.

## Material defaults

Declare each material member with its explicit default, including `{0}` for a numeric zero and `{false}` for a disabled boolean switch. Preallocated contact material rows use the property defaults below and carry the ordered particle material indices for their row.

| Record | Default state |
| --- | --- |
| `ParticleMaterial` | Density, Young's modulus and Poisson's ratio are zero. |
| `BondMaterial` | The mixed-mode exponent is 1.75. The seven other numerical properties are zero. Fracture and stiffness softening are both disabled. |
| `LinearContactMaterial` | Both particle material indices are `-1`. All four stiffnesses, four dashpot coefficients, three friction coefficients and the dissipation coefficient are zero. Both switches are off. |
| `LevelSetContactMaterial` | Both particle material indices are `-1` (unassigned). Both stiffnesses per unit area, both dashpot coefficients, the tangential friction coefficient and the dissipation coefficient are zero. The dashpot damping switch is off. |

## Material properties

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

All values must be finite. The mixed-mode exponent defaults to 1.75. All other numerical properties default to zero. Zero strengths and fracture energies allow an elastic-only material to be specified. With fracture enabled, `BondMaterial::isValid()` requires positive tensile strength and cohesion. Adding a bond material validates its own properties through `BondMaterialStorage::add`. Add the bond material to the solver before adding a bond that uses it. `Bond::setBondMaterialIndexAndCrossSectionArea(bondMaterial, index, area)` assigns the material index and cross-sectional area together. Fracture requires a valid material and a positive, finite area.

Set the dimensionless internal friction coefficient directly with `setInternalFrictionCoefficient(mu)` or supply an angle in radians with `setInternalFrictionAngle(phi)`. For `0 <= phi < π/2` the stored coefficient is `tan(phi)`. An out-of-domain angle yields a NaN coefficient, which `isValid()` rejects. The angle getter derives `atan(mu)` on demand. The coefficient defaults to zero and transfers through `BondMaterial::InternalFrictionCoefficientField`.

Bond fracture and stiffness softening both start disabled. Call `setFractureEnabled(true)` before `setStiffnessSofteningEnabled(true)`. A request to enable softening while fracture is disabled leaves both switches off. Disabling softening keeps fracture active. Disabling fracture clears both switches, and subsequently enabling fracture starts with softening off.

The ninth device column, `BondMaterial::FractureModeField`, transfers both switches together. Its three values are `FractureMode::Disabled`, `FractureMode::FractureOnly` and `FractureMode::StiffnessSoftening`. Use `isFractureEnabled()` and `isStiffnessSofteningEnabled()` on the material to read the switches.

## Contact materials

Each contact material defines the response for an unordered pair of `ParticleMaterialStorage` rows. Both types store `firstParticleMaterialIndex_` and `secondParticleMaterialIndex_`. The two indices default to `-1`. The host setter `setParticleMaterialIndices(particleMaterials, a, b)` requires both indices to be in `[0, particleMaterials.size())`. An invalid index raises `std::out_of_range` before either stored index changes. Valid pairs are stored in ascending order, including equal indices. `isValid()` checks the stored indices and coefficients.

| Contact material | Stiffness | Explicit damping | Friction | Activation switches |
| --- | --- | --- | --- | --- |
| `LinearContactMaterial` for sphere–sphere and sphere–level-set pairs | Normal, sliding, rolling and torsional [N/m] | Same four directions [N·s/m] | Sliding, rolling and torsional [1] | Stiffness and dashpot damping independently |
| `LevelSetContactMaterial` for level-set–level-set pairs | Normal and tangential per unit area [N/m³] | Normal and tangential for the particle pair [N·s/m] | Tangential [1] | Dashpot damping |

The rolling and torsional coefficients use the length-scaled spring displacements of `SphereRelatedContact`. With prescribed linear stiffness disabled, the sphere-related law uses the Hertz–Mindlin defaults. The level-set law always multiplies each prescribed stiffness per unit area by the active node's tributary area. Its normal and tangential stiffnesses per unit area both default to zero. The solver distributes each prescribed pair damping coefficient in proportion to the tributary area of each node with positive overlap. Nodes at zero overlap are excluded from the area sum.

Both contact material types store a dimensionless `dissipationCoefficient_` for the pair, with an explicit default of `0`. Use `setDissipationCoefficient(dissipationCoefficient)` to assign a finite, nonnegative damping ratio β directly. Alternatively, `setRestitutionCoefficient(e)` converts a normal restitution coefficient in [0, 1] to the same field. The conversion gives `β = -ln(e) / sqrt(π² + ln(e)²)` for 0 < e < 1, `β = 1` at e = 0 and `β = 0` at e = 1. An out-of-range or nonfinite restitution input gives a NaN coefficient, which `isValid()` rejects.

The switches default to false. With `dashpotDampingEnabled_` off, the contact law uses the pair's dissipation coefficient to derive damping. When on, it uses the prescribed directional dashpot coefficients. Toggling the switch preserves both sets of values, and setting a coefficient leaves the switch unchanged. `LinearContactMaterialStorage` and `LevelSetContactMaterialStorage` expose 16 and 9 device columns respectively. The coefficient and switch can be transferred independently with `DissipationCoefficientField` and `DashpotDampingEnabledField`.

## Host and device storage

`HostDeviceStorage` keeps objects in host rows and each registered field in a separate device column. A multi-field record publishes a named field alias for each stored member. Bind the alias to the address of a public `constexpr` member-pointer constant so NVCC can name the field when generating a kernel launch stub. Its `Layout` lists those aliases in device-column order, with inherited columns first. `add(object)` appends a host row and returns its index. `removeAt(objectIndex)` checks the index and shifts later rows down by one. When using storage directly, the caller must update any references to shifted rows, including particle material indices.

For plain values such as `int`, `unsigned char`, `Real` and `Vec3`, `HostDeviceStorage<T>` keeps one contiguous array on each side. Use `host(i)` and `device().data_[i]` directly. The device view also carries its row count in `size_`. A const view exposes a pointer to const values. Plain values need no member tags.

`resizeHost(n)` retains the first `min(oldSize, n)` rows. New rows on either side use the record defaults or the array's configured initial value. For example, `HostDeviceStorage<int> indices{0, -1}` starts empty and fills newly exposed indices with `-1`, even after shrinking and reusing capacity. History end offsets use zero. Call `upload(stream)` before first device use, including for empty storage, and after a change in row count or order. Several host edits can share one full upload. Until it succeeds, field uploads, all downloads and device views are unavailable, even when the final row count matches the previous count. Once the row layout is synchronized, editing an existing object's properties permits field transfers such as `upload<ParticleMaterial::DensityField>(stream)` and `download<ParticleMaterial::PoissonRatioField>(stream)`.

GPU work takes an explicit `cudaStream_t` on the selected GPU. Pass the same stream through uploads, range scans, count reads, contact fills, history capture and downloads. Order dependent work on different streams with CUDA events. Transfers that expose host results and storage operations that borrow host memory wait for the supplied stream before returning.

The first nonempty upload or device allocation binds storage to the current GPU. Subsequent transfers and kernel launches use that GPU. A full upload copies the current host rows, growing device columns as needed and retaining capacity after removal. Each device view exposes its logical device row count. For GPU-generated rows, `ensureRowsDevice(n, stream)` completes any pending full host upload and then grows the device to at least `n` rows. Device growth preserves existing device values and leaves the host row count alone. `resizeRowsDevice(n, stream)` sets the logical device length exactly and retains allocated capacity on shrink. A table's `download(stream)` resizes the host to the device row count, including zero. `downloadPrefix(n, stream)` copies only the first `n` rows and preserves the device layout. `deviceRowCount()` reports the rows available for device access, which can include inactive rows reserved by a search. Finish kernels using a borrowed view before changing the row layout, growing device rows, uploading or destroying the storage. Download any device results that must survive a row edit before making that edit.

## Level-set geometry

A signed-distance field in the local geometry frame represents the shape
of an irregular particle or wall. Its zero level set is the surface.
Distances are negative inside the solid and positive outside. Surface
nodes provide contact sampling points and tributary areas. Triangles
connect these nodes for visualization.

The geometry descriptor, surface nodes and surface triangles have their own `isValid()` checks. `GeometryStorage::add()` checks each signed-distance sample for finiteness before appending any rows.

| Type | Stored values | Validity |
| --- | --- | --- |
| `Real` | One signed-distance sample [m]. | Any finite value. Zero denotes the surface. |
| `SurfaceNode` | Local position `localPosition_` [m] and tributary area `area_` [m²]. | Finite coordinates and a finite, positive area. |
| `SurfaceTriangle` | Three ordered local surface-node indices `nodeIndices_`, initially `{-1, -1, -1}`. | Set all three together. They must be nonnegative and distinct. Their order defines winding. |
| `LevelSetGeometry` | Local origin, grid node counts, physical grid spacing and its reciprocal, three element offsets, surface-node bounding radius, search bounding radius, volume and centroidal inertia per unit density. | A configured grid, nonnegative offsets, finite nonnegative radii and valid optional mass properties. |

`GeometryInput` owns the host data for one shape, including its grid origin, node counts along each axis in a `FixedArray<int, 3>`, physical grid spacing [m], volume [m³], centroidal inertia per unit density [m⁵], and vectors of signed distances, surface nodes and surface triangles. Its setters allow the caller to assemble the data in any order. `GeometryStorage::add(const GeometryInput& input)` validates the completed input and returns a stable zero-based geometry index for `LevelSetParticle`.

`GeometryStorage` stores the accepted shape in four `HostDeviceStorage` tables. It stores the input spacing and its reciprocal in the descriptor and sets `signedDistanceOffset_`, `surfaceNodeOffset_` and `surfaceTriangleOffset_` from the existing row counts. The surface-node radius `boundingRadius()` [m] is the greatest distance from a surface node to the shape's local origin, or zero for an empty node list. It determines the size band and which mobile level-set particle supplies the contact nodes.

Geometry import also computes `searchBoundingRadius()` [m] for broad-phase queries. For each grid node, let `p` be its local position and `d` its signed distance. The field bound is the smaller of the farthest grid-node radius and the largest value of `norm(p) - d` across the grid. The final search radius covers this bound and the surface nodes, with an outward allowance for roundoff. Trilinear interpolation uses the same nonnegative weights for positions and signed distances. Therefore, any sampled point with interpolated distance at most the query sphere radius lies within the sum of the search and query radii. A surface-node query has zero query radius.

Each shape supplies one finite distance per grid node. Surface ranges can be empty. Triangle indices are local to the shape and must be within its supplied surface-node count. Grid products and cumulative table sizes must fit in an `int`. The storage validates the records and reserves space for the four geometry tables and one derived array before appending any rows. A rejected insertion preserves existing shapes and indices.

Host accessors take a geometry index and, for a sample, node or triangle, a local index. The next shape's offset ends each range, with the table size ending the final range. After adding one or more shapes, call `upload(stream)` to transfer the four tables and the derived cell flags. `device()` returns a single read-only view. In a kernel, add the shape's surface-node offset to a triangle's local vertex index to read the corresponding node.

The solver uses `uploadForContactSearch(stream)` and `contactSearchDevice()` for contact detection. This path keeps the triangle connectivity on the host for animation and restart files. The search view has no triangle rows. Use the full `upload(stream)` and `device()` pair for kernels that need connectivity.

`GeometryStorage` derives one flag in `HostDeviceStorage<unsigned char>` per signed-distance sample for zero-radius surface-node queries. A cell uses the index of its lower corner. The final plane on each axis has no outgoing cell. A clear flag excludes the cell conservatively. A set flag still requires evaluating the signed distance and gradient. A buffered node query checks all cells within the buffer. A finite-radius sphere query uses its own bounds. Fast-start import rebuilds the flags from the samples.

`setGrid(sdfGridOrigin, sdfGridNodeCountsPerAxis, sdfGridSpacing)` stores the physical spacing [m] in `sdfGridSpacing_` and its reciprocal in `inverseSdfGridSpacing_` [1/m]. A configured grid has a finite origin, at least two nodes along each axis, and a finite positive spacing with a finite positive reciprocal. For a zero spacing, `setGrid()` stores signed infinity and `isValid()` rejects the grid. Updating the grid preserves the stored volume and inertia tensor. The default inverse spacing is zero, so an unconfigured record fails `isValid()`.

Solid volume [m³] and centroidal inertia per unit density [m⁵] have independent accessors, `volume()` / `setVolume()` and `unitDensityInertiaTensor()` / `setUnitDensityInertiaTensor()`. Either property can be set before the grid. For `isValid()`, both radii must be finite and nonnegative. The mass properties must be either zero volume and zero inertia (for example, a fixed wall), or finite positive volume and a finite symmetric positive-definite tensor.

## Interaction defaults

Every data member in `src/interaction/types` has an explicit in-class initializer. Unassigned row indices start at `-1`, counts and end offsets at `0`, scalar physical quantities at `0` and vectors at `{0, 0, 0}`. A new bond starts with `pairType_` set to `PairType::Unassigned` and `damageStarted_` set to `false`.

## Global surface nodes

A `GlobalSurfaceNode` maps one surface node of a level-set particle to its shared geometry. Its row in `GlobalSurfaceNodeStorage` identifies the expanded node. Its two fields are `geometrySurfaceNodeIndex_`, a row in the combined geometry surface-node table, and `ownerParticleIndex_`, a row in the level-set particle table. Both default to `-1` and are set together with `setIndices(geometrySurfaceNodeIndex, ownerParticleIndex)`.

Particles that share a geometry can reference the same geometry surface-node row. To obtain the node index local to the owner, look up the geometry referenced by that particle and call `computeParticleSurfaceNodeIndex(geometry.surfaceNodeOffset())`. It returns `geometrySurfaceNodeIndex_ - surfaceNodeOffset`. For a nodal contact, `LevelSetContact::globalSurfaceNodeIndex_` stores the row of the master's sampling node in the `GlobalSurfaceNode` table. Particles sharing the same geometry surface node have distinct rows in this table.

## Contacts

Each contact point has an ordered master and slave. The 9 fields of `Contact::Layout` are, in order, `MasterParticleIndexField`, `SlaveParticleIndexField`, `ForceField`, `PointField`, `NormalField`, `OverlapField`, `EffectiveMassField`, `NormalForceMagnitudeField` and `NormalElasticEnergyField`. The indices address the endpoint tables for the pair. The model checks bounds and excludes self-contact. Each setter returns `void`.

The contact point, normal and force are in world coordinates. The normal points from slave to master and positive overlap means penetration. `normalForceMagnitude()` returns the absolute normal force [N]. The animation field `normal_force` stores `-dot(force, normal)` [N], with compression negative and tension positive. For a nodal level-set contact, the torque on the master about its center is `cross(point - masterPosition, force)`. A sphere-related contact adds its world-frame direct torque (`TorqueField`) to this value to account for rolling and torsional resistance.

| Concrete type | Particle pairs | Fields appended to the base layout |
| --- | --- | --- |
| `SphereRelatedContact` | Sphere–sphere and sphere–level-set, with the sphere as master in the mixed pair. | Direct torque (`TorqueField`), effective radius, and sliding, rolling and torsional spring deformations and elastic energies. |
| `LevelSetContact` | Level-set–level-set, with one record per contacting master surface node. | `globalSurfaceNodeIndex_` (default `-1`), tributary area of the master node, `tangentialElasticEnergy_` and `tangentialSpringDeformation_`. |

`SphereRelatedContact::area()` computes the estimated contact area [m²] on demand as `k_pi * (effectiveRadius * overlap)` when both inputs are positive, and returns zero otherwise. The effective radius is the reduced radius for two spheres and the sphere's radius for a sphere–level-set pair. A kernel can pass its two field values to `SphereRelatedContact::computeArea(effectiveRadius, overlap)`.

A penetrating level-set node's effective mass equals the pair's effective mass multiplied by the node's share of the total penetrating node area. A touching node retains its contact row and area and receives zero effective mass. Each node retains its own tangential spring history, keyed by the two ordered particle indices and the global surface-node row. If that table is reordered, remap the row before reusing the contact history.

Use separate `SphereRelatedContactStorage` batches for sphere–sphere and sphere–level-set contacts so the batch identifies the slave particle table. Each row uses 17 device fields. A `LevelSetContactStorage` batch uses 13 device fields per row.

## Bonds

A `Bond` records a persistent connection between two particles. A new row starts with `PairType::Unassigned` and both particle indices and the bond material index at `-1`. The remaining numerical and Boolean fields start at zero or false. The particle storage types determine the pair type when connecting the bond. On both host and device, `Bond::isValid()` requires an assigned particle pair and a nonnegative bond material index.

| Particle pair | Host call |
| --- | --- |
| Sphere–sphere | `setParticlePair(spheres, referenceMidpoint, referenceNormal, masterParticleIndex, slaveParticleIndex)` |
| Sphere–level-set | `setParticlePair(spheres, levelSetParticles, referenceMidpoint, referenceNormal, masterParticleIndex, slaveParticleIndex)` |
| Level-set–level-set | `setParticlePair(levelSetParticles, referenceMidpoint, referenceNormal, masterParticleIndex, slaveParticleIndex)` |

`spheres` is a `SphereStorage` and `levelSetParticles` is a `LevelSetParticleStorage`. The sphere is master in a mixed pair. At binding, the bond records which endpoint comes first by particle type (sphere first) and then by row within the same table. This order supplies a direction if the two anchors, their normals and the particle centers all coincide. The setter reads both particles' current host poses and normalizes the supplied world normal from slave to master. Given the world reference midpoint `p`, unit normal `n` and reference length `L`, the master and slave anchors are `p + L*n/2` and `p - L*n/2`. The endpoint normals are `-n` and `n`, and both endpoints share the same two world tangents. Each local anchor is relative to its particle center.

The master stores its local directions in `masterEndpointLocalNormal_`, `masterEndpointLocalTangent1_` and `masterEndpointLocalTangent2_`. The slave stores `slaveEndpointLocalNormal_`, `slaveEndpointLocalTangent1_` and `slaveEndpointLocalTangent2_` in its own body frame. Each direction is a `Vec3` with its own getter and device column.

Bond setters validate their inputs before changing the record. A same-table pair requires two distinct rows. A mixed pair can use the same row number in both tables. The endpoint positions and world reference point must be finite, particle orientations must be unit quaternions, and a supplied reference normal must be finite and nonzero. Both normal-setting paths store a unit direction. Force and torque accept finite components of either sign. Manual length, area, stiffnesses and elastic energies must be finite and nonnegative. A manually assigned material index must be nonnegative.

The circular beam calculation requires finite positive radius, length and Young's modulus, and a Poisson's ratio strictly between `-1` and `0.5`. Inputs outside their domains throw `std::invalid_argument`. An out-of-range particle row in `setParticlePair()` throws `std::out_of_range`.
If the bond has no valid material row, `setBeamStiffness()` returns without
changing the bond. A rejected call preserves the previous state.

Use `setReferenceLength(length)` or `setBeamStiffness(...)` before or after connecting the pair. Changing the length of a connected bond shifts its two anchors along the original reference axis about the same midpoint. After editing the world point or normal with `setReferenceMidpoint()` or `setReferenceNormal()`, call `setParticlePair` with the updated geometry and particle poses to rebuild the local anchors, normals and tangents.

Use `setBondMaterialIndexAndCrossSectionArea(bondMaterial, index, area)` to assign the material index and area. For manually supplied stiffnesses, call `setReferenceLength(length)` and `setStiffness(axial, shear, bending, torsional)`. For a circular beam, `setBeamStiffness(bondMaterialStorage, crossSectionRadius, referenceLength)` uses the previously assigned material index and sets the area, length and four undamaged stiffnesses. An unavailable material row leaves the bond unchanged. For radius `r`, section area `A = πr²`, second moment of area `I = Ar²/4`, polar second moment of area `J = 2I` and shear modulus `G = E/(2(1+ν))`, the stiffnesses in setter order are `EA/L`, `12EI/L³`, `EI/L` and `GJ/L`. Call the beam setter again after changing any of its inputs, including the selected material's elastic properties. Both setup paths retain the material row. It supplies the shared strengths, fracture energies and fracture mode.

`BondStorage::add(const Bond&)` checks `Bond::isValid()` before appending a host row. An unassigned particle pair or material index causes `add` to throw `std::invalid_argument` and preserves the existing rows and upload state.

Each bond carries the force on the master, the direct section torque and the axial, shear, bending and torsional elastic energies. Its fracture history comprises the damage factor, an initiation flag, the effective stress and displacement at onset, the maximum effective displacement, the failure displacement and the mixed-mode critical energy release rate `mixedModeCriticalEnergyReleaseRate()` [J/m²] fixed at onset. The seven history values have read-only accessors on `Bond`. The model or solver writes the corresponding `BondStorage` columns through `bonds.host<Field>(row)` or a device view's `get<Field>(row)`. Call `upload(stream)` before first device use and after adding or removing rows. A successful full upload enables field transfers.

## Contact history records

Before rebuilding the contact tables, capture the spring state of the preceding force evaluation. History records are grouped by owner. `ContactHistoryRangeStorage` provides the exclusive end of each group. The owner and slave identify the previous contact within a batch. Each history retains the spring displacements needed at the next evaluation.

| History record | Range owner | Stored fields in layout order |
| --- | --- | --- |
| `SphereRelatedContactHistory` | Master sphere row, in separate sphere–sphere and sphere–level-set batches. | `slaveParticleIndex_`, `slidingSpringDeformation_`, `rollingSpringDeformation_`, `torsionalSpringDeformation_`, `normal_`. |
| `LevelSetContactHistory` | `globalSurfaceNodeIndex` of the master sampling node. | `slaveParticleIndex_`, `tangentialSpringDeformation_`. |

On the host, `capture(contact)` records the fields above. For a rebuilt
contact, search its owner's previous range with `tryRestore(contact)` until
the slave index matches. A failed match leaves the contact unchanged.
New contacts start with zero spring deformation.

- [Sphere-related contacts](../../src/interaction/types/SphereRelatedContactHistory.cpp)
  restore sliding and rolling displacements directly. To preserve the sign
  of torsion as the normal rotates, the solver takes the component of the
  old torsional displacement along the old normal and applies it along the
  new normal.
- [Level-set contacts](../../src/interaction/types/LevelSetContactHistory.cpp)
  restore the tangential displacement for one master node. Distinct nodes
  on the same particle pair have independent histories.

## Spatial grid records

`particleIndicesInSpatialGridLevelOrder_` stores a flat sequence of original particle indices. Each spatial grid level occupies `[sortedParticleRowBegin_, sortedParticleRowEnd_)` in this sequence, with particle indices in ascending order within the level. This integer array is independent of the hash-sorted `SortedGridParticle` rows updated at each search.

`sphereSpatialGrid` indexes sphere centers and `levelSetParticleSpatialGrid` indexes level-set particle centers. Both use world-space cells. A shape's SDF grid uses local coordinates. A spatial cell hash identifies a candidate region in one spatial grid level. An SDF cell identifies eight signed-distance samples in one geometry.

| Operation | CPU entry points | GPU entry points |
| --- | --- | --- |
| Update particle-to-spatial-cell mapping | [updateParticleSpatialGridCellMapping.h](../../src/execution/cpu/updateParticleSpatialGridCellMapping.h) | [updateParticleSpatialGridCellMappingKernel.h](../../src/execution/gpu/updateParticleSpatialGridCellMappingKernel.h) |
| Search for contacts | [contactSearch.h](../../src/execution/cpu/contactSearch.h) | [contactSearchKernel.h](../../src/execution/gpu/contactSearchKernel.h) |

Both backends use the same launcher names. GPU overloads take a CUDA stream as the last argument. Grid cell hashes and search bounds are defined in [Indexing.h](../../src/math/Indexing.h). The geometric criteria for a candidate pair are defined in [contactDetection.h](../../src/execution/sharedCore/contactDetection.h).

In `src/spatialGrid/types/`, `GridCell` stores a cell hash and the half-open range `[sortedParticleRowBegin_, sortedParticleRowEnd_)` into the hash-sorted particle table. Each `SortedGridParticle` row stores the cell hash and the particle's original storage index. Entries with the same hash are contiguous within a grid. Both hashes use `std::int64_t`. Particle indices and sorted row offsets use `int`. All five fields default to `-1` (unassigned).

The solver's `SpatialGridStorage` owns `GridCellStorage` and `SortedGridParticleStorage` for one particle population. Both tables provide const access to their host records. Only the grid configures their row counts. The solver derives the cell dimensions from the particles. Each `SpatialGridStorage::GridLevel` stores the largest actual particle diameter assigned to it in `maximumParticleDiameter_`. For a positive maximum diameter D and original axis length L, each level uses `clamp(floor(L / D), 1, 65536)` cells independently on each axis. A short or zero-length axis takes one cell. When an axis reaches the cap, its cells widen automatically to cover the full extent. For every positive L, the actual cell width is L divided by the final cell count. The solver owns this limit. A level with zero maximum diameter has one logical cell per axis. Each level also caches `maximumSearchRadius_` for candidate traversal. It is the largest sphere radius or conservative level-set search radius among its particles. Each upper domain bound must be at least its lower bound. Equal bounds expand to a positive width for coordinate mapping and retain one cell on that axis in every level.

Use `build(spheres, minimumBoundary, maximumBoundary)` or `build(particles, geometries, minimumBoundary, maximumBoundary)` for an adaptive grid. Sphere diameters come from their radii and level-set diameters from shared geometry bounding radii. The finite-mass diameter ratio selects one band up to 4, two up to 16 and three above 16. The band thresholds assign particles to levels. After assignment, each populated level uses its own maximum particle diameter to size the cells. Infinite-mass particles occupy a separate final level. Each level preserves the original particle order during assignment and reserves one sparse cell row per particle. Each level can address up to 2^48 logical cells.

For direct grid searches, call `launchUpdateParticleSpatialGridCellMapping(spatialGrid, particles)` after `build()` and after particle motion. A sphere-pair rebuild updates the sphere mapping. The two searches that use the level-set particle spatial grid share a mapping update whenever either needs fresh particle candidates. It hashes current host positions within each initialized level, sorts by cell hash and original particle index, and updates the half-open sorted-row range for each occupied cell. If every particle in a level retains its cell hash, the CPU keeps that level's sorted rows and occupied ranges. The domain, cell dimensions and particle-to-level assignment come from `build()`. Initialize the layout again when the domain, particle sizes, mobility, geometry bounds or population membership change. CPU queries read the last CPU mapping update. Within each sparse level, occupied cells precede unused rows with hash `-1`.

For GPU execution, upload the initialized grid and particles on the owning GPU, then call `launchUpdateParticleSpatialGridCellMapping(spatialGrid, particles, stream)`. After motion, repeat the mapping update with current device positions. The GPU stably sorts by cell hash within each level, starting from the original particle index order saved by `build()`. CPU and GPU therefore use the same original-index order for ties on every update. The GPU writes the cell ranges, sorted particle rows and occupied cell counts on the supplied stream. Each level's active cell rows start at `cellRowBegin_` and have length `SpatialGridView::occupiedSpatialCellCounts_[spatialGridLevelIndex]`. `GridLevel::cellRowEnd_` belongs to the host mapping. The GPU reuses sorting workspace reserved during upload and consumes the live counts directly through `readOnlyDevice()`. Update the mapping on the CPU if host queries are needed. A new `build()` or a CPU mapping update invalidates the device tables in their storages. `upload(stream)` copies the current host mapping and publishes the occupied ends of those host rows for GPU use.

## Neighbor search and contact history ranges

Each search owner has one `NeighborRange` row. Counting sets `count_`. An inclusive scan of the counts sets `endOffset_`. Both default to zero. After the scan, `beginOffset()` returns `endOffset_ - count_` and `endOffset()` is one past the last entry. For counts `[2, 0, 3]`, the end offsets are `[2, 2, 5]` and the middle owner has the empty range `[2, 2)`.

After uploading the range table, call `NeighborRange::launchComputePrefixSumOnDevice(ranges, stream)` to scan the current counts in parallel on the owning GPU. Standalone scans use temporary space allocated and released on that stream. The solver's search graph reuses one workspace for ordered displacement reductions, node selection and prefix scans. A separate cache preserves hits during a scan and can serve the next pair type after filling. Captured pointers remain valid until graph destruction. The prefix scan writes the inclusive totals to the device end-offset column in owner order. A negative count or a total exceeding `INT_MAX` marks that offset and all subsequent offsets as `-1`. Contact and candidate storage reject a negative final offset before filling the rows. An empty table has a total of zero. Host code can supply known offsets with `setEndOffset()` or download `NeighborRange::EndOffsetField` to read the GPU offsets.

For a buffered level-set node search, `LevelSetParticleSurfaceNodeNeighborStorage` keeps the active node count on the GPU alongside the compact node indices. Only that prefix contains current candidates. Its length survives a new graph capture while the list remains valid. The final end offset of the contact ranges gives the contact count, which can differ from the active node count.

| Entries in the range | Owner used to index the range table |
| --- | --- |
| Sphere–sphere or sphere–level-set contacts and their history | Master sphere row, with a separate table for each pair type. |
| Level-set–level-set candidate particles | Master level-set particle row. All surface nodes of that particle use its candidate list. |
| Level-set–level-set node contacts and their history | `globalSurfaceNodeIndex`, the sampling node's row in the `GlobalSurfaceNode` table. |

`ContactHistoryRangeStorage` is an alias for `HostDeviceStorage<int>`. Each entry stores the exclusive end offset from the previous step and defaults to zero. The first owner's history starts at zero and every later owner's history starts at the preceding row's end offset. Within that range, the slave particle index identifies the previous contact. These boundaries refer to the previous contact history table throughout the current search.

During a GPU surface-node candidate rebuild the current node contact count and end-offset columns are available after history capture. The count column holds zero for an empty candidate list, a negative encoded row for a single candidate, or the count for multiple candidates. Selection temporarily writes active global node indices into the offset column. Gathering the selected nodes copies their indices and restores counts together. The contact scan restores the current offsets, including empty owners. These temporary values never enter history or saved results.

For buffered node contacts, the GPU evaluates the active prefix and tallies actual contacts in contiguous blocks of 256 global nodes. It scans one count per block. Nonempty blocks compute local inclusive offsets, while an empty block writes the preceding total to every node. This preserves the global node ordering used by contact history and output without downloading the active count. Only the live particle-neighbor rows have their two area accumulators cleared.

A `LevelSetParticleNeighbor` stores the slave index and two area sums [m²]. The master's candidate range identifies the master. The slave index defaults to `-1` and both areas start at zero. Each search computes `totalContactArea_` from all detected nodes and `totalPenetratingNodeArea_` from the nodes with positive overlap. A penetrating node receives the fraction `contact.area() / totalPenetratingNodeArea` of the pair's effective mass. A touching node receives zero mass. A pair with only touching nodes has zero penetrating area.

Use `NeighborRangeStorage`, `ContactHistoryRangeStorage` and `LevelSetParticleNeighborStorage` for these three tables. Records with multiple fields use `HostDeviceStorage<Record>`. The GPU solver assigns buffered sphere and mixed slave indices from opposite ends of a shared index pool. Only scanned ranges are valid. Standalone slave indices, active global surface-node indices and particle-neighbor row indices use integer storage initialized with `-1`. Rebuild positions use `HostDeviceStorage<Vec3>` initialized with zero vectors. The common `Contact` base supplies the fields inherited by the two concrete contact tables.

## Interaction storage design

`SphereRelatedInteractionStorage` and `LevelSetInteractionStorage` own the tables listed below. A model with both particle families uses three instances, `sphereSphereInteractions_` and `sphereLevelSetInteractions_` of type `SphereRelatedInteractionStorage`, and `levelSetLevelSetInteractions_` of type `LevelSetInteractionStorage`. In both sphere batches the master is a sphere. The batch selects the slave particle table, so the same numeric slave index can refer to a sphere in one batch and a level-set particle in the other.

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

The last owner's `NeighborRange::endOffset()` gives the active contact count, including when the last owner has no contacts. An empty range table gives zero. Sphere batches use `contactRanges()` and the level-set batch uses `nodeContactRanges()`. The instance method `contactCount()` reads host ranges. A kernel uses the corresponding storage class's static `contactCount(ranges)` with the current device ranges. No host copy of the count is needed for force assembly or history capture.

Standalone GPU contact searches use a CUDA Graph and return the active count to the host. When inspecting a range table separately, `downloadContactCount(stream)` waits for the scan, reads the total and grows the device contact table if needed. Reacquire device views after growth because column addresses may change. Growth preserves previous device rows and leaves host rows unchanged. The [solver search](Solver-Workflow.md#gpu-search-scheduling) checks capacities before committing loads.

Call `captureContactHistory(stream)` before replacing the active ranges and contacts. A single kernel copies every owner end offset and the active spring rows in device memory. The final history offset defines the valid prefix, even when more rows are reserved. Sphere batches retain the slave index, previous normal and sliding, rolling and torsional spring deformations. The level-set batch retains the slave index and tangential spring deformation for each contacting master node. A truncated contact table marks the history ranges invalid with `-1` and suppresses field reads. Keep the snapshot available until history restoration finishes.

## Building and uploading an interaction layout

Call `sphereBatch.build(spheres)` or `levelSetBatch.build(particles, geometries)` when the owner topology changes. Both prepare the host layout without accessing the GPU. Sphere contact and history ranges have one row per sphere. Level-set candidate ranges have one row per particle, and contact and history ranges have one row per surface node. The level-set batch also rebuilds the host node mapping in particle and local-node order. Both builds preserve existing range rows. Appended contact ranges have zero count and repeat the previous final contact offset. New candidate and history rows start at their default values. The next history capture refreshes all owner offsets. Handle deletions and remap affected ranges and histories before calling `build`. If an owner count is smaller than an existing host or device range, `build` rejects the input before changing the layout.

CPU searches can use these tables immediately. For a GPU search, call `batch.upload(stream)` after `build`. It copies the host rows of every table to the device, including the contacts, ranges, histories and bonds. The level-set batch also uploads its global surface-node mapping, particle neighbor ranges and candidate entries. Each device table takes its host row count, including zero. `batch.download(stream)` restores every owner range and materializes only the active prefixes of contacts, histories and level-set particle candidates. The remaining device rows stay available for later searches. The solver uses these batch transfers in `initialize()` and `finalize()` for interactions assigned to the GPU.

Every `upload(stream)`, including solver initialization, first checks that corresponding host tables have the required lengths, that each range's device length fits its host length, and that range fields agree in every row present on both sides at upload time. A mismatch throws `std::invalid_argument`. The host layout prepared by `build` remains available. Before editing and re-uploading a running GPU batch, download the device results that must survive, including spring histories, bond damage and their associated range values. After a successful upload, host and device ranges have matching lengths and values. The next search writes owner counts and scans the ranges before reading the active total.

Before CPU contact search, `captureContactHistory()` copies the preceding active spring state and range ends for restoration during the search. A solver locks its execution mode at its first successful initialization. To switch backends, load the main fast-start archive into a fresh solver and select its execution mode before initializing it.
