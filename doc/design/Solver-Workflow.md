# Solver workflow and execution backends

[Design overview](../../DESIGN.md)

Write floating-point formulas directly for the physical range of the solver. The caller supplies values within that range. Keep array bounds, index conversions and allocation sizes checked. Host setters and storage insertion functions check their inputs during model construction. Particle, geometry and material row indices supplied to the solver must refer to its corresponding tables. Code in `execution/cpu`, `execution/gpu` and `execution/sharedCore` uses those inputs directly. This includes time steps, particle and material bindings, and material parameter ranges. Branches inside an update implement the physical law or the numerical method, such as prescribed motion at infinite mass, contact separation and irreversible bond fracture.

Shared-core headers include `contactDetection.h`, `contactFunction.h`, `bondFunction.h` and `motionFunction.h`. Each exposes ordinary host/device functions with concrete scalar or math types such as `Real`, `Vec3`, `Mat3` and `Quaternion`. Function templates, domain records and storage views are outside this interface. The CPU or GPU caller selects the fields and passes their values or references. Each call corresponds to a physical update, such as the force on one contact or the advance of bond damage. Mutable output references precede const references and scalar values.

## Particle motion integration

`execution/sharedCore/motionFunction.h` advances linear velocity and position for both point masses and rigid bodies. Rigid bodies also advance angular velocity and orientation. Call `integrateLinearVelocity` and `integratePosition` for translation, and `integrateAngularVelocity` and `integrateOrientation` for rotation. Each function updates its first argument in place.

Start with assembled forces and torques. Apply a half-step velocity update to all particles, advance all positions and orientations by one full step using those velocities, recompute the forces and torques at the new poses, then apply the second half-step velocity update. Gravity is an acceleration added during each velocity update. The rotational update evaluates Euler's equation in body coordinates with the body-frame inertia tensor. The pose update uses the world angular velocity to advance and normalize the body-to-world quaternion.

At a fixed orientation the rotational kick adds the applied torque impulse to world angular momentum. During the anisotropic pose update, the solver holds world angular momentum fixed, advances with the midpoint angular velocity and reconstructs angular velocity from the new orientation. The zero-inverse-mass path preserves both velocities during the force update. Such a body can stay stationary or move at prescribed linear and angular velocities during the pose update. A zero interval leaves the state unchanged.

## Contact detection

`execution/sharedCore/contactDetection.h` evaluates one candidate pair or surface node at a time. The normal points from slave to master in world coordinates. Only candidate searches pad the squared radius for roundoff. Sphere pairs with center distance squared greater than the squared sum of their radii have no contact. For accepted pairs the overlap is `max(0, radiusSum - centerDistance)`. Zero overlap gives zero force, including dashpot damping. Every positive geometric overlap participates in the force calculation. For two spheres the contact point lies halfway between their facing surfaces. Coincident centers have no unique normal and yield no contact.

For a sphere or a master surface node against a slave level set, transform the world query position with `inverseRotateUnit(slaveOrientation, queryWorldPosition - slavePosition)`. Pass this local position to `findSdfInterpolationCell`. Each SDF grid axis includes its first node and excludes its last node, where an interpolation cell would extend beyond the stored samples. For sphere queries, the stored distance field must cover the centers of spheres that can touch the shape. If the lookup succeeds, gather its eight signed distances in the returned order. CPU search borrows each shape's contiguous samples through `GeometryStorage::signedDistanceData(geometryIndex)` and reads the eight local indices. On the device read `geometries.signedDistances_.data_[signedDistanceOffset + localIndex]`.

On each axis, SDF interpolation locates the nearest node at `fma(nodeIndex, gridSpacing, gridOrigin)` and returns the signed offset from that node in grid spacings. Midpoint ties use the lower node. An internal face belongs to the cell starting there. The outer upper face is excluded. Distance and gradient interpolation start at the upper endpoint for a negative offset and the lower endpoint otherwise. This preserves small displacements on both sides of a face without clamping the interpolation coordinate. The two level-set detectors use the trilinear signed distance and its outward gradient. Both detectors reject a negative computed overlap, retain exact zero as touching and preserve every positive overlap. Candidate bounds allow for coordinate transforms and interpolation roundoff, but these margins never enter the overlap calculation. A flat cell has no contact normal. For a sphere, overlap equals radius minus signed distance. The contact point bisects the penetration segment, at an offset of `radius - overlap / 2` from the sphere center toward the slave surface. For a surface node, overlap equals the negative signed distance and the contact point bisects the penetration segment. Search keeps the total touching and penetrating area in `totalContactArea()` and the sum of areas with positive overlap in `totalPenetratingNodeArea()`. Only the positive-overlap area determines the effective mass used by the nodal dashpots.

For the broad phase, `computeSpatialGridSearchBounds` selects an inclusive box of spatial cells. The SDF query uses `findSdfContactCell` to locate the interpolation cell in the slave geometry. When buffering surface nodes, `computeBufferedSdfCellBounds` bounds the SDF cells that a moving node can reach.

The CPU entry points in `execution/cpu/contactSearch.h` use the mapping for the current host positions. The overloads in `execution/gpu/contactSearchKernel.h` take a CUDA stream and use current device positions. Both traversals expand the search interval by a roundoff allowance derived from the position relative to the grid origin and the search radius, then convert its endpoints to cell indices. An endpoint close to a grid face can include the adjacent cell. Sphere–level-set pairs use the conservative search radius before sampling the signed distance. For level-set pairs, the master supplies its node extent and the slave supplies its field search bound. These candidate checks include roundoff at tangency. Use a separate sphere contact batch for each of the first two searches.

| Search | Search owner and contact rows |
| --- | --- |
| `launchSearchSphereSphereContacts` | A mobile sphere owns its contact with a fixed sphere. Of two mobile spheres, the smaller radius owns the pair, with equal radii ordered by original sphere index. The owner and spring history stay stable when other particles change the grid bands. Each pair yields at most one contact. |
| `launchSearchSphereLevelSetContacts` | Each sphere queries the level-set grid and remains the master even when it is fixed. The contact uses the sphere center to sample the slave geometry. |
| `launchSearchLevelSetLevelSetContacts` | Each mobile particle starts at its own grid level and visits coarser mobile levels and the final fixed-particle level when present. Of two mobile particles, the smaller surface-node radius supplies the nodes, with ties broken by original index. Features sampled only by the slave can escape this one-sided search. Each penetrating or touching master node yields one contact per matching slave. |

Initialization uses the particle counts and the first populated grid level to check whether a pair type can occur. It excludes self pairs and pairs of two fixed bodies. On periodic axes, the strict half-period check combines radii from distinct eligible particles. Mobile level sets are ordered by surface-node radius, with input order breaking ties. For each possible mobile slave, the preceding master has the largest eligible radius. A fixed slave can pair with the largest mobile master. The solver skips empty search paths and their history copies. Each bond batch remains independent of contact eligibility.

The CPU and GPU entry points share the same three file stems, `sphereSphereContactSearch`, `sphereLevelSetContactSearch` and `levelSetLevelSetContactSearch`. GPU files append `Kernel`. Common traversal and output routines live in `contactSearchInternal.h` on the CPU and `contactSearchDevice.h` on the GPU.

All three searches skip pairs of fixed bodies. On the CPU, OpenMP workers search contiguous blocks of original owner rows. Each interaction batch reuses a buffer for each block in owner order. The search prepares sufficient host capacity for every output table before publishing results. A single block can transfer its allocation directly. A multiple-block merge reuses existing table capacity when possible and publishes large batches in parallel into disjoint row ranges. The interaction layout records each level-set particle's global surface-node range. For a level-set pair, the worker prepares the slave image, field data and pair effective mass once, processes all master nodes and accumulates both areas, then assigns the effective mass to each buffered node. Each candidate node is sampled once per slave. Build the CPU sources with OpenMP enabled to use multiple workers. The same functions also run serially.

On the supplied CUDA stream, each search enqueues counting and the inclusive scan, waits for the final offset read to reserve enough device rows, and fills the active prefix. The level-set search does this for both particle candidates and node contacts. Its count pass completes both area sums for each pair before the fill pass computes the nodal effective masses. For mixed and level-set contacts, an optional scratch buffer retains the first hit per owner from the count pass. Exactly one hit allows the fill pass to reuse the normal, overlap and slave or pair index. Multiple hits follow the full traversal. A cold or sparse batch, a request larger than 64 MiB or insufficient scratch memory selects the regular two passes.

With cached surface nodes, the CPU scans only active rows when at most half the nodes are candidates. The GPU uses a compact scan below one active row in 32. Both restore the full global owner ranges, including empty gaps and the trailing range. The dense path avoids expansion work on crowded surfaces. Both paths clear obsolete counts when the active set becomes empty.

The returned count is the active length. Contact writes are ordered on the same stream. Standalone search clears force and energy outputs on reused rows. The solver passes `assembleForcesImmediately` to GPU searches because force assembly overwrites these outputs on the same stream before any callback or download. Both paths initialize geometry and restore or clear the springs. A matching history restores the spring deformations using the owner range and slave index. Use the returned count as the valid contact length for assembly and output. The next load evaluation captures the updated springs from this active prefix before replacing the contact ranges.

## Verlet candidate caches

Separate `SphereRelatedVerletStorage` tables store the two sphere-related
candidate lists. A zero skin selects direct search for that pair type.
A positive skin stores slave indices by owner and centers at the last rebuild.
Prescribed translations of fixed particles count toward the displacement bound.

- Sphere–sphere search adds the two largest displacements of distinct particles.
  Two particles with equal displacements both count.
- Sphere–level-set search adds the maximum sphere displacement and the maximum
  level-set center displacement. The buffered bound uses the sphere radius and
  the shape's orientation-independent `searchBoundingRadius()`.

The solver checks cache validity before mapping particles to cells. The GPU combines the enabled checks into one transfer of six scalars and one stream synchronization. The first four scalars are squared center displacements for the two sphere-related batches. The last two are displacement bounds for level-set particle pairs and surface nodes. Hybrid checks sphere-related candidates on the GPU and level-set pairs on the CPU. A step with no valid device cache to check skips the transfer.

Rebuild at or above the chosen skin. Otherwise the triangle inequality bounds
how far an omitted pair can approach. Cached pairs still use current poses,
periodic images and signed distances. Both sphere-related tables are reset at
initialization. A shared level-set grid update is necessary only for direct
search or a particle-pair rebuild. A node-only rebuild uses the particle list.

For code accessing the storage directly, `SphereSphereVerletStorage` is a type
alias. Use `slaveParticleIndices()` for the packed `int` indices and
`masterReferencePositions()` for sphere centers. Mixed searches also store
level-set centers in `slaveReferencePositions()`.

Level-set pairs can reuse particle candidates and master surface-node
candidates in separate tables. The solver checks reference positions and
orientations before reusing them. At each level the CPU and GPU reduce
disjoint groups of particles. Each group retains the largest master motion,
the largest slave motion and the largest sum from two distinct particles.
Merging two groups compares both internal sums and the two cross-group sums.
This excludes self pairs and preserves ties between distinct particles.
A rebuilt particle table invalidates the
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
[Configuration](../Configuration.md#contact-search-caches)

## Execution preconditions

Model insertion establishes material and bond bindings. Initialization prepares grid mappings, owner ranges and device storages. CPU, GPU and shared execution functions consume these inputs directly. The solver observes CUDA launch errors at the dispatch boundary. Allocations and CUDA library operations propagate failures when they occur.

Validate finite values and ordinary parameter ranges at insertion, configuration, or once at an external entry point before its step loop. Keep time-stepping loops, particle and pair loops, and their helpers free of extra numerical validation such as `isFinite()`. Keep the checks required to protect divisions and document unchecked denominators.

Execution keeps the branches that handle empty workloads, CUDA thread bounds, contact and fracture criteria, and zero or degenerate divisors. The representable range of computed contact counts belongs to the range type.

## Assembling particle forces and torques

After contact detection restores spring histories, call `launchClearParticleLoads` once per particle storage and call `launchAssembleInteractionForces` once per interaction batch. Add external forces and torques only after all contacts and bonds have contributed to the particles. For sphere–sphere and sphere–level-set pairs pass the particle storage(s), the mutable interaction batch, the particle material table, the linear contact material table, the bond material table and the time step. For level-set–level-set pairs pass the particles, the mutable batch, the level-set contact material table, the bond material table and the time step. On the GPU, pass the active contact count returned by the current batch's detection immediately before the time step and the owning CUDA stream last. The assembler launches threads for that many contacts and independently processes bonds when the count is zero. Order history capture, detection, assembly and integration on the same stream.

Use `ensureParticleMaterialCount(particleMaterialCount)` to size a contact material table for all unordered particle material pairs. Bind a contact material with `setParticleMaterialIndices(particleMaterials, first, second)`, then call `LinearContactMaterialStorage::add` or `LevelSetContactMaterialStorage::add` with that record. The call checks the entire record with `isValid()` before expanding the table or replacing an existing pair. It writes the valid record at `unorderedPairIndex(first, second)` and returns that row. Adding (1,2) or (2,1) targets row 4. If the table is shorter than five rows it grows to five. Repeating the pair leaves the length unchanged and the last record wins. Gaps and explicitly preallocated rows receive their ordered pair indices and valid default coefficients. Default LS pairs have zero normal and tangential stiffness per unit area. The first upload and any upload after growth must transfer the full table. After an in-place replacement in an uploaded table, use a full or selected-field upload to transfer the changed coefficients.

In a force evaluation the CPU loop or CUDA kernel reads the current contact geometry, kinematics and material coefficients, advances its spring state by the supplied time step once, and writes the force, normal force magnitude and elastic energies back to the contact. Sphere-related contacts also write the direct rolling and torsional torque. Call `captureContactHistory` before the next detection to retain the resulting springs.

Each contact contributes the freshly computed world force F to the master and −F to the slave. Their torques about their centers are `cross(masterArm, F) + directTorque` and `cross(slaveArm, -F) - directTorque`, with both arms pointing from the particle center to the contact point. The direct torque is zero for a level-set node. Loads add to each particle's running totals, including reactions on fixed particles. Serial CPU loops add directly. In parallel, each CPU worker combines consecutive level-set node contact contributions to the same master before atomically adding that total. Parallel slave loads and other parallel contact and bond loads use atomic additions. Only rows in the active prefix from the final contact range end offset participate.

For each intact bond in its assigned batch, the CPU loop or GPU thread rotates the endpoint arms and directions, then calls `computeBondForceAndTorques` for the undamaged elastic response. With fracture enabled, `updateBondDamage` uses the material at `bondMaterialIndex` and the trial section loads. `applyBondDamageToResponse` scales the force, endpoint couples and energies before the caller adds each force lever arm and accumulates the particle loads. A bond that breaks contributes zero in that evaluation and retains its damage history on subsequent evaluations. Assembly commits bond damage from the current trial loads even when the contact spring time interval is zero.

## Single-contact updates

`execution/sharedCore/contactFunction.h` calculates sphere-related and level-set contact responses from the contact geometry, particle kinematics, material properties and spring history. Both contact types call `updateContactForceAndSpring` to advance the tangential spring and compute the contact force. Sphere-related contacts call `updateSphereContactTorqueAndSprings` to advance the rolling and torsional springs and compute their torque. The wrappers `updateContactForceAndEnergies` and `updateSphereContactTorqueAndEnergies` also write the corresponding elastic energies. The assembly entry points select the coefficients using the two particle material indices and update the contact and both particles together.

The relative velocity is the master's contact-point velocity minus the slave's. For positive overlap, the signed normal force includes the dashpot. Its absolute value sets the friction limit. Elastic radial return updates each spring history, then only the admissible fraction of the dashpot force is added. In the Hertz model, normal damping uses tangent stiffness and normal elastic energy is two fifths of elastic force times overlap. Nonpositive overlap clears the force, energies and all spring histories. For LS nodes, stiffness uses tributary area, prescribed pair damping uses the node's area fraction and derived damping uses the node's effective mass directly.

Sliding histories for sphere and LS contacts, and rolling histories for sphere contacts, retain their length when projected into the current tangent plane. The update adds the current step's displacement after this projection. If a nonzero history is parallel to the new normal within numerical tolerance, use a deterministic perpendicular direction with the original length. Sphere-related history stores the prior contact normal. Restoring torsion takes its signed component along that normal and carries the same component along the current normal.

## Single-bond updates

`computeBondForceAndTorques` in `execution/sharedCore/bondFunction.h` follows the FunDEMBeta elastic bond formula. It computes the axis from slave to master, axial displacement, four elastic energies, the force on the master, section torque and the two signed endpoint couples. Its four coefficients are `B1 = axialStiffness`, `B2 = shearStiffness * referenceLength²`, `B3 = bendingStiffness - B2/4 - torsionalStiffness/2` and `B4 = torsionalStiffness`. For the final force `F` on the master, the torques about the particle centres are `masterEndpointTorque + cross(masterArm, F)` and `slaveEndpointTorque + cross(slaveArm, -F)`. The bond strength calculation uses the direct section torque from bending and torsion. When the two anchors coincide, the bond axis follows the normalized difference between the slave and master endpoint normals. If the normals also coincide, the axis follows the direction from the slave centre to the master centre. When both centres coincide, the common normal takes a sign fixed at binding: negative for the first endpoint acting as master, positive for the second. With this rule the axis reverses under endpoint exchange and rotates with the pair.

An undamaged bond with fracture disabled responds elastically. Strength-only fracture follows FunDEMBeta. A shear capacity of zero or less causes immediate fracture. For a positive capacity, fracture requires `normalStress > tensileStrength` or `shearStress > shearCapacity`. Equality preserves the bond. CPU and GPU round the products used in endpoint rotation, trial loads and section stresses before summation so the strict comparison sees the same inputs on both backends. With stiffness softening enabled, FunDEMGamma follows FunDEMBeta and checks strength at the end of each step. The first trial state to reach the criterion sets the onset stress, effective displacement and Benzeggagh–Kenane toughness. A step that overshoots the tensile threshold therefore records the overshot stress. If the resulting failure displacement is at or below the onset displacement, the bond breaks in that step. The maximum effective displacement and damage persist across unloading and reloading. A partially damaged bond retains its axial compression stiffness. A fully broken bond transmits zero force and torque and stores zero elastic energy, including on subsequent compression.

## Solver framework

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

`DEMExecutionMode::Hybrid` integrates spheres on the GPU and level-set particles on the CPU. The GPU searches sphere–sphere and sphere–level-set contacts and assembles the contacts and bonds of both batches. The CPU updates the level-set grid, searches level-set–level-set contacts and assembles the loads of that batch. A Hybrid model with no spheres stays in Hybrid mode. Hybrid transfers the four level-set kinematic fields before evaluating mixed candidates or bonds. Only a mixed search that needs the mapping triggers a level-set grid upload. The CPU can search level-set pairs while the GPU assembles mixed loads. With mixed contacts or bonds, Hybrid downloads the level-set forces and torques before adding CPU loads. Otherwise the CPU clears its own loads locally. Sphere loads remain on the GPU. The Hybrid external-load callback then updates both particle views.

The execution mode, CPU thread count, GPU device, output directory, animation output interval and extra animation fields are fixed during initialization. The first successful `initialize()` locks these settings for the lifetime of the solver. Initialization prepares the contact material tables, builds both grids and the three interaction layouts, and uploads the tables used by the selected GPU path through their `upload(stream)` methods. It evaluates loads at the current step, including during continuation and after checkpoint restore. This evaluation uses a zero spring interval and keeps the step and time fixed. The first successful initialization fixes all domain bounds and the enabled periodic axes for the lifetime of the solver. A restored solver keeps the saved periodic axes and the bounds on those axes. Before its first successful initialization, the bounds on nonperiodic axes can be adjusted.

`Configurating` allows additions, ordinary setters and `initialize()`. Successful initialization enters `Stepping`, which allows integration and finalization. An initialization error returns to `Configurating`. After a failed first preparation, configuration can be corrected and retried. If the initial load callback throws after a device search, the solver restores the GPU range tables from the host before a retry. Hybrid restores only the two sphere-related batches. This keeps the normal host/device consistency checks in effect. It does not roll back side effects in user callbacks. Call lifecycle methods outside the callbacks.

Call `finalize()` in `Stepping` to make the results available on the host. `run()` calls it when the step loop finishes. CPU results are already in the host tables. GPU execution downloads both particle populations, contacts, ranges, histories, bonds and level-set candidates. Hybrid downloads the spheres and both sphere-related interaction batches. The level-set particle states and level-set–level-set results are already in host storage. After downloading results, `finalize()` returns to `Configurating` and unlocks additions and ordinary settings. A failed download leaves the solver in `Stepping` so `finalize()` can be retried. The next initialization rebuilds the spatial grids and prepares the interaction tables. Configure bonds from the latest host particle poses after finalization.

The solver calls prescribed-motion hooks before grid mapping and contact search. Its `updateParticleLoads` functions capture history from the preceding active contact tables before contact search. Large host histories and range tables are copied in parallel. They assemble contact and bond loads and then apply external and coupling loads. The GPU callbacks and history captures use the supplied stream. In Hybrid, sphere-related histories stay on the GPU and level-set–level-set history stays on the host.

The default time step is `1.e-6` s. `setTimeStep()` accepts positive, finite values. `step()` requires `Stepping`. The first step after initialization uses its refreshed forces and torques for the first half kick. Subsequent steps in the same run use the preceding step's loads. Each step advances the poses, captures the preceding contact state, searches and updates loads, and completes the second half kick. An exception during integration or load evaluation propagates to the caller. The step index and time retain their previous values, but particle and interaction tables can contain a partial step. End the solve and discard the solver instance after such an error.

`run()` returns immediately in `Configurating` when the stopping step has already been reached. With steps remaining, it calls `initialize()`, which writes the shared animation geometry in HDF5 builds. An initialization at step zero with steps remaining writes the initial animation frame after evaluating the loads, including after loading a checkpoint. New loads and interactions contribute during initialization and are used for the next half kick. A restored run uses the checkpoint contact tables as the history source for this first search.

After each complete step, `run()` writes an animation frame when the global step index is a multiple of the positive animation interval. `addSteps(stepCount)` sets the stopping step to the current step index plus `stepCount`. Once that step is reached, `run()` calls `finalize()` and publishes a fast-start archive in HDF5 builds. If a scheduled frame fails, the solver preserves the completed step and time, calls `finalize()` and propagates the error. A subsequent run advances to the next step and follows the same animation interval.

## SPH execution and two-way wall coupling

The optional SPH GPU build uses one FP64 SPHinXsys archive for both execution
modes. The host selects the native CPU or SYCL policy when constructing
the operators. Both paths use the same DEM clock, acoustic limits, advection
windows, density regularization and kernel correction.

Before preparing output, the solver checks that SYCL and CUDA use the same
device and context. At step zero, sampling uses the bound rows after any
prescribed motion. Fixed and moving walls have separate SPHinXsys tables.
Each binding maps a distinct DEM row to a range in its own wall table,
even when several rows use the same geometry.

The GPU uses the native SPHinXsys per-particle CFL kernels and their final
time-step formulas. Up to 2,048 active rows, one work group strides over
the fluid and writes its maxima directly to pinned host memory. Larger
populations reuse device scratch space for a two-pass reduction. At the start of an
advection window, viscosity and surface tension update force without changing
velocity. A single traversal then evaluates both the acoustic and advection
limits. Within a window only the acoustic limit is needed. The reduction
covers the active fluid rows, excluding any unreleased capacity.

The first fluid query after a cold start or restore waits for the DEM stream
before reading the managed particle count. When another step is scheduled,
the solver caches the next acoustic limit at the end of the exchange, before
resuming CUDA work. Steps holding a reaction can reuse that limit. A new
window still evaluates the acoustic limit again after updating forces.
For later acoustic substeps within the same exchange, the GPU computes the
limit during substep preparation, once the new window's forces are ready.

The GPU schedules native CK operations with SYCL event dependencies. The
first pass publishes every particle's pressure. Each row then accumulates
inner, fixed-wall and moving-wall momentum in that order and updates its
velocity. Inlet conditions use the current sorted rows of unreleased particles
before any neighbor reads velocity. Density-rate evaluation and wall
pressure reactions can run independently. Both must finish before the
density update because each wall reads the pre-update fluid density.
Wall samples with no fluid neighbors still clear the previous pressure
load. The solver waits for the final event before accumulating impulses,
committing positions, injecting a layer or sorting particles.

Wall sample counts are constant from binding until teardown. The GPU path
uses those counts without reading managed memory during a submission.
The active fluid count is read before each chain. Native relation updates
invalidate the affected interaction kernels when neighbor buffers grow.

For fluid pairs, the first momentum evaluation of a window stores the
native kernel derivative in neighbor-list order. The SPHinXsys Riemann
solver, gradient correction and neighbor accumulation order are unchanged.
The density pass and subsequent momentum passes reuse the derivative while
positions remain fixed. Each pass still reads current volumes, pressures or
velocities. The cache is rebuilt after position commits, sorting, injection
and checkpoint restoration, including restoration inside an open window.
Wall derivatives are evaluated by the native contact operators.

The transient cache uses one double per reserved directed fluid neighbor.
When that capacity grows, the previous allocation is released first. If the
new buffer would exceed one quarter of currently free GPU memory or cannot
be allocated, both acoustic halves evaluate derivatives directly. The next
capacity increase triggers another allocation decision. Checkpoints contain
no derived cache data.

At an exchange, the solver waits for the DEM stream before SYCL borrows
the CUDA position and orientation columns. Each moving owner derives its
average linear and angular velocities from the two endpoint poses. The
angular increment follows the shorter quaternion arc. A reduction returns
the maximum translational speed plus the rotational speed at the outermost
sample. One work group traverses the owners in strides and writes this bound
to pinned host memory. The solver uses it to limit the displacement during
an advection window.

At each acoustic start, the solver interpolates the pose and updates sample
velocities and accelerations, including the centripetal term. Positions and
normals stay aligned with their neighbor lists throughout an advection
window. The next window refreshes the fluid and moving wall cell lists and
both directions of each fluid–wall relation. The fixed cell list is reused.

At binding time, each owner's contiguous sample range is split into chunks
of up to 1,024 samples in the fixed or moving wall table. A SYCL work group
reduces pressure and viscous forces and their torques about the interpolated
center within each chunk. One work item per owner combines the partial
loads in chunk order and shifts the torque to the first center of the
interval before weighting each substep by its duration. The scratch space
is reused across acoustic steps and rebuilt when restoring a checkpoint.
The accepted motion and averaged reaction replace the previous values together
at the exchange endpoint. A CUDA kernel adds the reaction to existing DEM
loads and shifts the torque to the current center on every step, including
steps that reuse a held reaction.

The coupling loop keeps the wall history and sample fields on the GPU.
Wall diagnostics download only owner loads. A result request, a scheduled
frame or a checkpoint collects fluid fields in original particle order.
A checkpoint between exchanges retains the last accepted wall motion
alongside the current DEM poses.

Jet layer times use the continuous native clock. An event ends the current
advection window, activates rows from the preallocated particle buffer and
refreshes neighbors at the next window. While a jet is active, the native
CK emitter sets the velocity of the unreleased rows between acoustic halves.
The inverse ID map is rebuilt on the active backend after sorting or restore.

A positive surface tension enables the single-phase continuum surface force
once per advection window. The GPU labels connected surfaces in device
memory, counts their particles, and packs each isolated interface into a
contiguous range using a prefix sum. A work group reduces the force and
area-weighted normal matrix for each range and applies its correction in
parallel. Explicit SYCL event dependencies order the curvature and smoothing
passes and the surface labeling stages, even on an out-of-order queue.
The scratch arrays never enter the checkpoint.
Regions touching a wall or an inlet can exchange momentum with that boundary.
Zero surface tension skips the operator, scratch arrays and capillary time limit.

Both backends use the same archive. A GPU restore delegates the saved
columns and ordered neighbor lists to the device before advancing. It
preserves the active inlet layers, previous force contributions, last
accepted wall motion and reaction, and remaining advection time.

See the [SPH configuration reference](../SPHDEM-Configuration.md#gpu-model-limits)
for supported models and continuation rules.

## Animation file output

`data/AnimationOutput.h` provides host-side `writeGeometryLibrary()` and `writeAnimationFrame()`. Link `FunDEMGamma::output` when HDF5 development headers and libraries are available. In HDF5 builds, `DEMSolver::initialize()` writes `animation/geometry.vtkhdf` once per initialization from the current geometry table. All frames share the library. Further runs on the same solver retain earlier frames. A solver created from a checkpoint starts a new recording at step zero. Each geometry block keeps its original row ID, local node coordinates, and local triangle connectivity. The solver writes `animation/frame_step_<step>.vtkhdf` with a zero-padded global step number. It reads the available host rows and downloads the GPU-backed particle and interaction tables when writing during a solve. Hybrid uses the host level-set particles and level-set–level-set interactions.

After publishing each animation frame, the solver refreshes `animation/animation.pvsm` using the saved frames and the shared geometry library. `run()` refreshes the scene again after finalization. Open the scene with **File → Load State** in ParaView 6.1 to play the saved geometry and poses.

The particle blocks contain stable body IDs, positions, velocities and either sphere radii or level-set geometry IDs. Level-set orientations are stored as `wxyz` for positioning the mesh. The contact tables contain active contact points, normals and signed normal forces, with traction positive. Bond tables contain the world anchor midpoint and normal stored by the latest bond force evaluation, and the damage factor. A broken bond keeps its last evaluated point and normal. In each interaction `id1` is the slave and `id2` is the master.

Use `AnimationOutputFields` to register additional stored columns by member field tag. For example, `fields.spheres_.add<PointMass::InverseMassField>("inverse_mass")` adds the host sphere inverse mass. In `DEMSolver::configure()`, call `setAnimationOutputFields(fields)` to save the extra selections. Field names must be single HDF5 dataset names and unique within their group. Contact and bond extensions also reserve their default dataset names. An empty selection uses the default columns. Field configuration is available in builds without HDF5. Additional particle columns are under `/fundem_gamma/particle_fields` and interaction columns are in their existing interaction groups. The geometry cross-file reference and the bond fields are FunDEMGamma extensions to the ON-DEM prototype.

## Fast-start archives

In an HDF5 build, a successful `run()` with steps publishes `restart.fstart` at the root of the configured output directory, which defaults to `output/`. A DEM checkpoint consists of this file alone. A version 3 coupled checkpoint also has a sibling named `restart.<extension_kind>.<checkpoint_id>.fstart`, with extension kind `sph`. The solver publishes the companion before replacing the stable main archive. Initialization preserves the last published checkpoint and any selected input checkpoint in the output directory. After a new checkpoint is published, the solver removes the previous output companion if neither the current output nor a distinct selected input archive still references it. The animation files follow their own cadence. Use a separate destination to retain earlier animation and diagnostic files.

`data/FastStart.h` declares the native HDF5 archive. The root attribute `format_version` identifies the archive format. Loading checks `solver_kind` against the selected solver. Its value is 0 for DEM and 1 for SPH–DEM. In the main archive, `/simulation` stores the completed DEM step index, time, time step, gravity, domain bounds and enabled periodic axes. `/model` contains materials, geometry and model properties. `/state` contains particle states, persistent bond state and the complete active contact tables with their owner ranges. The runtime history is captured from the active tables before search.

The companion's `/SPH` group preserves the SPH backend and wall coupling state. The reader checks the companion's extension kind, checkpoint ID, solver kind and DEM step against the main archive. The SPH payload preserves its own accepted time, which follows acoustic integration. Version 2 coupled archives store `/SPH` inline and remain readable.

Pass the main archive to `loadFastStart(path)`. The loader resolves the companion in the same directory and restores the saved model into a fresh solver of the matching kind. The new run starts at step and time zero with no steps scheduled. The recorded step and time describe the source checkpoint. Keep both coupled files together with the original companion filename when moving a checkpoint. Configure the execution mode, threads or GPU device, and output settings for the new run. The DEM checkpoint restores the search bounds and periodic axes for continuity. Call `addSteps()` after restoring to set the number of steps in the new run. Any prescribed motion or external-load callbacks come from the application case class.
