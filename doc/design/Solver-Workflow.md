# Solver workflow and execution backends

[Design overview](../../DESIGN.md)

Start with the [solver lifecycle](#solver-framework) to see what
`configure()`, `run()` and `step()` do. For the details of one time step,
follow [integration](#particle-motion-integration), [contact detection](#contact-detection)
and [force assembly](#assembling-particle-forces-and-torques). The
[GPU schedule](#gpu-search-scheduling) and [SPH coupling](#sph-execution-and-two-way-wall-coupling)
describe how those operations run on each backend.

The CPU and GPU backends share the physical update functions under
[`src/execution/sharedCore/`](../../src/execution/sharedCore). The backend
selects rows and passes the required fields to these functions. Configuration
and storage insertion check ordinary model inputs before execution.
See [execution preconditions](#execution-preconditions) for the checks that
remain in the step loop.

## Particle motion integration

[Motion functions](../../src/execution/sharedCore/motionFunction.h) implement
a velocity-Verlet step. Initialization evaluates the loads at the starting
pose. Each subsequent step uses the loads from the previous evaluation.

1. Advance linear and angular velocities by half a time step with
   `integrateLinearVelocity` and `integrateAngularVelocity`.
2. Use these velocities to advance positions and orientations by one full
   time step with `integratePosition` and `integrateOrientation`.
3. Apply prescribed motion, search for contacts and assemble loads at the
   new poses.
4. Finish the velocity updates using the new loads and the remaining half
   step. Gravity contributes to both linear velocity updates.

The angular velocity update applies the torque impulse at fixed orientation.
For anisotropic inertia, the orientation update holds world angular momentum
constant, evaluates angular velocity at the midpoint and reconstructs it at
the final pose. Isotropic bodies keep constant angular velocity during the
orientation update. The solver normalizes the body-to-world quaternion.

Infinite-mass particles retain their prescribed velocities when loads are
applied. Their poses still advance if either velocity is nonzero.

## Contact detection

`execution/sharedCore/contactDetection.h` evaluates one candidate pair or surface node at a time. The normal points from slave to master in world coordinates. Only candidate searches pad the squared radius for roundoff. Sphere pairs with center distance squared greater than the squared sum of their radii have no contact. For accepted pairs the overlap is `max(0, radiusSum - centerDistance)`. Zero overlap gives zero force, including dashpot damping. Every positive geometric overlap participates in the force calculation. For two spheres the contact point lies halfway between their facing surfaces. Coincident centers have no unique normal and yield no contact.

For a sphere center or master surface node querying a level-set particle, transform the world query position with `inverseRotateUnit(slaveOrientation, queryWorldPosition - slavePosition)`. Pass this local position to `findSdfInterpolationCell`. Each SDF grid axis includes its first node and excludes its last node, where an interpolation cell would extend beyond the stored samples. For sphere queries, the stored distance field must cover the centers of spheres that can touch the shape. If the lookup succeeds, gather its eight signed distances in the returned order. CPU search borrows each shape's contiguous samples through `GeometryStorage::signedDistanceData(geometryIndex)` and reads the eight local indices. On the device read `geometries.signedDistances_.data_[signedDistanceOffset + localIndex]`.

On each axis, SDF interpolation locates the nearest node at `fma(nodeIndex, gridSpacing, gridOrigin)` and returns the signed offset from that node in grid spacings. Midpoint ties use the lower node. An internal face belongs to the cell starting there. The outer upper face is excluded. Distance and gradient interpolation start at the upper endpoint for a negative offset and the lower endpoint otherwise. This preserves small displacements on both sides of a face without clamping the interpolation coordinate. The two level-set detectors use the trilinear signed distance and its outward gradient. Both detectors reject a negative computed overlap, retain exact zero as touching and preserve every positive overlap. Candidate bounds allow for coordinate transforms and interpolation roundoff, but these margins never enter the overlap calculation. A flat cell has no contact normal. For a sphere, overlap equals radius minus signed distance. The contact point bisects the penetration segment, at an offset of `radius - overlap / 2` from the sphere center along the negative contact normal. For a surface node, overlap equals the negative signed distance and the contact point bisects the penetration segment. Search keeps the total touching and penetrating area in `totalContactArea()` and the sum of areas with positive overlap in `totalPenetratingNodeArea()`. Only the positive-overlap area determines the effective mass used by the nodal dashpots.

For the broad phase, `computeSpatialGridSearchBounds` selects an inclusive box of spatial cells. The SDF query uses `findSdfContactCell` to locate the interpolation cell in the slave geometry. When buffering surface nodes, `computeBufferedSdfCellBounds` bounds the SDF cells that a moving node can reach.

The CPU entry points in `execution/cpu/contactSearch.h` use the mapping for the current host positions. The overloads in `execution/gpu/contactSearchKernel.h` take a CUDA stream and use current device positions. Both traversals expand the search interval by a roundoff allowance derived from the position relative to the grid origin and the search radius, then convert its endpoints to cell indices. An endpoint close to a grid face can include the adjacent cell. Sphere–level-set pairs use the conservative search radius before sampling the signed distance. For level-set pairs, the master supplies its node extent and the slave supplies its field search bound. These candidate checks include roundoff at tangency. Use a separate sphere contact batch for each of the first two searches.

| Search | Search owner and contact rows |
| --- | --- |
| `launchSearchSphereSphereContacts` | A mobile sphere owns its contact with a fixed sphere. Of two mobile spheres, the smaller radius owns the pair, with equal radii ordered by original sphere index. The owner and spring history stay stable when other particles change the grid bands. Each pair yields at most one contact. |
| `launchSearchSphereLevelSetContacts` | Each sphere queries the level-set particle spatial grid and remains the master even when it is fixed. The contact uses the sphere center to sample the slave geometry. |
| `launchSearchLevelSetLevelSetContacts` | Each mobile particle starts at its own grid level and visits coarser mobile levels and the final fixed-particle level when present. Of two mobile particles, the smaller surface-node radius supplies the nodes, with ties broken by original index. Features sampled only by the slave can escape this one-sided search. Each penetrating or touching master node yields one contact per matching slave. |

Initialization uses the particle counts and the first populated grid level to check whether a pair type can occur. It excludes self pairs and pairs of two fixed bodies. On periodic axes, the strict half-period check combines radii from distinct eligible particles. The solver gathers the automatic Verlet skin inputs and periodic reach data in one pass over the level-set particles. For periodic domains it orders unique mobile geometries by surface-node radius, keeping the first particle on ties. Repeated instances of a geometry also contribute an equal-radius pair. For each possible mobile slave, the preceding master has the largest eligible radius. A fixed slave can pair with the largest mobile master. The solver skips empty search paths and their history copies. Each bond batch remains independent of contact eligibility.

The CPU and GPU entry points share the same three file stems, `sphereSphereContactSearch`, `sphereLevelSetContactSearch` and `levelSetLevelSetContactSearch`. GPU files append `Kernel`. Common traversal and output routines live in `contactSearchInternal.h` on the CPU and `contactSearchDevice.h` on the GPU.

All three searches skip pairs of fixed bodies. The CPU reads each spatial grid level’s occupied range directly from the current mapping. The explicit range overload of `visitGridCandidates()` remains available to callers with a restricted set of cells. A single search block runs directly on the calling thread. Searches with at most 32 owners stay serial unless they also process more than 32 surface nodes. The sphere search with a writable spatial grid owns the direct remap and the buffered rebuild. The read-only overload consumes an existing mapping. For multiple blocks, OpenMP workers search contiguous blocks of original owner rows. Each interaction batch reuses a buffer for each block in owner order. The search prepares sufficient host capacity for every output table before publishing results. A single block can transfer its allocation directly. A multiple-block merge reuses existing table capacity when possible and publishes large batches in parallel into disjoint row ranges. The interaction layout records each level-set particle's global surface-node range. For a level-set pair, the worker prepares the slave image, field data and pair effective mass once, processes all master nodes and accumulates both areas, then assigns the effective mass to each buffered node. Each candidate node is sampled once per slave. Build the CPU sources with OpenMP enabled to use multiple workers. The same functions also run serially.

On both backends, successive X scanlines within a spatial grid level have increasing hashes. Each scanline starts at the first occupied cell left unvisited by the preceding scanline. Each periodic image starts a fresh traversal. The CPU and GPU also share the SDF cell test for buffered surface nodes. GPU kernels count matches, scan owner counts and fill contact rows in the original traversal order.

| Pair | Reuse between counting and filling |
| --- | --- |
| Sphere–sphere | Direct search saves up to eight slave indices per sorted sphere. Verlet searches already have a list. |
| Sphere–level set | Save the slave index, world normal and overlap. Try two hits per sphere when multiple targets exist and the history table holds at least one row per four spheres. If the request exceeds the budget, try one slot before falling back to direct queries. |
| Level set–level set | Save one particle-neighbor row, normal and overlap per search node. Accumulate both pair areas before computing nodal effective mass. |

GPU capacity estimates exclude fixed–fixed pairs. Nodal estimates count the nodes of mobile owners while retaining the original global indices of all nodes. The cache never limits the number of contacts. If an owner has more matches than slots, its fill pass repeats the complete query. Scratch allocations are optional, with a limit of 64 MiB per request. Level-set caches also require a history capacity of at least one row per 32 owners. A missing cache leaves the two-pass search intact.

Standalone GPU searches run a search graph, return the active count to the host and clear force and energy fields on reused rows. Solver searches can leave these fields for assembly to overwrite before callbacks or downloads. Both paths initialize contact geometry and restore the previous springs by owner and slave index.

## GPU search scheduling

GPU and Hybrid builds require CUDA Toolkit 12.0 or newer and a device supporting unified addressing. [`CudaSolverGraph`](../../src/execution/gpu/CudaSolverGraph.h) records phases with `cudaGraphInstantiateFlagDeviceLaunch` and uploads them before the first dispatch. Every phase uses the same device-launch mechanism. The caller stream orders the uploads and the initial launch.

The GPU checks the Verlet displacement bounds once per evaluation. It queues the required spatial grids, particle lists, surface-node list and exact contact search in dependency order using `cudaStreamGraphTailLaunch`. Before capture the solver sizes a shared workspace for the largest reduction, selection or scan. Hits survive the scan in a separate optional buffer shared by the three searches. The cache is limited to 64 MiB. The spatial grid uses the same CUB arguments to size and run its sort and cell selection. A direct query always refreshes its spatial grid. When a direct and a buffered query share the level-set particle spatial grid, the direct query still needs a fresh mapping. Rebuilding level-set particle candidates invalidates the surface-node list. A node-only rebuild can reuse the particle list.

The solver keeps sphere–sphere and sphere–level-set slave indices at opposite ends of one GPU pool. Each scan reserves the exact length at its end, leaving the other list in place. Contact and history columns use stable allocations from the CUDA stream-ordered memory pool because recorded callbacks can hold raw field addresses. Owner end offsets partition their active prefixes. Level-set selection and scan sizes remain fixed during replay, with inactive counts padded by zeros. Independent searches returning an `int` retain the caller's candidate storage across calls. Their final capacity check puts the contact count into the progress report, so the caller waits once for the search result.

<a id="gpu-step-batches"></a>

### Continuous GPU execution

With `setExecutionGpu(gpuDeviceId)`, standalone GPU DEM `run()` advances to the next scheduled animation frame or the stopping step. Without HDF5 the target is the stopping step. No host progress check occurs between successful iterations within a submission.

Interactive pure DEM callers use `advanceGpuSteps()` to set an absolute target
at the next frame, application event or requested step limit. With a host predicate,
the worker checks for commands during replay and writes a single mapped signal
on request. The device reads this signal after the second velocity update and
`applyStepEndpointGpu()`. The worker receives the completed step and time when
the graph returns. Standalone `run()` leaves the signal disabled.

An explicit `step()` clears the continuous target before reusing the search
graph. Its force and velocity updates come from the single-step path. The
next continuous invocation restores the device clock from the completed
step, including any intervening single steps.

1. Integrate the first velocity half-step, advance poses, apply prescribed motion and capture the preceding contact history.
2. Update candidates as needed. Count, scan and fill the exact contacts. A failed reservation suppresses the corresponding writes and prevents the force phase from launching.
3. Assemble contact and bond loads, apply external loads and finish the velocity update. Advance physical time and launch the next motion phase on the GPU if the target has not been reached.

The first submission extends the initialization search with motion and force phases. It uploads only the two new phase handles, preserving device-owned pool positions, current Verlet lists and their rebuild flags.

At the end of a submission the host reads the clock, device launch status and any requests for additional rows. The initial reservation is capped by the number of possible pairs. Larger tables keep spare rows. If a reservation runs out at step `i`, the solver retains step `i − 1` as the last completed step, copies the requested lengths and previous pool capacity, releases the old graph and scratch, grows storage and records a new schedule. It enters the search phase with the existing poses and history. A retry skips motion and history capture, even if another table also needs to grow. A negative scan result signals an unrepresentable index and terminates the run.

Initialization, explicit steps and continuous GPU runs share [two GPU callbacks](../Configuration.md#gpu-callbacks). The kernel launched by `applyPrescribedMotionGpu()` reads the same device step index as the kernel launched by `applyExternalLoadsGpu()`. The solver uploads the index once for each host-driven evaluation. A single-step search that outgrows a table restores the current index in the replacement graph before the search retry.

During continuous GPU execution, the device advances the index after the second velocity update. A new graph captures both callbacks again after storage growth. Each callback must read the current step inside the kernel and avoid host-side decisions that depend on the step. CPU, Hybrid and SPH–DEM runs call virtual `step()` once per DEM step, including GPU coupling.

A capacity request is recoverable. If a batch fails with an exception, a half-step may remain on the device. The solver retains the exception and rethrows it on subsequent calls to `step()` or `finalize()`. Discard that solver and resume from the last complete checkpoint.

## Verlet candidate caches

Each `SphereRelatedVerletStorage` keeps the owner ranges and reference centers
for one sphere-related candidate list. A zero skin selects direct search for that pair type.
A positive skin stores slave indices by owner and centers at the last rebuild.
Prescribed translations of fixed particles count toward the displacement bound.

- Sphere–sphere search adds the two largest displacements of distinct particles.
  Two particles with equal displacements both count.
- Sphere–level-set search adds the maximum sphere displacement and the maximum
  level-set center displacement. The buffered bound uses the sphere radius and
  the shape's orientation-independent `searchBoundingRadius()`.

The GPU reduces the squared center displacements for the two sphere-related batches and the motion bounds for level-set particle pairs and surface nodes. The device uses these bounds to select the next graphs to launch. Hybrid evaluates its sphere-related searches on the GPU and its level-set pair search on the CPU.

Rebuild at or above the chosen skin. Otherwise the triangle inequality bounds
how far an omitted pair can approach. Cached pairs still use current poses,
periodic images and signed distances. Both sphere-related tables are reset at
initialization. The level-set particle spatial grid needs a new mapping only for direct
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

After contact detection restores spring histories, call `launchClearParticleLoads` once per particle storage and call `launchAssembleInteractionForces` once per interaction batch. Add external forces and torques only after all contacts and bonds have contributed to the particles. For sphere–sphere and sphere–level-set pairs pass the particle storage(s), the mutable interaction batch, the particle material table, the linear contact material table, the bond material table and the time step. For level-set–level-set pairs pass the particles, the mutable batch, the level-set contact material table, the bond material table and the time step. On the GPU, append the owning CUDA stream after the time step. The kernel reads the final range offset on the device and traverses the active rows with a bounded grid-stride loop. The bond kernel runs independently, even with zero active contacts. Order history capture, detection, assembly and integration on the same stream.

Use `ensureParticleMaterialCount(particleMaterialCount)` to size a contact material table for all unordered particle material pairs. Bind a contact material with `setParticleMaterialIndices(particleMaterials, first, second)`, then call `LinearContactMaterialStorage::add` or `LevelSetContactMaterialStorage::add` with that record. The call checks the entire record with `isValid()` before expanding the table or replacing an existing pair. It writes the valid record at `unorderedPairIndex(first, second)` and returns that row. Adding (1,2) or (2,1) targets row 4. If the table is shorter than five rows it grows to five. Repeating the pair leaves the length unchanged and the last record wins. Gaps and explicitly preallocated rows receive their ordered pair indices and valid default coefficients. A default level-set pair has zero normal and tangential stiffness per unit area. The first upload and any upload after growth must transfer the full table. After an in-place replacement in an uploaded table, use a full or selected-field upload to transfer the changed coefficients.

In a force evaluation the CPU loop or CUDA kernel reads the current contact geometry, kinematics and material coefficients, advances its spring state by the supplied time step once, and writes the force, normal force magnitude and elastic energies back to the contact. Sphere-related contacts also write the direct rolling and torsional torque. Call `captureContactHistory` before the next detection to retain the resulting springs.

Each contact contributes the freshly computed world force F to the master and −F to the slave. Their torques about their centers are `cross(masterArm, F) + directTorque` and `cross(slaveArm, -F) - directTorque`, with both arms pointing from the particle center to the contact point. The direct torque is zero for a level-set node. Loads add to each particle's running totals, including reactions on fixed particles. Serial CPU loops add directly. In parallel, each CPU worker combines consecutive level-set node contact contributions to the same master before atomically adding that total. Parallel slave loads and other parallel contact and bond loads use atomic additions. Only rows in the active prefix from the final contact range end offset participate.

For each intact bond in its assigned batch, the CPU loop or GPU thread rotates the endpoint arms and directions, then calls `computeBondForceAndTorques` for the undamaged elastic response. With fracture enabled, `updateBondDamage` uses the material at `bondMaterialIndex` and the trial section loads. `applyBondDamageToResponse` scales the force, endpoint torques and energies before the caller adds each force lever arm and accumulates the particle loads. A bond that breaks contributes zero in that evaluation and retains its damage history on subsequent evaluations. Assembly commits bond damage from the current trial loads even when the contact spring time interval is zero.

## Single-contact updates

`execution/sharedCore/contactFunction.h` calculates sphere-related and level-set contact responses from the contact geometry, particle kinematics, material properties and spring history. Both contact types call `updateContactForceAndEnergies` once per contact to advance the tangential spring, compute the force and store the normal and tangential elastic energies. Sphere-related contacts also call `updateSphereContactTorqueAndEnergies` for rolling and torsion. When a spring is cleared, its energy is cleared in the same call. The assembly entry points select the coefficients using the two particle material indices and update the contact and both particles together.

The relative velocity is the master's contact-point velocity minus the slave's.
Its component `vₙ` along the slave-to-master unit normal is positive during
separation. For positive overlap `δ`, the normal force on the master along
this direction is `Fₙ = kₙ δ − cₙ vₙ`. The Coulomb limit is `μ |Fₙ|`. The
animation field `normal_force` uses the opposite sign, with compression
negative.

Elastic radial return updates each spring history, then only the admissible fraction of the dashpot force is added. For Hertz–Mindlin contacts with damping derived from the damping ratio `β`, the normal dashpot coefficient is `2β √(5 m_eff kₙ / 4)` and the sliding coefficient is `2β √(5 m_eff kₛ / 6)`. Here `m_eff` is the effective mass, `kₙ` the Hertz secant stiffness and `kₛ` the Mindlin sliding stiffness. The normal elastic energy is two fifths of the elastic normal force times the overlap. Nonpositive overlap clears the force, energies and all spring histories. For level-set nodes, stiffness uses tributary area, prescribed pair damping uses the node's area fraction and derived damping uses the node's effective mass directly.

Sliding and rolling histories for sphere-related contacts and tangential histories for level-set contacts retain their length when projected into the current tangent plane. The update adds the current step's displacement after this projection. If a nonzero history is parallel to the new normal within numerical tolerance, use a deterministic perpendicular direction with the original length. Sphere-related history stores the prior contact normal. Restoring torsion takes its signed component along that normal and carries the same component along the current normal.

## Single-bond updates

`computeBondForceAndTorques` in `execution/sharedCore/bondFunction.h` computes the undamaged elastic response. It returns the axis from the slave anchor to the master anchor, axial displacement, the elastic energies of the four deformation modes, the force on the master, the section torque and the two endpoint torques. Its four coefficients are `B1 = axialStiffness`, `B2 = shearStiffness * referenceLength²`, `B3 = bendingStiffness - B2/4 - torsionalStiffness/2` and `B4 = torsionalStiffness`. For the final force `F` on the master, the torques about the particle centers are `masterEndpointTorque + cross(masterArm, F)` and `slaveEndpointTorque + cross(slaveArm, -F)`. The bond strength calculation uses the direct section torque from bending and torsion. When the two anchors coincide, the bond axis follows the normalized difference between the slave and master endpoint normals. If the normals also coincide, the axis follows the direction from the slave center to the master center. When both centers coincide, the common normal takes a sign fixed at binding: negative for the first endpoint acting as master, positive for the second. With this rule the axis reverses under endpoint exchange and rotates with the pair.

With fracture disabled, an intact bond responds elastically. With fracture
enabled, the solver evaluates the **undamaged** trial loads at every force
evaluation, including initialization. The peak normal stress is the sum of
axial stress (positive in tension) and peak bending stress. The available
shear strength is
`shearStrength = cohesion - internalFrictionCoefficient * normalStress`.

**Brittle fracture.** With softening disabled, the bond breaks if `shearStrength <= 0`, `normalStress > tensileStrength` or `shearStress > shearStrength`. Equality with a positive strength limit alone does not break a bond. CPU and GPU round the products used in endpoint rotation, trial loads and section stresses before summation so the strict comparison sees the same inputs on both backends.

**Stiffness softening.** Damage begins if `shearStrength <= 0` or, for positive shear strength, if `(max(0, normalStress) / tensileStrength)² + (shearStress / shearStrength)² >= 1`. If both critical energies are zero, the bond breaks at onset. Otherwise the first trial state to reach the criterion sets the onset stress, effective displacement and Benzeggagh–Kenane toughness. A step that overshoots the tensile threshold therefore records the overshot stress. If the resulting failure displacement is at or below the onset displacement, the bond breaks in that step. The maximum effective displacement and damage persist across unloading and reloading. A partially damaged bond retains its axial compression stiffness. A fully broken bond transmits zero force and torque and stores zero elastic energy, including on subsequent compression.

## Solver framework

For a new case, call `configure()` and then `run()` on the same host thread.
Use [manual stepping](../Configuration.md#manual-stepping) when the application
needs control after each step.

| Action | Consequence |
| --- | --- |
| `configure()` | Register materials, geometry, particles and bonds in dependency order. |
| `initialize()` | Prepare the search tables, evaluate loads at the current step and enter `Stepping`. |
| `step()` | Advance one complete step, including the two half-step velocity updates. |
| `finalize()` | Bring the results back to the host and return to `Configurating`. |
| `run()` | Handle initialization, integration and finalization. In an HDF5 build, schedule animation frames and publish a checkpoint after a successful run with steps. |

### Callbacks and model ownership

`applyPrescribedMotionCpu()`, `applyPrescribedMotionGpu()` and `applyPrescribedMotionHybrid()` can set position, orientation, linear velocity and angular velocity before the solver searches for contacts. The external-load callbacks later read those fields and write force and torque. On the CPU, index the borrowed view with `sphereStates[i]` or `levelSetParticleStates[i]`. GPU hooks use the borrowed field views and the solver stream. Hybrid gives the device sphere view and host level-set view to each hook. For external loads, it also supplies const sphere-related tables and a host-only const level-set–level-set interaction view. The default Hybrid hooks call the CPU and GPU hooks with empty views for the population handled by the other backend. The solver owns the tables and their lengths throughout each callback.

`DEMSolver` owns two particle tables, four material tables, the geometry, the sphere and level-set particle spatial grids, and the three interaction tables for sphere–sphere, sphere–level-set and level-set–level-set pairs. CPU operations use the host rows. Single-GPU operations use the device columns of the same storages on the selected stream. Output reads the required fields back into those storages.

Derive from `DEMSolver` and override `configure()` to assemble the model before calling `initialize()`. The protected configuration setters, `add` overloads and const table accessors are available to the derived solver. Register materials and geometry first, then bind particles to the corresponding tables of this solver. The particle mass and inertia then use the same material and geometry rows as contact calculations. The solver checks sphere material indices, level-set material and geometry indices, and both material indices of each contact pair before insertion. An index outside the solver's corresponding table throws `std::out_of_range`.

In `configure()`, bind bond endpoints using this solver's `spheres()` or `levelSetParticles()`. Use the index returned by `add(bondMaterial)` and its material row to configure the bond material and area, then call `add(bond)`. The solver selects the interaction table by pair type and checks the endpoint and material row indices. The bond must have a positive cross-sectional area if its registered material enables fracture. The returned bond index is local to the selected interaction table.

### Execution modes

Configure with `FUNDEMGAMMA_ENABLE_CUDA=OFF` to build the host solver
with a C++ compiler. CMake publishes
`FUNDEMGAMMA_HAS_CUDA` through its targets. CUDA device interfaces and sources
are compiled only in CUDA-enabled builds, while shared fixed-size arrays use
the C++ standard library in CPU-only builds. Selecting GPU or Hybrid in a
CPU-only solver reports an unavailable backend during configuration.

Call `setExecutionCpu(cpuThreadCount)`, `setExecutionGpu(gpuDeviceId)` or `setExecutionHybrid(cpuThreadCount, gpuDeviceId)` during configuration. CPU selects host-only execution and sets the requested OpenMP thread count. GPU selects a visible CUDA device and sets one OpenMP thread. Hybrid selects a visible CUDA device and sets the requested OpenMP thread count. These settings take effect on the calling thread. The solver defaults to CPU mode and uses the calling thread's OpenMP setting until configured.

Call initialization, stepping and finalization on the configured host thread while keeping its OpenMP setting and selected CUDA device. Each storage binds its device columns to the first GPU used for them.

`DEMExecutionMode::Hybrid` integrates spheres on the GPU and level-set particles on the CPU. The GPU searches sphere–sphere and sphere–level-set contacts and assembles the contacts and bonds of both batches. The CPU searches level-set–level-set contacts and assembles the loads of that batch. A Hybrid model with no spheres stays in Hybrid mode. Hybrid transfers the four level-set kinematic fields before evaluating mixed candidates or bonds. While the GPU searches for sphere-related contacts, the CPU captures level-set history, checks displacement bounds and updates the host mapping for level-set pairs. Initialization allocates the device spatial grid for level-set particles once when mixed searches are eligible. The graph updates its own device mapping from the transferred poses. The Hybrid host remap leaves that device allocation intact, including when the graph is rebuilt after growth. The CPU can search level-set pairs while the GPU assembles mixed loads. With mixed contacts or bonds, Hybrid downloads the level-set forces and torques before adding CPU loads. Otherwise the CPU clears its own loads locally. Sphere loads remain on the GPU. The Hybrid external-load callback then updates both particle views.

### Initialization and finalization

Initialization prepares the contact material tables, builds both spatial
grids and all three interaction layouts, and uploads the data needed by
the selected GPU path. It evaluates loads with zero elapsed spring time,
including at in-memory continuation and checkpoint restore. This keeps the
step and time fixed. A trial load can still initiate bond damage.

The first successful initialization fixes execution mode, CPU thread count,
GPU device, output directory, animation interval, extra fields, domain bounds
and periodic axes for the life of the solver. Restoring a checkpoint
immediately fixes its periodic axes and their bounds. Nonperiodic bounds
can still change until the first successful initialization.

`Configurating` allows additions, ordinary setters and `initialize()`. Successful initialization enters `Stepping`, which allows integration and finalization. An initialization error returns to `Configurating`. After a failed first preparation, configuration can be corrected and retried. If the initial load callback throws after a device search, the solver restores the GPU range tables from the host before a retry. Hybrid restores only the two sphere-related batches. This keeps the normal host/device consistency checks in effect. It does not roll back side effects in user callbacks. Call lifecycle methods outside the callbacks.

Call `finalize()` in `Stepping` to make the results available on the host. `run()` calls it when the step loop finishes. CPU results are already in the host tables. GPU execution downloads both particle populations, contacts, ranges, histories, bonds and level-set candidates. Hybrid downloads the spheres and both sphere-related interaction batches. The level-set particle states and level-set–level-set results are already in host storage. After downloading results, `finalize()` returns to `Configurating` and unlocks additions and ordinary settings. A failed download leaves the solver in `Stepping` so `finalize()` can be retried. The next initialization rebuilds the spatial grids and prepares the interaction tables. Configure bonds from the latest host particle poses after finalization.

The `prepareParticleInteractionsCpu()`, `prepareParticleInteractionsGpu()` and `prepareParticleInteractionsHybrid()` stages apply prescribed motion before checking the candidate caches and updating the required spatial grid mappings. CPU and GPU modes complete contact detection here. Hybrid defers the host node search to `updateParticleLoadsHybrid()` so it can run concurrently with device assembly. Each backend captures the preceding active contact rows before the next search. The CPU copies large histories and range tables in parallel. GPU execution captures history once per evaluation, outside the part of the graph that may retry the search. The solver assembles contact and bond loads before applying external and coupling loads. The GPU callbacks and history captures use the supplied stream. In Hybrid, sphere-related histories stay on the GPU and level-set–level-set history stays on the host.

### Stepping and output scheduling

The default time step is `1.e-6` s. `setTimeStep()` accepts positive, finite values. `step()` requires `Stepping`. The first velocity half-step uses the forces and torques evaluated at initialization. Subsequent steps in the same run use the preceding step's loads. Each step advances the poses, captures the preceding contact state, searches and updates loads, and completes the second velocity half-step. An exception during integration or load evaluation propagates to the caller. An explicit step restores its previous step index and time. The host observes batched progress only at submission boundaries. In every execution mode the working tables can contain a partial step. The solver retains the original exception and rethrows it on subsequent initialization, stepping, finalization or animation output. Discard that solver and resume from a complete checkpoint. This restriction does not apply to a recoverable capacity request or a failed output after a complete step.

`run()` returns immediately in `Configurating` when the stopping step has already been reached. With steps remaining, it calls `initialize()`, which writes the shared animation geometry in HDF5 builds. An initialization at step zero with steps remaining writes the initial animation frame after evaluating the loads, including after loading a checkpoint. New loads and interactions contribute during initialization and are used for the next velocity half-step. A restored run uses the checkpoint contact tables as the history source for this first search.

After each complete step, `run()` writes an animation frame when the global step index is a multiple of the positive animation interval. `addSteps(stepCount)` sets the stopping step to the current step index plus `stepCount`. At the stopping step, `run()` calls `finalize()` and reuses the downloaded state if a frame is due. HDF5 builds then publish a fast-start archive. If a scheduled frame fails, the solver preserves the completed step and time, finalizes any active run and propagates the error. A subsequent run can continue from that step if steps remain. It does not retry a missed frame.

## SPH execution and two-way wall coupling

The optional SPH GPU build uses one FP64 SPHinXsys archive for both execution
modes. The host selects the native CPU or SYCL policy when constructing
the operators. Both paths use the same DEM clock, acoustic limits, advection
windows, density regularization and kernel correction.

On [native Windows](../DEMSPH-Windows.md), DPC++ compiles the SPHinXsys
archive and the fluid backend. MSVC and NVCC build the rest of the solver.
The device link consumes every SPHinXsys object and the final executable
links the SYCL registration object directly so archive extraction cannot
discard kernels. Both Windows and Linux retain the requested CUDA architecture
list for DEM and use its lowest capability for the SYCL image with PTX.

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

The private headers in `sph/backend/` isolate native particle registration, jet inlets, wall particle groups, GPU acoustic integration and checkpoint handling. Wall sampling reuses local geometric information for repeated instances of the same shape. Each instance retains its own transformed samples and owner indices.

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

`data/AnimationOutput.h` provides host-side `writeGeometryLibrary()` and `writeAnimationFrame()`. Link `FunDEMGamma::output` when HDF5 development headers and libraries are available. In HDF5 builds, `DEMSolver::initialize()` writes `visualization/dem/geometry.vtkhdf` once per initialization from the current geometry table. All frames share the library. Further runs on the same solver retain earlier frames. A solver created from a checkpoint starts a new recording at step zero. Each geometry block keeps its original row ID, local node coordinates, and local triangle connectivity. The solver writes `visualization/dem/step_<step>.vtkhdf` with the global DEM step padded to at least 12 digits.

For intermediate frames the solver downloads only changing display fields from the GPU. Particles need positions and velocities, plus orientations for level sets. Contacts need both particle indices, points, normals and forces for the active rows. Bonds need points, normals and damage. Radius, geometry ID and bond endpoints are already on the host. A custom column requests full rows for its table only. Hybrid reads level-set particles and level-set–level-set interactions directly from the host. Finalization always returns the complete state.

The first DEM frame creates `visualization/scene.pvsm` for preview. Intermediate frames publish their VTKHDF files directly. At run completion the solver indexes the full series once, including when the stopping step falls between frames. A derived solver can call `writeAnimationFrame()` to refresh the scene explicitly. An existing frame at that step is reused. Open the scene with **File → Load State** in ParaView 6 or later to play the saved geometry and poses.

At the end of a [coupled run](../SPHDEM-Configuration.md#view-coupled-results), the solver updates `visualization/scene.pvsm` for synchronized rigid and fluid playback. Frames in `visualization/sph/` have the same filenames as the matching frames in `visualization/dem/`. The solver writes `dem.vtkhdf.series` alongside the DEM frames and `sph.vtkhdf.series` alongside the SPH frames.

The particle blocks contain stable body IDs, positions, velocities and either sphere radii or level-set geometry IDs. Level-set orientations are stored as `wxyz` for positioning the mesh. The contact tables contain active contact points, normals and signed normal forces, with tension positive and compression negative. Bond tables contain the world anchor midpoint and normal stored by the latest bond force evaluation, and the damage factor. A broken bond keeps its last evaluated point and normal. In each interaction `id1` is the slave and `id2` is the master.

Use `AnimationOutputFields` to register additional stored columns by member field tag. For example, `fields.spheres_.add<PointMass::InverseMassField>("inverse_mass")` adds the host sphere inverse mass. In `DEMSolver::configure()`, call `setAnimationOutputFields(fields)` to save the extra selections. Field names must be single HDF5 dataset names and unique within their group. Contact and bond extensions also reserve their default dataset names. An empty selection uses the default columns. Field configuration is available in builds without HDF5. Additional particle columns are under `/fundem_gamma/particle_fields` and interaction columns are in their existing interaction groups. The geometry cross-file reference and the bond fields are FunDEMGamma extensions to the ON-DEM prototype.

## Fast-start archives

In an HDF5 build, a successful `run()` with steps publishes `checkpoint/restart.fstart` under the configured output directory, which defaults to `output/`. A DEM checkpoint consists of this file alone. The writer uses format version 2 for standalone DEM and version 3 for coupled SPH–DEM. A version 3 coupled checkpoint also has a sibling named `restart.sph.<checkpoint_id>.fstart`. The solver publishes the companion before replacing the stable main archive. Initialization preserves the last published checkpoint and any selected input checkpoint in the output directory. After a new checkpoint is published, the solver removes the previous output companion if neither the current output nor a distinct selected input archive still references it. The animation files follow their own cadence. Use a separate destination to retain earlier visualization files and time series.

`data/FastStart.h` declares the native HDF5 archive. The root attribute `format_version` identifies the archive format. Loading checks `solver_kind` against the selected solver. Its value is 0 for DEM and 1 for SPH–DEM. In the main archive, `/simulation` stores the completed DEM step index, time, time step, gravity, domain bounds and enabled periodic axes. `/model` contains materials, geometry and model properties. `/state` contains particle states, persistent bond state and the complete active contact tables with their owner ranges. The runtime history is captured from the active tables before search.

On load, a sphere–sphere or level-set–level-set bond must reference two distinct rows. Sphere and level-set indices belong to separate tables, so a mixed bond can have equal indices. A fracture-enabled bond requires a positive cross-sectional area.

The companion's `/SPH` group preserves the SPH backend and wall coupling state. The reader checks the companion's extension kind, checkpoint ID, solver kind and DEM step against the main archive. The SPH payload preserves its own accepted time, which follows acoustic integration. A closed advection window omits neighbor lists that will be rebuilt at the next window. Open windows, pending acoustic integration and valid initial neighbor lists retain the ordered neighbors needed for resumption. Version 2 coupled archives store `/SPH` inline and remain readable.

Pass the main archive to `loadFastStart(path)`. The loader resolves the companion in the same directory and restores the saved model into a fresh solver of the matching kind. The new run starts at step and time zero with no steps scheduled. The recorded step and time describe the source checkpoint. Keep both coupled files together with the original companion filename when moving a checkpoint. Configure the execution mode, threads or GPU device, and output settings for the new run. The DEM checkpoint restores the search bounds and periodic axes for continuity. Call `addSteps(n)` after restoring to set the number of steps in the new run. Any prescribed motion or external-load callbacks come from the application case class.
