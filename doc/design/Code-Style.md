# Code style

[Design overview](../../DESIGN.md)

## Naming

- Define domain objects, storage and device views as classes. Reserve `struct` for `Vec3`, `Mat3` and `Quaternion`. Use functions for calculations. Return a single result directly or write multiple results to named output references.
- For each new class, use its exact name, including capitalization, as the base name of its header and source file. For example, the class `ContactPair` uses `ContactPair.h` and `ContactPair.cpp`.
- Name types with nouns in `PascalCase`, such as `Sphere`, `ContactPair` and `ContactState`. Use `spatialGridLevel` for a particle search level and `spatialGridLevelIndex` for its index. The nested type `SpatialGridStorage::GridLevel` already identifies its domain.
- Prefix every template parameter with `t_` followed by a `lowerCamelCase` name that describes its role, such as `t_hostRow`, `t_field` or `t_readOnly`. Give parameter packs plural names such as `t_selectedFields`. Name class templates and their nested classes in `PascalCase`, such as `HostDeviceStorage` and `FieldView`.
- Use `lowerCamelCase` for functions. Start actions with a verb (`computeEffectiveMass()`, `updatePosition()`). Use the property name for a getter (`mass()`) and `set` for its setter (`setMass()`). Start boolean queries with `is`, `has` or `can`, as in `isActive()` and `hasContact()`.
- Use `compute` to calculate a result from the supplied state. Use `update` when the call advances persistent history, even if it also returns a force or torque. Particle loads include both force and torque.
- Use the same name for the same quantity in CPU and GPU calculations. Distinguish the contact material from a particle pair, and anchor separation from center separation.
- Pair CPU and GPU execution files by operation. For example, use `cpu/updateParticleSpatialGridCellMapping.h` and `gpu/updateParticleSpatialGridCellMappingKernel.h` for particle-to-cell mapping updates, and `cpu/contactSearch.h` and `gpu/contactSearchKernel.h` for contact search. Use the same launcher name for the same operation on both backends, with the GPU overload taking its CUDA stream.
- Prefix host functions that launch parallel work on CPU or GPU threads with `launch`, as in `launchUpdateParticleSpatialGridCellMapping()` and `NeighborRange::launchComputePrefixSumOnDevice()`. This includes launches through CUDA parallel algorithms. Suffix the `__global__` entry point executed by each thread with `Kernel`, as in `computeParticleSpatialCellHashesKernel()`. Storage transfers such as `upload(stream)` and `download(stream)` keep their operation names.
- End every non-static data member outside `src/math/` with exactly one underscore, as in `position_`, `force_` and `size_`. This applies to public, protected and private fields of classes and structs, including nested types, host and device views, arrays and references. Apply the rule throughout the repository, including examples, tutorials and validation cases.
- Only the mathematical types defined in `src/math/` retain their mathematical notation. For example, `sphereStates[i].position_.x` combines a member of a host view with a component of `Vec3`. The type of a field does not exempt its owner from the rule.
- Keep functions and static constants under their own naming rules. For example, `view.size_` is a data member, `storage.size()` is a function call and `k_pi` is a constant.
- Use nouns in `lowerCamelCase` for local variables and parameters, such as `particleId`, `timeStep` and `normalForce`. When an operand or direction matters, make it explicit. For example, `forceOnA` identifies the receiving particle and `normalFromAToB` identifies the normal direction.
- Use `torque` for the moment of a force about a particle center and for the section torque transmitted by a bond. Identify the reference point in the declaration.
- In every function, name each local variable, including short-lived intermediates, for the precise quantity or role it represents. For example, sphere initialization uses `momentOfInertia` for the scalar and `inertiaTensor` for the matrix. Mathematical functions may use conventional notation when its meaning is clear, such as `i` and `j` for matrix indices.
- Prefix fixed named constants with `k_` followed by a `lowerCamelCase` name, such as `k_pi`, `k_defaultTimeStep` or `k_threadsPerBlock`. Use plain `lowerCamelCase` for a local `const` variable that holds a computed result, such as `const Real normalForce = computeNormalForce();`.

### Contact search names

Apply the same vocabulary to declarations, definitions, lambda parameters, kernel arguments and local variables.

- Use `Index` for an object's identifier in its source table or local coordinate system, `Row` for a location in a reordered or packed table, `Offset` for a distance from a stated origin and `Count` for a length. A `sortedParticleRow` resolves to a `slaveParticleIndex`. Keep them separate even when both are integers.
- Use `Begin` and `End` for half-open ranges. An inclusive prefix sum supplies the exclusive end offset. Use `minimum` and `maximum` for inclusive geometric limits. Use separate indices for a spatial grid level and a cell in that level.
- Identify the owner and target with `master` and `slave`. Use the particle type when it identifies the role unambiguously. Distinguish `surfaceNodeWorldPosition`, `queryLocalPosition`, `foldedMasterPosition` and `nearestSdfGridNodeOffset`. Record units and direction in the declaration when needed.
- Distinguish a physical radius, a surface-node bounding radius and a conservative search bound. Use `particleVerletSkin` and `surfaceNodeVerletSkin` for the two buffer distances. When several batches share a signature, include the pair type, for example `sphereLevelSetVerletSkin`. Mark squared distances explicitly.
- Use `find` for lookup, `detect` for a geometric contact test and `launchSearch` for parallel contact production. Keep `launchUpdateParticleSpatialGridCellMapping` distinct from the initial grid `build`. Use `hasEligible…Pairs` for model eligibility and `hasValid…` for cache state. A search may be eligible and return zero contacts.
- Give each temporary a single role. In particular, distinguish candidate counts from active contact counts and node numbers from particle indices. Avoid shortened names such as `idx`, `pos` and `tmp` when they hide that distinction. Conventional coordinates such as `x`, `y` and `z` are appropriate inside interpolation formulas.

### Grids, cells and coordinate frames

A grid name must tell the reader what the grid represents. Use the same names in both execution backends, including lambda parameters and temporary variables.

| Meaning | Examples |
| --- | --- |
| Particle search in world space | `spatialGrid`, `sphereSpatialGrid`, `levelSetParticleSpatialGrid`, `spatialGridLevelIndex` |
| Search cell and occupied storage row | `minimumSpatialCellCoordinates`, `spatialCellHash`, `spatialCellRow`, `spatialCellRowEnd` |
| Signed-distance field (SDF) in the geometry frame | `sdfGridOrigin`, `sdfGridSpacing`, `inverseSdfGridSpacing`, `sdfGridNodeCountsPerAxis` |
| Interpolation in an SDF cell | `minimumSdfCellCoordinates`, `sdfCornerNodeIndices`, `nearestSdfGridNodeOffset` |
| SPH neighbor lists | `fluidCellListUpdate_`, `wallCellListUpdate_` |
| VTK output topology | `vtkCellCount`, `pointsPerVtkCell`, `vtkCellOffsets` |

- Use `levelSetParticleSpatialGrid` for the spatial grid that indexes level-set particle centers. Every geometry supplies its own SDF samples. Use `spatialGrid` and `spatialCell` for particle search, and `sdfGrid` and `sdfCell` for geometry sampling. Avoid ambiguous names such as `grid`, `levelSetGrid` and `cell`.
- Use the same grid terminology in member names, parameters, local variables and device views. Use `BySpatialGridLevel` for a collection indexed directly by level, such as `particleIndicesBySpatialGridLevel[spatialGridLevelIndex]`. Use `InSpatialGridLevelOrder` for a flat sequence, such as `particleIndicesInSpatialGridLevelOrder_`. Each level occupies a contiguous range in that sequence.
- Keep spatial cell coordinates, hashes and packed rows distinct. The exclusive end of an occupied spatial cell range is the row just past its last entry. The maximum coordinates of a search box are inclusive. For SDF samples distinguish a local node index from the packed row obtained by adding `signedDistanceOffset`.
- For triangle meshes, distinguish a surface vertex (`vertexIndex`), a triangle (`triangleIndex`) and a bounding volume hierarchy node (`hierarchyNodeIndex`).
- Distinguish the surface node in the master frame, its world position and its position in the slave frame. Use `surfaceNodeInMasterFrame`, `surfaceNodeWorldPosition` and `surfaceNodeInSlaveFrame`. A periodic image can change the spatial query position without changing a particle's stored position.
- Existing domain-qualified accessors such as `SpatialGridStorage::cells()` and `LevelSetGeometry::gridSpacing()` identify the grid through the owning type. Carry that meaning into the name of a local variable receiving their result. Generic indexing functions such as `linearGridIndex` can be used for multiple layouts.

## Declarations and definitions

- Within each access section, group member functions that take a `cudaStream_t` first, followed by functions without a stream parameter. Keep this grouping in the corresponding source file. A device view accessor or an inline device query belongs to the second group when it takes no stream argument.
- In storage classes, put upload overloads first in the stream group, followed by downloads and then other stream operations. In the group without a stream, place any constructors, destructor and copy/move declarations first. Then place accessors returning host records or tables by reference (including borrowed host data pointers), followed by `add` overloads, `build` and `set` functions, and the remaining operations, value queries and device views. Keep overloads adjacent within each group, with the writable accessor before its matching const accessor. Order member definitions in each implementation file to match their declarations.
- Setters return `void` and write their properties or compute their derived values. Call `isValid()` explicitly to validate a domain object. The two particle storages, the bond storage and the four material storages call the object's own `isValid()` before inserting or replacing a host row. Rejection throws `std::invalid_argument` and preserves the host data and device upload state. `GeometryStorage::add()` validates its complete geometry input.
- Use `Real` for physical scalars in solver code and examples.
- Use braces for in-class member initializers and spell out special defaults such as `int particleMaterialIndex_{-1};`. In `src/material`, write zero and boolean defaults explicitly, for example `Real density_{0};` and `bool dashpotDampingEnabled_{false};`. Elsewhere, a zero default can use `{}`.
- Put the class definition and member function declarations in the header (`ContactPair.h`). Define the member functions in the matching source file (`ContactPair.cpp`).
- Define templates and `constexpr` functions used in constant evaluation in the header so their definitions are visible at the point of use.
- Put helper functions and constants used by only one `.cpp` file in an anonymous namespace in that file.

## Include order

In a `.cpp` file, arrange `#include` directives in the following order. Separate groups with a blank line and sort each group alphabetically by header path.

1. The matching header, such as `"ContactPair.h"` in `ContactPair.cpp`.
2. Other FunDEMGamma headers.
3. Third-party library headers.
4. C and C++ standard library headers.

Each header includes its own dependencies directly. Including the matching header first in the source file helps expose missing dependencies.

## Formatting

- Indent each level by four spaces. Use Allman braces for namespaces, types, functions, lambdas, and control blocks. Place the opening brace on its own line and align it with the closing brace.
- Start each `else`, `catch`, and trailing `while` clause on its own line after the preceding closing brace. Use braces for `if` and `for` bodies, including single statements. Keep short braced initializers such as `{0}` on the same line as their declaration.
- Keep the return type and function name on the same line. Put `(` immediately after the name and separate parameters with a comma and one space. Mark read-only member functions with `const` after the parameter list.
- Place writable lvalue references (`T&`) first, followed by read-only lvalue references (`const T&`), then all remaining parameters. Preserve the relative order within each group when updating a signature. For example, `Quaternion::tryFromAxisAngle(rotation, axis, angle)` writes to `rotation`, reads `axis` by const reference and takes `angle` by value.
- Keep a function signature on one line when it fits within 120 columns. Otherwise break after `(` and put each parameter on its own line, indented four spaces. Apply the same rule to declarations and definitions.
- Keep a short call on one line within 120 columns. For a long call, break after `(`, indent the arguments four spaces from the statement, and keep the closing `)` with the last argument.
- Group short arguments by physical meaning in signature order. Keep master and slave quantities in separate groups. Put long field accesses or nested calculations on separate lines when needed. Use corresponding group boundaries for the CPU and GPU calls, with the CUDA stream last.
- Use the repository's `.clang-format` settings for brace placement, spacing, and indentation. Group arguments by their physical meaning when formatting long calls.

## Division

- For every `/` or `/=`, establish why the divisor cannot be zero on the path that evaluates it. If zero is possible, handle it before division. Preserve the defined behavior for that case, such as coincident bond endpoints or an invalid input.
- When input validation guarantees a nonzero divisor, name the validating function and the condition in a short comment beside the formula. For a derived divisor, explain how that condition makes the expression nonzero. For example, a positive bond area also gives a positive circular section radius, so their product is positive.
- A visible local guard or an obviously nonzero constant explains itself. One comment can cover adjacent formulas that share the same guarantee. Execution functions rely on the solver's validated inputs.

## Comments

- Write documentation in English. Use Doxygen `///` above declarations or above definitions when there is no separate declaration. Mark each header with `/// @file`. Use implementation comments to explain algorithm choices and special cases.
- Give every class its own description, including nested and private classes. State its responsibility and the data it owns or borrows. Document any lifetime or invalidation rules for persistent state or borrowed views.
- Explain what each template does at its declaration or definition. Use `@tparam` for every template parameter, including type parameters, value parameters and parameter packs. Describe each parameter's role and any requirements it must satisfy.
- Describe what every function does, including constructors, accessors, private functions and file-local functions. A short accessor can use one sentence. For operations with side effects, explain what changes and record relevant preconditions and failure behavior.
- List `@tparam` and `@param` entries in declaration order. Mark an output reference with `@param[out]` and a reference that reads and updates its argument with `@param[in,out]`. Use `@return` when the result needs explanation. Describe what happens to outputs on failure. For stream operations, state which stream orders the work and when the host result is ready.
- Put SI units in square brackets at the end of parameter and member descriptions, as in `Mass density [kg/m³].`.
- Place a short member comment after the declaration with `///<`. Record units, reference frame, sign convention or accumulation interval as appropriate. In `.cpp` files, use `//` to explain the reason for an algorithm choice or special case.

The illustrative `ContactPair` class below integrates a normal force over time. Its input convention is positive in compression. Convert the signed animation field `normal_force` to this convention by reversing its sign.

**ContactPair.h**

```cpp
/// @file ContactPair.h
#pragma once

#include "math/Constants.h"

namespace fundem
{
    /// Tracks the interaction between two particles for the lifetime of their contact.
    class ContactPair
    {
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

**ContactPair.cpp**

```cpp
#include "ContactPair.h"

namespace fundem
{
    void ContactPair::accumulateNormalImpulse(Real normalForce, Real timeStep)
    {
        normalImpulse_ += normalForce * timeStep;
    }

    Real ContactPair::normalImpulse() const
    {
        return normalImpulse_;
    }
} // namespace fundem
```
