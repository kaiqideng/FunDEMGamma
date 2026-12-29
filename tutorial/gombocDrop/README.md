# FunDEMGamma Tutorial 2 · Gömböc drop and self-righting

This tutorial models a Gömböc released from rest above a fixed horizontal
plane. After impact, the body rocks toward its stable equilibrium
orientation. The [C++ example](gombocDrop.cpp) uses one CPU thread.

## Model setup

1. Load the triangular mesh from [Gomboc.obj](Gomboc.obj) with
   `TriangleMesh::loadOBJ()`. The mesh contains 7,890 vertices and
   15,776 triangles.
2. Call `buildLevelsetGrid()` with a grid spacing of 2.3125 mm. This step
   constructs the signed-distance field that represents the particle
   geometry, computes the mass properties and shifts the local origin to
   the center of mass. The zero level set defines the particle surface.
3. Assign the geometry and material to the moving particle. Set its center
   of mass to (0, 0, 0.1) m and apply the initial orientation specified in
   `configure()`.
4. Define the floor with `PlaneWall`. The fixed 1 m × 1 m plane lies at
   z = 0 with its normal along +z. The contact law acts between the two
   level-set particles.

| Parameter | Value |
| --- | --- |
| Gömböc density | 2,400 kg/m³ |
| Gravitational acceleration | (0, 0, −9.81) m/s² |
| Normal stiffness per unit area | 2.4 × 10¹⁰ N/m³ |
| Tangential stiffness per unit area | 7.1 × 10⁹ N/m³ |
| Tangential friction coefficient | 0.1 |
| Coefficient of restitution | 0.7 |
| Time step | 0.00005 s |
| Animation interval | 1,000 steps (0.05 s) |

## Run the tutorial

Follow the [build guide for your platform](../../doc/README.md#build-and-run).
The `gombocDrop` target requires `FUNDEMGAMMA_BUILD_TUTORIALS=ON` and
HDF5 development files. CMake places `Gomboc.obj` beside the executable.
Run the following commands from the build directory.

> [!WARNING]
> Use a dedicated output directory. On first initialization, the solver
> clears its contents except for
> [protected checkpoints](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).
> Keep the input mesh outside this directory.

### Full simulation

| Platform | Command |
| --- | --- |
| Ubuntu, WSL 2 or macOS | `./tutorial/gombocDrop/gombocDrop` |
| Windows | `./tutorial/gombocDrop/gombocDrop.exe` |

The default run advances 2,400,000 steps (120 s) and records 2,401 frames
in `gombocDrop-output/` beside the executable.

### Short simulation

To inspect the initial drop and first impact, specify the mesh, output
directory and step count. On Windows, append `.exe` to the executable name.

~~~sh
./tutorial/gombocDrop/gombocDrop ./tutorial/gombocDrop/Gomboc.obj ./gomboc-drop-short 10000
~~~

This run advances 10,000 steps (0.5 s) and records 11 frames, including
the initial state. Omitting the step count retains the default duration.

## Inspect the results

Open `animation/animation.pvsm` in the output directory to inspect the
motion. Use the full recording to follow the change in orientation after
successive contacts with the floor.

The solver also saves `restart.fstart` in the output directory. To continue
from this state, use [`loadFastStart()` in a C++ case](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).
The `gombocDrop` command-line interface does not accept checkpoint files.
