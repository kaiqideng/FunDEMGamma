# FunDEMGamma Tutorial 2 · Gömböc drop and self-righting

The Gömböc falls onto a fixed horizontal plane and rocks toward its stable
equilibrium orientation. Separate signed-distance fields represent the
geometry of the moving Gömböc and the fixed plane. The [tutorial](gombocDrop.cpp)
runs on one CPU thread.

## Run the tutorial

Follow the [build guide for your platform](../../doc/README.md#build-and-run).
CMake creates the target when it finds the HDF5 development files and copies
[`Gomboc.obj`](Gomboc.obj) beside the executable.

> [!WARNING]
> Use a dedicated output directory. On first initialization the solver
> deletes its contents except for
> [protected checkpoints](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).
> Store the input mesh outside this directory.

To inspect the initial drop and first impact, run 10,000 steps from the
build directory. This configuration records 11 frames over 0.5 s in
`gomboc-preview/`.

~~~sh
./tutorial/gombocDrop/gombocDrop ./tutorial/gombocDrop/Gomboc.obj gomboc-preview 10000
~~~

On Windows, append `.exe` to the executable name. For a different mesh
or duration, use `gombocDrop OBJ_PATH OUTPUT_DIRECTORY [STEPS]`. Supply
both paths together. `STEPS` must be a positive integer.

For the full simulation, run the executable without arguments. The default
case simulates 120 s and writes 2,401 frames to `gombocDrop-output/` beside
the executable.

| Platform | Command |
| --- | --- |
| Ubuntu, WSL 2 or macOS | `./tutorial/gombocDrop/gombocDrop` |
| Windows | `./tutorial/gombocDrop/gombocDrop.exe` |

The program prints the absolute animation path at startup. In ParaView 6
or later, choose **File → Load State**, open `animation/animation.pvsm`
in the output folder and press **Play**. The separate `restart.fstart`
file lets you [continue the simulation](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).

## Model parameters

| Parameter | Value |
| --- | --- |
| Initial center of mass | (0, 0, 0.1) m |
| Initial mesh rotation | (−87.1886819°, −52.5462996°, −161.4623206°), composed as Z × Y × X |
| Initial linear and angular velocities | Zero |
| Moving-body density | 2,400 kg/m³ |
| Ground | Fixed 1 m square plane at z = 0, normal +z |
| Gravity | (0, 0, −9.81) m/s² |
| Search domain | Nonperiodic on all axes |
| Normal stiffness per unit area | 2.4 × 10¹⁰ N/m³ |
| Tangential stiffness per unit area | 7.1 × 10⁹ N/m³ |
| Tangential friction coefficient | 0.1 |
| Coefficient of restitution | 0.7 |
| Time step | 0.00005 s |
| Duration | 2,400,000 steps (120 s) |
| Animation interval | 1,000 steps (0.05 s) |

The ceramic and floor materials use a Young's modulus of 1 GPa and a
Poisson's ratio of 0.25. The solver treats the floor as a body of infinite mass. Its signed-distance field
is positive above the plane and sampled at 0.1 m spacing with two padding
nodes per side.

## Mesh source

The [surface mesh](Gomboc.obj) and release orientation come from the original
Gömböc self-righting example in FunDEMSoftware (Example 1,
`gombocSelfRighting.fundem.json`).
The mesh has 7,890 vertices and 15,776 triangles. The importer samples
the signed distance at 0.0023125 m spacing,
computes volume and inertia, and centers the geometry at its computed
center of mass.
