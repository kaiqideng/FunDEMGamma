# FunDEMGamma Tutorial 2 · Gömböc drop and self-righting

This case uses the mesh and release pose from FunDEMSoftware Example 1
(`examples/builtin/gombocSelfRighting.fundem.json`). Follow
[Tutorial 2 in the Ubuntu and WSL quick start](../../doc/QuickStart-Ubuntu-WSL.md#tutorial-2-gömböc-drop) to build
and run it.

| Setting | Value |
| --- | --- |
| Initial center of mass | (0, 0, 0.1) m |
| Initial template rotation | (−87.1886819°, −52.5462996°, −161.4623206°), composed as Z × Y × X |
| Initial linear and angular velocities | Zero |
| Moving-body density | 2,400 kg/m³ |
| Ground | Fixed 1 m square plane at z = 0, normal +z |
| Gravity | (0, 0, −9.81) m/s² |
| Boundary | Free |
| Normal and tangential stiffness per unit area | 2.4 × 10¹⁰ and 7.1 × 10⁹ N/m³ |
| Tangential friction coefficient | 0.1 |
| Contact restitution coefficient | 0.7 |
| Integration | CPU, 0.00005 s × 2,400,000 steps, 120 s |
| Animation interval | 1,000 steps, 0.05 s |

The ceramic and floor materials use a Young's modulus of 1 GPa and a
Poisson ratio of 0.25. The floor has infinite mass. Its positive-z SDF
is sampled at 0.1 m with two padding nodes per side.

The solver reads [Gomboc.obj](Gomboc.obj), the original surface mesh
from Example 1 with 7,890 vertices and 15,776 triangles. The existing
mesh importer samples the signed distance at 0.0023125 m spacing,
computes volume and inertia, and centers the geometry at its computed
center of mass.

Run `./tutorial/gombocDrop/gombocDrop` from the build directory. CMake copies
`Gomboc.obj` beside the executable, which writes to `gombocDrop-output/` in the
same directory and prints the absolute animation path at startup.

To choose an OBJ or output directory, use `gombocDrop OBJ_PATH OUTPUT_DIRECTORY [STEPS]`.
Use a dedicated output folder. The first initialization clears earlier animation
output and preserves the last published `restart.fstart` until the solver
publishes a new checkpoint.
The optional step count changes only the duration. With 10,000 steps the solver
writes 11 animation frames from 0 to 0.5 s, covering the initial drop and impact.
The full 120 s configuration is the default.

In ParaView 6 or later, select **File → Load State** and open
`animation/animation.pvsm` to play the run. The output folder also contains
`restart.fstart` for continuation.
