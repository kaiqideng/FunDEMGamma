# FunDEMGamma Tutorial 1 · Sphere rebound

A sphere falls from rest onto a fixed horizontal plane and rebounds.
The model uses a linear normal spring with no damping or friction to
illustrate energy transfer during impact.

## Run the tutorial

Follow the [build guide for your platform](../../doc/README.md#build-and-run).
CMake creates the tutorial target when it finds the HDF5 development files.
The [case](sphereBounce.cpp) uses one CPU thread, even in a CUDA build.

> [!WARNING]
> Use a dedicated output directory. On first initialization the solver
> deletes its contents except for
> [protected checkpoints](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).

From the build directory, run the command for your platform.

| Platform | Command |
| --- | --- |
| Ubuntu, WSL 2 or macOS | `./tutorial/sphereBounce/sphereBounce` |
| Windows | `./tutorial/sphereBounce/sphereBounce.exe` |

The default output directory is `sphereBounce-output/` beside the executable.
To choose a different location, pass a dedicated directory as the only
argument. The program prints the absolute animation path at startup.

## Inspect the rebound

In ParaView 6 or later, select **File → Load State**, open
`animation/animation.pvsm` in the output directory and select **Play**. The initial clearance is
0.495 m, so free fall under gravity gives a first impact at approximately
0.318 s. After rebound, the sphere center should return close to its
initial height of 0.5 m.

The solver writes **401 frames**, starting at step 0 and continuing every
50 steps (0.005 s) through step 20,000. Keep `geometry.vtkhdf` and the
`frame_step_*.vtkhdf` files beside the scene. The separate
`restart.fstart` file in the output folder lets you
[continue the simulation](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).

**Interpretation.** For the specified sphere mass and spring stiffness,
a linear spring estimate gives a contact duration of about 7 ms and a
peak overlap of about 7 mm. The overlap exceeds the sphere radius and
represents compression of the numerical spring. This example is unsuitable
for estimating physical deformation or impact stress. The 5 ms frame
interval also limits the resolution of the contact phase during playback.

## Model parameters

| Parameter | Value |
| --- | --- |
| Sphere radius | 0.005 m |
| Sphere density | 2,500 kg/m³ |
| Initial sphere center | (0.25, 0.25, 0.5) m |
| Gravity | (0, 0, −9.81) m/s² |
| Fixed plane | z = 0 |
| Linear normal stiffness | 258.385639 N/m |
| Contact damping and friction | 0 |
| Time step | 0.0001 s |
| Duration | 20,000 steps (2 s) |
| Animation interval | 50 steps (0.005 s) |
