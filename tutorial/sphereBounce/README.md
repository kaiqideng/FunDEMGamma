# FunDEMGamma Tutorial 1 · Sphere rebound

A sphere falls from rest onto a fixed horizontal plane and rebounds elastically.

## Run the tutorial

Follow the [build guide for your platform](../../doc/README.md#build-and-run).
CMake creates the tutorial target when it finds the HDF5 development files.
The [case](sphereBounce.cpp) uses one CPU thread, even in a CUDA build.

**Keep unrelated files out of the output directory.** On the first
initialization the solver clears it except for
[protected checkpoints](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).

From the build directory, run the command for your platform.

| Platform | Command |
| --- | --- |
| Ubuntu, WSL 2 or macOS | `./tutorial/sphereBounce/sphereBounce` |
| Windows | `./tutorial/sphereBounce/sphereBounce.exe` |

The default output folder is `sphereBounce-output/` beside the executable.
To choose a different location, pass a dedicated folder as the only
argument. The program prints the absolute animation path at startup.

## Inspect the rebound

In ParaView 6 or later, select **File → Load State**, open
`animation/animation.pvsm` in the output folder and press **Play**. Look
for the first impact at about 0.32 s. With no contact damping, the sphere
should rise back close to its release height.

The solver writes **401 frames**, starting at step 0 and continuing every
50 steps (0.005 s) through step 20,000. Keep `geometry.vtkhdf` and the
`frame_step_*.vtkhdf` files beside the scene. The separate
`restart.fstart` file in the output folder lets you
[continue the simulation](../../doc/Model-Setup.md#continue-from-a-fast-start-archive).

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
| Time step and duration | 0.0001 s × 20,000 steps = 2 s |
