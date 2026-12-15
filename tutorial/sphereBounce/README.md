# FunDEMGamma Tutorial 1 · Sphere rebound

A sphere falls from rest onto a fixed horizontal plane and rebounds elastically.

Follow [Tutorial 1 in the Ubuntu and WSL quick start](../../doc/QuickStart-Ubuntu-WSL.md#tutorial-1-sphere-rebound)
to build and run it.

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

After building with HDF5, run `./tutorial/sphereBounce/sphereBounce` from the
build directory. The default output folder is `sphereBounce-output/` beside the
executable. To select a different folder, pass it as the only argument. Use a
dedicated output folder. The first initialization clears earlier animation
output and preserves the last published `restart.fstart` until the solver
publishes a new checkpoint. The executable prints the absolute animation
path at startup.

The `DEMSolver` writes a frame every 50 steps (0.005 s), from step 0 through step 20,000. The `animation` directory contains `geometry.vtkhdf` and the `frame_step_*.vtkhdf` sequence.

In ParaView 6 or later, select **File → Load State** and open
`animation/animation.pvsm` to play the run. The output folder also contains
`restart.fstart` for continuation.
