# FunDEMGamma Tutorial 1 · Sphere rebound

A sphere falls from rest onto a fixed horizontal plane and rebounds elastically. The setup follows [MercuryDPM Tutorial 3](https://tiplath.github.io/docs.mercurydpm.github.io/de/dbe/Tcodes.html#T3code).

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
executable. To select a different folder, pass it as the only argument. The
executable prints the absolute animation path at startup.

The `DEMSolver` writes a frame every 50 steps (0.005 s), from step 0 through step 20,000. The `animation` directory contains `geometry.vtkhdf` and the `frame_step_*.vtkhdf` sequence.

Open `animation.pvsm` with **File → Load State** in ParaView 6.1 to play the full geometry.
