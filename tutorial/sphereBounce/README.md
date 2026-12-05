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

Run `sphereBounce OUTPUT_DIRECTORY` after building the target with HDF5 output.
The project README example saves files to `$build_dir/sphereBounce-run1/animation/`.
The executable prints the absolute path at startup.

The Solver writes a frame every 50 steps (0.005 s), from step 0 through step 20,000. The `animation` directory contains `geometry.vtkhdf` and the `frame_step_*.vtkhdf` sequence.

Open `animation.pvsm` with **File → Load State** in ParaView 6.1 to play the full geometry.
