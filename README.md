# FunDEMGamma

FunDEMGamma is a C++17 and CUDA computational core for the discrete element
method (DEM). It models spherical and level-set particles, frictional contacts,
and bonded interactions. A model can run on the CPU, on one NVIDIA GPU, or in
Hybrid mode. FunDEMGamma includes periodic contact search and can write
fast-start archives and VTKHDF animation frames when HDF5 is available.

The optional SPH–DEM solver couples a 3D SPHinXsys fluid to LevelSet bodies on
the CPU.

## User guides

| Guide | What it covers |
| --- | --- |
| [DEM on Ubuntu and Windows WSL](doc/DEM.md) | Installation, CPU and CUDA builds, tutorials, and custom C++ cases |
| [macOS](doc/macOS.md) | Apple Silicon and Intel setup, CPU builds, DEM and SPH–DEM examples, and ParaView |
| [SPH–DEM quick start](doc/SPH-DEM.md) | SPHinXsys setup, LevelSet wall coupling, and fluid and rigid output |
| [Configuration API](doc/Configuration.md) | Solver functions, model classes, setters, getters, and registration order |

## Cases and development

- [Sphere rebound](tutorial/sphereBounce/README.md) and
  [Gömböc drop](tutorial/gombocDrop/README.md)
- [Water impact on a square column](sph/example/README.md)
- [Bonded cantilever](validation/bondCantilever/README.md) and
  [LAMMPS and PFC comparisons](validation/externalComparison/README.md)
- [Solver design and code style](DESIGN.md)

## Copyright

Copyright 2026 Kaiqi Deng. See [COPYRIGHT](COPYRIGHT) for the project notice
and the [Gömböc tutorial](tutorial/gombocDrop/README.md) for the mesh source.
