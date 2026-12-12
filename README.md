# FunDEMGamma

FunDEMGamma is a C++17 and CUDA computational core for the discrete element
method (DEM). It models spherical and level-set particles, frictional contacts,
and bonded interactions. A model can run on the CPU, on one NVIDIA GPU, or in
Hybrid mode. FunDEMGamma includes periodic contact search and can write
fast-start archives and VTKHDF animation frames when HDF5 is available.

The optional SPH–DEM solver couples a 3D SPHinXsys fluid to level-set
bodies on the CPU.

## User guides

The [documentation index](doc/README.md) groups the guides by task.

- Install and run on [Ubuntu or Windows with WSL 2](doc/QuickStart-Ubuntu-WSL.md), or on [macOS](doc/QuickStart-macOS.md).
- Configure your own DEM model using the [C++ configuration API](doc/Configuration.md).
- Build the optional SPH–DEM coupling on [Ubuntu or WSL 2](doc/DEMSPH-Ubuntu-WSL.md), or on [macOS](doc/DEMSPH-macOS.md).

## Tutorials and validation

- [Tutorial 1. Sphere rebound](tutorial/sphereBounce/README.md)
- [Tutorial 2. Gömböc drop](tutorial/gombocDrop/README.md)
- [Validation. Bonded cantilever](validation/bondCantilever/README.md)
- [Validation. LAMMPS and PFC comparisons](validation/externalComparison/README.md)

## Development

The [design notes](DESIGN.md) describe the solver architecture and code style.

## License

The original FunDEMGamma source code and documentation are licensed under the
[Apache License, Version 2.0](LICENSE).

Third-party components retain their own licenses and attribution notices.

## Copyright

Copyright 2026 Kaiqi Deng. See [COPYRIGHT](COPYRIGHT) for the project notice
and the [Gömböc tutorial](tutorial/gombocDrop/README.md) for the mesh source.
