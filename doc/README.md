# FunDEMGamma documentation

## Install and run

- [Ubuntu and Windows with WSL 2](QuickStart-Ubuntu-WSL.md) covers CPU and CUDA builds, VS Code setup, and running the first DEM tutorials.
- [macOS](QuickStart-macOS.md) covers CPU builds on Apple Silicon and Intel, optional OpenMP, and viewing results in ParaView.

## Configure a DEM model

- [Configuration API](Configuration.md) covers particles, geometry, materials, contacts, bonds, solver settings, outputs, and fast-start archives.

## Couple SPH and DEM

- [Ubuntu and Windows with WSL 2](DEMSPH-Ubuntu-WSL.md) covers Linux dependencies and building the coupling library.
- [macOS](DEMSPH-macOS.md) covers Homebrew dependencies, Simbody, and building the coupling library.
- [Coupled model configuration](Configuration.md#sph-and-dem-coupling) covers fluid and walls, simulation results, and continuation.

## Tutorials and public validation

- [Tutorial 1. Sphere rebound](../tutorial/sphereBounce/README.md)
- [Tutorial 2. Gömböc drop](../tutorial/gombocDrop/README.md)
- [Bonded cantilever](../validation/bondCantilever/README.md)
- [LAMMPS and PFC comparisons](../validation/externalComparison/README.md)

## Design and performance

- [Design notes](../DESIGN.md) cover solver architecture and code style.
- [Performance notes](Performance.md) record the development benchmark for sphere-pair candidate caching.
