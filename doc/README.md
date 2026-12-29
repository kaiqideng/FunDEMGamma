# FunDEMGamma documentation

[Repository overview](../README.md)

## Build and run

| Platform | DEM | SPH–DEM |
| --- | --- | --- |
| Native Windows x64 | [CPU and CUDA builds](QuickStart-Windows.md) | [CPU and NVIDIA GPU builds](DEMSPH-Windows.md) |
| Ubuntu or Windows with WSL 2 | [CPU and CUDA builds](QuickStart-Ubuntu-WSL.md) | [Build with SPHinXsys](DEMSPH-Ubuntu-WSL.md) |
| macOS | [CPU builds](QuickStart-macOS.md) | [Build with SPHinXsys](DEMSPH-macOS.md) |

Start with the DEM guide for your platform to simulate a sphere bouncing
on a plane. Both DEM tutorials use one CPU thread, even in a CUDA build.
For fluid simulations, follow the SPH–DEM guide. It includes the required
SPHinXsys revision and additional build steps.

## Configure a model

- [Set up a C++ case](Model-Setup.md) to configure a solver, register objects,
  add callbacks, and continue from a fast-start archive.
- [DEM configuration reference](Configuration.md) for the solver API,
  materials, geometry, particles, bonds, and animation fields.
- [SPH–DEM configuration reference](SPHDEM-Configuration.md) for fluids,
  wall coupling, circular jets, outputs, and continuation.

## Tutorials and validation

- [Sphere rebound](../tutorial/sphereBounce/README.md) introduces contact
  between a sphere and a fixed wall.
- [Gömböc drop](../tutorial/gombocDrop/README.md) covers mesh import and
  level-set motion.
- [Validation cases](../validation/README.md) explain how to reproduce DEM
  and SPH–DEM comparisons and interpret their results.

## Development

- [Solver design](../DESIGN.md) indexes numerical models, data storage,
  backend execution, and file formats.
- [Code style](design/Code-Style.md) defines naming, declarations, formatting,
  and source comments.
