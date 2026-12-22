# FunDEMGamma documentation

[Repository overview](../README.md)

## Build and run

| Platform | DEM | SPH–DEM |
| --- | --- | --- |
| Ubuntu or Windows with WSL 2 | [CPU and CUDA builds](QuickStart-Ubuntu-WSL.md) | [Build with SPHinXsys](DEMSPH-Ubuntu-WSL.md) |
| macOS | [CPU builds](QuickStart-macOS.md) | [Build with SPHinXsys](DEMSPH-macOS.md) |

The SPH–DEM guides cover CPU execution on both platforms and optional
[NVIDIA GPU execution](DEMSPH-Ubuntu-WSL.md#enable-nvidia-gpu-execution)
on Ubuntu and WSL 2. The DEM guides include instructions for running tutorials
and viewing results.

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
