# FunDEMGamma documentation

[Repository overview](../README.md) · [Model setup](Model-Setup.md) · [Tutorials and validation](#tutorials-and-validation)

FunDEMGamma is a C++ library. For the Windows desktop applications,
see [FunDEM and FunDEMSPH](https://github.com/kaiqideng/FunDEMSoftware#download-for-windows-x64).

## Build and run

| Platform | DEM | SPH–DEM |
| --- | --- | --- |
| Native Windows x64 | [CPU and CUDA builds](QuickStart-Windows.md) | [CPU and NVIDIA GPU builds](DEMSPH-Windows.md) |
| Ubuntu or Windows with WSL 2 | [CPU and CUDA builds](QuickStart-Ubuntu-WSL.md) | [Build with SPHinXsys](DEMSPH-Ubuntu-WSL.md) |
| macOS | [CPU builds](QuickStart-macOS.md) | [Build with SPHinXsys](DEMSPH-macOS.md) |

- **First DEM run.** Choose the DEM guide for your platform. Install HDF5
  before configuring CMake to make the tutorial targets available. Both
  tutorials use one CPU thread, even in a CUDA build.
- **Fluid simulations.** Choose the SPH–DEM guide for the required SPHinXsys
  revision and additional build steps. Enabling CUDA for DEM alone leaves
  the fluid solver on the CPU.
- **Playback or restart.** Load `animation.pvsm` (DEM) or `coupling.pvsm`
  (SPH–DEM) in ParaView 6 or later. To continue a calculation, use
  [the solver checkpoint](Model-Setup.md#continue-from-a-fast-start-archive).
  For a [coupled restart](SPHDEM-Configuration.md#continue-a-coupled-run),
  keep the matching fluid file with the main checkpoint.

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
- [Water impact examples](../sph/example/README.md) cover a fixed column and
  three moving boxes.
- [Validation cases](../validation/README.md) explain how to reproduce DEM
  and SPH–DEM comparisons and interpret their results.

## Development

- [Solver design](../DESIGN.md) indexes numerical models, data storage,
  backend execution, and file formats.
- [Code style](design/Code-Style.md) defines naming, declarations, formatting,
  and source comments.
