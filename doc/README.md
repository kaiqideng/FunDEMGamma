# FunDEMGamma documentation

[Repository overview](../README.md) · [Model setup](Model-Setup.md) · [Tutorials and validation](#tutorials-and-validation)

These guides describe how to build FunDEMGamma and configure C++ simulations.
For the Windows desktop applications, see [FunDEM and FunDEMSPH](https://github.com/kaiqideng/FunDEMSoftware#download-for-windows-x64).

## Build and run

| Operating system | DEM | SPH–DEM |
| --- | --- | --- |
| Windows | [Getting started](QuickStart-Windows.md) | [Getting started](DEMSPH-Windows.md) |
| Ubuntu / WSL 2 | [Getting started](QuickStart-Ubuntu-WSL.md) | [Getting started](DEMSPH-Ubuntu-WSL.md) |
| macOS | [Getting started](QuickStart-macOS.md) | [Getting started](DEMSPH-macOS.md) |

- **DEM tutorials.** Install the HDF5 development files before configuring
  CMake to enable the tutorial targets. Both tutorials use one CPU thread,
  even in a CUDA build.
- **SPH–DEM builds.** Use the SPHinXsys revision specified in the platform
  guide. GPU execution requires a SYCL-enabled SPHinXsys build. Enabling
  CUDA for DEM alone does not enable GPU execution for the fluid solver.
- **Playback or restart.** For both DEM and SPH–DEM, load
  `visualization/scene.pvsm` in ParaView 6 or later. To continue a calculation,
  use [`checkpoint/restart.fstart`](Model-Setup.md#continue-from-a-fast-start-archive).
  For a [coupled restart](SPHDEM-Configuration.md#continue-a-coupled-run),
  keep the matching fluid file with the main checkpoint.

## Configure a model

- [Set up a C++ case](Model-Setup.md) to configure a solver, register objects,
  define callbacks and restart from an `.fstart` checkpoint.
- [DEM configuration reference](Configuration.md) for the solver API,
  materials, geometry, particles, bonds, and animation fields.
- [SPH–DEM configuration reference](SPHDEM-Configuration.md) for fluids,
  wall coupling, circular jets, outputs, and continuation.

## Tutorials and validation

- [Sphere rebound](../tutorial/sphereBounce/README.md) introduces contact
  between a sphere and a fixed wall.
- [Gömböc drop](../tutorial/gombocDrop/README.md) covers mesh import and
  rigid-body motion of an irregular particle represented by a level set.
- [Water impact examples](../sph/example/README.md) cover a fixed column and
  three moving boxes.
- [Validation cases](../validation/README.md) explain how to reproduce DEM
  and SPH–DEM comparisons and interpret their results.

## Development

- [Solver design](../DESIGN.md) describes the numerical models, storage
  layout, execution backends and file formats.
- [Code style](design/Code-Style.md) defines naming, declarations, formatting,
  and source comments.
