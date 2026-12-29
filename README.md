# FunDEMGamma

FunDEMGamma is an open-source C++17 library for the discrete element method
(DEM). Model spheres and irregular particles in the same simulation, calculate
contact forces, simulate bond fracture, and track particle motion. Irregular particles
use level sets. The optional SPH–DEM solver adds fluid flow and two-way coupling
between a fluid and moving solids.

Looking for the Windows applications? [Download FunDEM or FunDEMSPH](https://github.com/kaiqideng/FunDEMSoftware#download-for-windows-x64).
The instructions below are for building the library and writing C++ simulations.

## Getting started

Choose your platform and build the [sphere rebound tutorial](tutorial/sphereBounce/README.md)
first. A CPU-only build needs no CUDA installation. For this tutorial, install
the HDF5 development files before configuring CMake and use ParaView 6 or later
to play the animation.

| Platform | DEM | Fluid flow and SPH–DEM |
| --- | --- | --- |
| Windows x64 | [CPU or CUDA](doc/QuickStart-Windows.md) | [CPU and NVIDIA GPU](doc/DEMSPH-Windows.md) |
| Ubuntu or WSL 2 | [CPU or CUDA](doc/QuickStart-Ubuntu-WSL.md) | [CPU or NVIDIA GPU](doc/DEMSPH-Ubuntu-WSL.md) |
| macOS | [CPU](doc/QuickStart-macOS.md) | [CPU](doc/DEMSPH-macOS.md) |

After the run, open `sphereBounce-output/animation/animation.pvsm` beside
the tutorial executable with **File → Load State** in ParaView. Press **Play**.
The sphere falls onto a plane and rebounds. The run also saves
`sphereBounce-output/restart.fstart` for continuation.

> **Use a dedicated output folder.** With HDF5 enabled, the solver clears
> this folder on first initialization, including unrelated files. See
> [which checkpoints it preserves](doc/Model-Setup.md#continue-from-a-fast-start-archive).

## Execution modes

CMake enables CUDA by default. Set `-DFUNDEMGAMMA_ENABLE_CUDA=OFF` for
a CPU-only build. Choose the execution mode in your case's `configure()`
method. Both DEM tutorials select one CPU thread, even in a CUDA build.

| DEM mode | Example call | Where the work runs |
| --- | --- | --- |
| CPU | `setExecutionCpu(4)` | CPU, with multiple threads when OpenMP is available |
| GPU | `setExecutionGpu(0)` | One NVIDIA GPU |
| Hybrid | `setExecutionHybrid(4, 0)` | GPU for spheres and pairs involving a sphere. CPU for level-set particles and pairs of two level-set particles. |

GPU and Hybrid builds require CUDA Toolkit 12.0 or later. The examples above
request four CPU threads or select GPU 0 where applicable.

## Fluid coupling

FunDEMGamma uses double-precision 3D operators from
[SPHinXsys](https://github.com/Xiangyu-Hu/SPHinXsys) for one liquid.
Model fixed and moving walls, multiple rigid bodies, circular jets and
free-surface tension. Choose CPU or GPU execution for the coupled solver.
GPU coupling requires a separate SYCL build of the pinned SPHinXsys revision.
Follow the SPH–DEM guide for your platform above.

## Documentation

- [Write a C++ case](doc/Model-Setup.md) and link it to the library.
- [Configure DEM](doc/Configuration.md) or [SPH–DEM](doc/SPHDEM-Configuration.md).
- [Import an irregular particle from an OBJ mesh](tutorial/gombocDrop/README.md).
- [Reproduce numerical comparisons](validation/README.md) and interpret the results.
- [Explore the solver design](DESIGN.md) or browse the [documentation index](doc/README.md).

## License

The original FunDEMGamma source code and documentation are licensed under the
[Apache License, Version 2.0](LICENSE).

Third-party components retain their own licenses and attribution notices.

## Copyright

Copyright 2026 Kaiqi Deng. See [COPYRIGHT](COPYRIGHT) for the project notice
and the [Gömböc tutorial](tutorial/gombocDrop/README.md) for the mesh source.
