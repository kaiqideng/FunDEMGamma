# FunDEMGamma

FunDEMGamma is an open-source C++17 library for simulating particle motion,
frictional contact and bond fracture using the discrete element method (DEM).
A single simulation can include both spheres and irregular particles.
For each irregular particle, a signed-distance field represents its geometry.
The zero level set of this field defines the particle surface.

The DEM solver supports CPU, NVIDIA GPU and Hybrid execution. The optional
SPH–DEM solver couples smoothed particle hydrodynamics (SPH) with DEM for
single-phase free-surface flow and two-way fluid–solid interaction.

[Download the FunDEM and FunDEMSPH desktop applications for Windows](https://github.com/kaiqideng/FunDEMSoftware#download-for-windows-x64).

## Getting started

Select the build guide for the target operating system and solver.

| Operating system | DEM | SPH–DEM |
| --- | --- | --- |
| Windows | [Getting started](doc/QuickStart-Windows.md) | [Getting started](doc/DEMSPH-Windows.md) |
| Ubuntu / WSL 2 | [Getting started](doc/QuickStart-Ubuntu-WSL.md) | [Getting started](doc/DEMSPH-Ubuntu-WSL.md) |
| macOS | [Getting started](doc/QuickStart-macOS.md) | [Getting started](doc/DEMSPH-macOS.md) |

> [!WARNING]
> Use a dedicated output directory. In builds with HDF5, the first solver
> initialization clears that directory, including unrelated files. See
> [checkpoint preservation rules](doc/Model-Setup.md#continue-from-a-fast-start-archive).

For a first DEM calculation, install the HDF5 development files before
configuring CMake, then build and run the [sphere rebound tutorial](tutorial/sphereBounce/README.md).
The tutorial creates `sphereBounce-output/` beside the executable.

- **Playback.** In ParaView 6 or later, select **File → Load State**, open
  `sphereBounce-output/animation/animation.pvsm` and select **Play**.
- **Restart.** Use `sphereBounce-output/restart.fstart` to
  [start a calculation from the saved state](doc/Model-Setup.md#continue-from-a-fast-start-archive).

## Execution modes

CMake enables CUDA by default. Set `-DFUNDEMGAMMA_ENABLE_CUDA=OFF` for
a CPU-only build. Select the execution mode in `configure()`. Both DEM
tutorials select one CPU thread, even in a CUDA build.

| DEM mode | Example call | Work distribution |
| --- | --- | --- |
| CPU | `setExecutionCpu(4)` | CPU, with multiple threads when OpenMP is available |
| GPU | `setExecutionGpu(0)` | One NVIDIA GPU |
| Hybrid | `setExecutionHybrid(4, 0)` | GPU for spheres and pairs involving a sphere. CPU for level-set particles and pairs of two level-set particles. |

GPU and Hybrid execution require a build with CUDA Toolkit 12.0 or later.
In these examples, `4` specifies the CPU thread count and `0` selects
the first visible CUDA device.

## Fluid coupling

The coupled solver uses the 3D double-precision operators in
[SPHinXsys](https://github.com/Xiangyu-Hu/SPHinXsys). It supports a single
fluid phase, circular jets, surface tension, fixed and moving walls, and
multiple rigid bodies.

Coupled calculations run on the CPU or one NVIDIA GPU. GPU execution
requires a SYCL build of the specified SPHinXsys revision in addition to
CUDA support in FunDEMGamma. See the [SPH–DEM build guides](#getting-started).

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
