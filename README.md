# FunDEMGamma

FunDEMGamma is an open-source C++17 library for the discrete element
method (DEM). You can model spheres and irregular particles together,
simulate frictional contact and bond fracture, and apply periodic
boundaries. The solver represents irregular shapes with level sets.

## Getting started

Start with the [sphere rebound tutorial](tutorial/sphereBounce/README.md).
Choose a build guide for [Windows](doc/QuickStart-Windows.md),
[Ubuntu or WSL 2](doc/QuickStart-Ubuntu-WSL.md) or
[macOS](doc/QuickStart-macOS.md). The tutorial runs on the CPU and uses
HDF5 to save a ParaView animation and a restart archive.

**Use a dedicated output directory.** With HDF5 enabled, the first
initialization clears the directory, including unrelated files. See
[which checkpoints it preserves](doc/Model-Setup.md#continue-from-a-fast-start-archive).

## Execution modes

- **CPU** — Set `FUNDEMGAMMA_ENABLE_CUDA=OFF` to build without CUDA. OpenMP
  enables multithreading when available.
- **GPU and Hybrid** — Both modes require CUDA Toolkit 12.0 or newer.
  GPU mode runs DEM on one NVIDIA GPU. In Hybrid mode, the GPU handles
  spheres and contacts involving spheres. The CPU handles level-set
  particle motion and contacts between level-set particles.

## Fluid coupling

The optional solver couples smoothed particle hydrodynamics (SPH) with
DEM using double-precision 3D operators from SPHinXsys. It supports fluid
flow with fixed or moving walls, two-way coupling with multiple rigid
bodies, circular jets, free-surface tension in a single liquid and coupled
restarts. Run on the CPU or use an NVIDIA GPU on
[native Windows](doc/DEMSPH-Windows.md) or
[Ubuntu or WSL 2](doc/DEMSPH-Ubuntu-WSL.md#enable-nvidia-gpu-execution).

## Documentation

- [Build and run](doc/README.md#build-and-run) on native Windows, Ubuntu,
  Windows with WSL 2, or macOS.
- [Configure a C++ model](doc/README.md#configure-a-model) for DEM or SPH–DEM.
- [Follow a tutorial or reproduce a validation case](doc/README.md#tutorials-and-validation).
- [Explore the solver architecture](DESIGN.md) for data layout, execution
  backends and code conventions.

## License

The original FunDEMGamma source code and documentation are licensed under the
[Apache License, Version 2.0](LICENSE).

Third-party components retain their own licenses and attribution notices.

## Copyright

Copyright 2026 Kaiqi Deng. See [COPYRIGHT](COPYRIGHT) for the project notice
and the [Gömböc tutorial](tutorial/gombocDrop/README.md) for the mesh source.
