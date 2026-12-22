# FunDEMGamma

FunDEMGamma is a C++17 computational core for the discrete element method
(DEM). It models spherical and level-set particles, frictional contacts, and
bonded interactions. A CPU-only build (`FUNDEMGAMMA_ENABLE_CUDA=OFF`) needs
no CUDA installation. Single-GPU and Hybrid execution require CUDA Toolkit
12.0 or newer. FunDEMGamma supports periodic contact search. HDF5 enables
fast-start archives and VTKHDF animation frames.

The optional SPH–DEM solver uses double-precision 3D SPHinXsys operators
on the CPU or an NVIDIA GPU. GPU builds are available for
[native Windows](doc/DEMSPH-Windows.md) and
[Ubuntu or WSL 2](doc/DEMSPH-Ubuntu-WSL.md#enable-nvidia-gpu-execution).
It supports pure fluid, fixed walls, prescribed motion and two-way coupling
with multiple free level-set bodies. Both modes support finite circular
jets, single-liquid free-surface tension and coupled restart files.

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
