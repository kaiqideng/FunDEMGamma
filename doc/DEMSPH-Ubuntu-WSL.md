# FunDEMGamma SPH–DEM on Ubuntu and Windows with WSL 2

`fundem::SPHDEMSolver` couples one 3D SPHinXsys fluid body in double
precision to DEM LevelSet bodies on the CPU. It uses the existing DEM time
step and integrates the fluid with SPHinXsys acoustic substeps.

## Build the coupling library

Run these commands on Ubuntu or WSL from the FunDEMGamma source root. Use
CMake 3.24 or newer and a C++17 compiler. Install HDF5 for result files.

```bash
sudo apt update
sudo apt install build-essential git cmake ninja-build libhdf5-dev \
    libsimbody-dev libeigen3-dev libtbb-dev libboost-dev libspdlog-dev

sphinxsys_dir="$PWD/../SPHinXsys"
git clone https://github.com/Xiangyu-Hu/SPHinXsys.git "$sphinxsys_dir"
git -C "$sphinxsys_dir" checkout --detach fe6c7ea38f0163d509cfc03e24d66ce955891aad

build_dir="$PWD/../.build/FunDEMGamma/sph-cpu-release"
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DFUNDEMGAMMA_BUILD_EXAMPLES=OFF \
    -DFUNDEMGAMMA_SPHINXSYS_SOURCE="$sphinxsys_dir"
cmake --build "$build_dir" --target FunDEMGamma_sphCoupling
```

If you already have the pinned SPHinXsys source, set `sphinxsys_dir` to its
absolute path and skip the two Git commands. The FunDEMGamma build checks the
source content against the pinned revision.

## Configure and run a coupled model

- [Configure a coupled model](SPHDEM-Configuration.md#configure-a-coupled-model)
- [View coupled results](SPHDEM-Configuration.md#view-coupled-results)
- [Continue a coupled run](SPHDEM-Configuration.md#continue-a-coupled-run)

## Open WSL results in Windows ParaView

Keep the entire `animation/` directory together on a Windows drive. In
ParaView, open `coupling.pvsm` with **File → Load State**. If you copied
the files from WSL, choose **Search files under specified directory**
and select the copied `animation/` directory.
