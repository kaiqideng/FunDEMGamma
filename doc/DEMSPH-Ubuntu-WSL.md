# FunDEMGamma SPH–DEM on Ubuntu and Windows with WSL 2

`fundem::SPHDEMSolver` couples a single three-dimensional fluid phase to
rigid bodies with level-set geometry. The solver uses double precision.
The solver [coordinates fluid and solid time steps](SPHDEM-Configuration.md#coupling-time-and-wall-loads)
using the estimated acoustic time limit.

Both configurations require the specified SPHinXsys revision. The CPU-only
build requires no CUDA installation. The NVIDIA GPU build supports CPU and
GPU execution with the same SPHinXsys library.

## Build the coupling library

Start in the FunDEMGamma source directory. If you still need to clone it,
follow [Download and open FunDEMGamma](QuickStart-Ubuntu-WSL.md#2-download-and-open-fundemgamma).
Use Bash, CMake 3.24 or later and a C++17 compiler. Install the HDF5
development files for animation and restart support.

If you already have the pinned SPHinXsys source, set `sphinxsys_dir` to its
absolute path and skip the two Git commands. CMake verifies the source files
against the pinned revision.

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
    -DFUNDEMGAMMA_BUILD_EXAMPLES=ON \
    -DFUNDEMGAMMA_SPHINXSYS_SOURCE="$sphinxsys_dir"
cmake --build "$build_dir" --target FunDEMGamma_sphCoupling
```

To run a CPU example in this build, use a fresh result directory.

```bash
cmake --build "$build_dir" --target sphWaterImpactSquareColumn -j2
mkdir "$build_dir/column-cpu-only" &&
    (cd "$build_dir/column-cpu-only" && ../sph/example/sphWaterImpactSquareColumn 2500 4 none)
```

With HDF5, choose **File → Load State** in ParaView 6 or later and open
`column-cpu-only/output/visualization/scene.pvsm` under the build directory.
This run writes frames at 0 and 0.05 s. To repeat it, choose a new run folder.

## Enable NVIDIA GPU execution

Start in the source root and keep `sphinxsys_dir` set to the pinned source
directory. Install the host dependencies above. You can skip the CPU-only build. The additional requirements
are an NVIDIA GPU with FP64 and host, device and shared USM support, CUDA Toolkit
12.0 or newer with NVCC, and a DPC++ toolchain with the CUDA backend. The following example
uses CUDA 13.2, Intel LLVM DPC++ (2026-12-07), oneDPL 2022.12.0, Eigen 5.0.0
and a GeForce RTX 5060. Replace the installation paths and set `arch` to the
numeric CUDA architecture of your GPU or a list such as `75-virtual;120-real`.
DEM retains the entire list. The SPH backend targets the lowest capability
and embeds PTX for newer GPUs. Both builds must use the same minimum
architecture and headers.

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export DPC=/path/to/dpcpp
export PATH="$DPC/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$DPC/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export ONEAPI_DEVICE_SELECTOR=cuda:0
arch=120
archive_dir="$PWD/../.build/FunDEMGamma/sph-fp64-sycl"
build_dir="$PWD/../.build/FunDEMGamma/sph-gpu-release"
common=(
    -G Ninja -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CUDA_ARCHITECTURES="$arch"
    -DFUNDEMGAMMA_SPHINXSYS_SOURCE="$sphinxsys_dir"
    -DEigen3_DIR=/path/to/eigen/share/eigen3/cmake
    -DoneDPL_DIR=/path/to/onedpl/lib/cmake/oneDPL
)

cmake -S sph -B "$archive_dir" "${common[@]}" \
    -DCMAKE_CXX_COMPILER="$DPC/bin/clang++" \
    -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
cmake --build "$archive_dir" --target sphinxsys_3d -j2

cmake -S . -B "$build_dir" "${common[@]}" \
    -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DFUNDEMGAMMA_ENABLE_CUDA=ON \
    -DFUNDEMGAMMA_ENABLE_SPH_GPU=ON \
    -DFUNDEMGAMMA_SPHINXSYS_BUILD_DIR="$archive_dir" \
    -DFUNDEMGAMMA_BUILD_EXAMPLES=ON
cmake --build "$build_dir" --target FunDEMGamma_sphCoupling -j2
```

Keep the archive build directory, including `CMakeCache.txt` and
`compile_commands.json`. FunDEMGamma checks the precision, source, compiler,
device support and target architecture before linking. The archive build
configures the native device sources from outside SPHinXsys. Its source tree
stays unchanged. The separate FunDEMGamma SYCL backend is compiled with
`-O3 -fno-fast-math -ffp-contract=off`. CPU and GPU execution in this build use the same
double-precision SPHinXsys archive.

Select `setExecutionGpu(0)` in `configure()` to run on the device selected
above. Use `setExecutionCpu(threads)` in the same build for CPU execution.
The SPHinXsys SYCL queue and the DEM solver must use the same CUDA device
and context. On systems with multiple GPUs, set `CUDA_VISIBLE_DEVICES`
before launch to make a single GPU visible to both runtimes.

Use the same [jet settings](SPHDEM-Configuration.md#add-a-circular-jet) and
[free-surface tension](SPHDEM-Configuration.md#fluid-properties-and-results)
on CPU and GPU. With HDF5 enabled, a [coupled restart](SPHDEM-Configuration.md#continue-a-coupled-run)
can switch between CPU and GPU execution. Keep the primary `.fstart` file
and its SPH companion file in the same directory.

### Run the fixed square-column example

The example uses 80,376 fluid particles and two fixed walls. Run the first
320 DEM steps in separate directories to preserve both sets of output.
The second argument selects the CPU thread count or GPU 0. The last
argument accepts `none` or `linear` for kernel correction.

```bash
cmake --build "$build_dir" --target sphWaterImpactSquareColumn -j2
mkdir "$build_dir/column-cpu" &&
    (cd "$build_dir/column-cpu" && ../sph/example/sphWaterImpactSquareColumn 320 4 none)
mkdir "$build_dir/column-gpu" &&
    (cd "$build_dir/column-gpu" && ../sph/example/sphWaterImpactSquareColumn 320 gpu none)
```

This short run writes checkpoints and a wall-load history. The animation
interval is 2,500 steps, so only the initial frame is scheduled. For a
two-frame preview, run 2,500 steps in a new folder. Omit the
step count and other arguments for the full 150,000-step CPU example, or
use `150000 gpu none` for the full GPU run.

### Run water impact on three stacked boxes

The flume is fixed. The three free boxes share one level-set geometry.
Each box has its own pose, contact loads and fluid reaction. This example
uses 80,640 water particles and runs 32,000 DEM steps of 50 µs each.
From the GPU build above, run the two cases in separate directories.

```bash
cmake --build "$build_dir" --target sphWaterImpactStackedBoxes -j2
mkdir "$build_dir/boxes-cpu" &&
    (cd "$build_dir/boxes-cpu" && ../sph/example/sphWaterImpactStackedBoxes 32000 8)
mkdir "$build_dir/boxes-gpu" &&
    (cd "$build_dir/boxes-gpu" && ../sph/example/sphWaterImpactStackedBoxes 32000 gpu)
```

Under each run's `output/time_series/`, `box_motion.csv` records the pose,
velocity and latest fluid force every 100 DEM steps. Its box IDs start at 1.
In `wall_loads.csv`, level-set row 0 is the tank and rows 1–3 are the boxes.
Repeated sample times denote a held reaction. The animation includes both
the fluid and rigid bodies every 400 DEM steps.

## Configure and run a coupled model

- [Configure a coupled model](SPHDEM-Configuration.md#configure-a-coupled-model)
- [View coupled results](SPHDEM-Configuration.md#view-coupled-results)
- [Continue a coupled run](SPHDEM-Configuration.md#continue-a-coupled-run)

## Open WSL results in Windows ParaView

Copy the entire `visualization/` directory to a Windows drive. In ParaView,
choose **File → Load State** and open `visualization/scene.pvsm`. To locate
the copied data, choose **Search files under specified directory** and
select the copied `visualization/` directory.
