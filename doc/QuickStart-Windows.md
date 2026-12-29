# FunDEMGamma quick start for native Windows

Open Developer PowerShell for Visual Studio 2022 with the x64 C++ build
tools and Windows SDK installed. Run `cl` and check that the compiler
banner says `x64`.

Install Git, Ninja, [CMake](https://cmake.org/download/) 3.24 or newer,
an x64 HDF5 C development package with the shared library and CMake target
`hdf5-shared`, and [ParaView](https://www.paraview.org/download/) 6 or later.
Standalone DEM needs neither SPHinXsys nor a SYCL compiler. For coupled
models use the [Windows SPH–DEM guide](DEMSPH-Windows.md).

## Prepare the checkout

Run the commands in one PowerShell session. If you already have the
source, start at the repository root and skip the first two commands.
Replace the HDF5 prefix with your installation directory.

~~~powershell
git clone https://github.com/kaiqideng/FunDEMGamma.git
Set-Location FunDEMGamma
$src = (Get-Location).Path
$hdf = 'C:/tools/hdf5'
$env:Path = "$hdf/bin;$env:Path"
~~~

To work in VS Code, run `code .` from the source directory. Keep this
PowerShell session open for the build commands below.

## Choose one build

For a CPU-only build, use these settings.

~~~powershell
$build = Join-Path (Split-Path $src -Parent) 'build-dem-cpu'
cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_CXX_COMPILER=cl "-DCMAKE_PREFIX_PATH=$hdf" `
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF -DFUNDEMGAMMA_BUILD_TUTORIALS=ON
~~~

For CPU, GPU and Hybrid execution, install a compatible NVIDIA driver
and [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12.0 or
newer with NVCC, CUB and libcu++. Use a separate build directory.

~~~powershell
$build = Join-Path (Split-Path $src -Parent) 'build-dem-cuda'
$cuda = $env:CUDA_PATH
cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_CXX_COMPILER=cl "-DCMAKE_PREFIX_PATH=$hdf" `
    "-DCUDAToolkit_ROOT=$cuda" "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc.exe" `
    "-Dlibcudacxx_DIR=$cuda/lib/cmake/libcudacxx" `
    -DFUNDEMGAMMA_ENABLE_CUDA=ON -DFUNDEMGAMMA_BUILD_TUTORIALS=ON
~~~

Both tutorials select CPU execution in `configure()`. To run your own
case on GPU 0, call `setExecutionGpu(0)` in a CUDA build. See the
[model setup guide](Model-Setup.md) for Hybrid execution and callbacks.

## Build and run

Each tutorial writes to its own folder beside the executable. First
initialization clears that folder except for [protected checkpoints](Model-Setup.md#continue-from-a-fast-start-archive).
Keep unrelated files elsewhere.

~~~powershell
cmake --build $build --parallel 4 --target sphereBounce gombocDrop
Set-Location $build
./tutorial/sphereBounce/sphereBounce.exe
~~~

In ParaView choose **File → Load State**, open
`tutorial/sphereBounce/sphereBounce-output/animation/animation.pvsm`
under the build directory and press **Play**. The [sphere rebound](../tutorial/sphereBounce/README.md)
covers two seconds of simulated motion.

For the [Gömböc drop](../tutorial/gombocDrop/README.md), run the following
from the same build directory. The default simulation covers 120 seconds.

~~~powershell
./tutorial/gombocDrop/gombocDrop.exe
~~~

Load `tutorial/gombocDrop/gombocDrop-output/animation/animation.pvsm`
to see the motion of the imported mesh.
