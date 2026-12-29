# FunDEMGamma quick start for native Windows

Install the Visual Studio 2022 x64 C++ build tools and Windows SDK. Open
Developer PowerShell for Visual Studio 2022, run `cl` and verify that the
compiler identifies the target architecture as `x64`.

Install Git, Ninja, [CMake](https://cmake.org/download/) 3.24 or newer,
an x64 HDF5 C development package with the shared library and CMake target
`hdf5-shared`, and [ParaView](https://www.paraview.org/download/) 6 or later.
Standalone DEM builds do not require SPHinXsys or a SYCL compiler. For
coupled models, follow the [Windows SPH–DEM guide](DEMSPH-Windows.md).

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

Check that the HDF5 package was found before building.

~~~powershell
ninja -C $build -t targets all | Select-String '^(sphereBounce|gombocDrop)(\.exe)?:'
~~~

Both targets should appear. If either is missing, check that `$hdf`
points to the x64 HDF5 installation containing the CMake configuration
and that `$hdf/bin` is on `PATH`. Reconfigure in a fresh build directory.

Each tutorial writes to its own folder beside the executable. First
initialization clears that folder except for [protected checkpoints](Model-Setup.md#continue-from-a-fast-start-archive).
Keep unrelated files elsewhere.

~~~powershell
cmake --build $build --parallel 4 --target sphereBounce gombocDrop
Set-Location $build
./tutorial/sphereBounce/sphereBounce.exe
~~~

In ParaView choose **File → Load State**, open
`tutorial/sphereBounce/sphereBounce-output/visualization/scene.pvsm`
under the build directory and press **Play**. The [sphere rebound](../tutorial/sphereBounce/README.md)
covers two seconds of simulated motion in 401 frames, including step zero.

For the [Gömböc drop](../tutorial/gombocDrop/README.md), run the following
from the same build directory. The default simulation covers 120 seconds.

~~~powershell
./tutorial/gombocDrop/gombocDrop.exe
~~~

Load `tutorial/gombocDrop/gombocDrop-output/visualization/scene.pvsm`
to see the motion of the imported mesh. For a shorter run, use a separate
folder and pass a step count. From the build directory, the following
command runs 0.5 s and writes 11 frames.

~~~powershell
./tutorial/gombocDrop/gombocDrop.exe ./tutorial/gombocDrop/Gomboc.obj ./gomboc-drop-short 10000
~~~

Load `gomboc-drop-short/visualization/scene.pvsm` for the short run.
