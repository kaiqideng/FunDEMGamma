# FunDEMGamma SPH–DEM on native Windows

This configuration builds a native Windows x64 executable for coupled
SPH–DEM simulations. Both CPU and NVIDIA GPU execution use the same
3D double-precision SPHinXsys library. Select the execution mode at runtime.

For a standalone DEM case, use the [Windows quick start](QuickStart-Windows.md).
GPU execution requires a SYCL toolchain in addition to CUDA. For the
precompiled Windows application, [download FunDEMSPH](https://github.com/kaiqideng/FunDEMSoftware#download-for-windows-x64).

## Prepare the toolchains

Start a **Developer PowerShell for VS 2022** with the x64 host and target.
Run the commands below from the FunDEMGamma source root. If you need a
checkout, follow [Prepare the checkout](QuickStart-Windows.md#prepare-the-checkout). Use CMake 3.24 or
newer with Ninja, Git, the MSVC C++ tools and Windows SDK. Install the
following dependencies for x64.

- NVIDIA driver and CUDA Toolkit with NVCC, C++ headers and driver libraries.
  The Windows builds below have run with CUDA 12.9 and 13.2 on an RTX 5060.
  The CUDA version and GPU compute capability are separate settings.
- Intel LLVM DPC++ with the `clang++.exe` driver, NVIDIA PTX target, SYCL
  runtime and matching Unified Runtime CUDA adapter. The example uses Intel
  LLVM [v7.2.1](https://github.com/intel/llvm/releases/tag/v7.2.1) and oneDPL 2022.12.0 headers.
- Simbody, Eigen3, oneTBB, Boost and spdlog with CMake packages. Use the
  same x64 dynamic-runtime installation for both builds. The example uses
  a vcpkg `x64-windows` prefix and a shared HDF5 SDK with its CMake package.
- The MSVC LLVM OpenMP runtime `libomp140.x86_64.dll` for `/openmp:llvm`.
  Add its directory to `PATH` or turn off OpenMP with
  `-DFUNDEMGAMMA_ENABLE_OPENMP=OFF` in the main build.

Set the paths to your installations. Use a separate directory for each compiler version.

```powershell
$cuda = $env:CUDA_PATH
$dpc = 'C:/tools/dpcpp'
$dpl = 'C:/tools/oneDPL/include'
$deps = 'C:/tools/vcpkg/installed/x64-windows'
$hdf = 'C:/tools/hdf5'
$sph = 'C:/work/SPHinXsys'
$archive = 'C:/work/build/sph-fp64'
$build = 'C:/work/build/fundem-windows'
$env:Path = "$dpc/bin;$cuda/bin;$cuda/bin/x64;$deps/bin;$hdf/bin;$env:Path"
$env:LIB = "$dpc/lib;$cuda/lib/x64;$env:LIB"
$env:INCLUDE = "$cuda/include;$env:INCLUDE"
$env:ONEAPI_DEVICE_SELECTOR = 'cuda:0'
```

If the DPC++ distribution already provides `ur_adapter_cuda.dll`, use it.
Otherwise build the adapter from the **matching** Intel LLVM source release.
The following commands use the `unified-runtime` directory in the
[Intel LLVM v7.2.1 source](https://github.com/intel/llvm/tree/v7.2.1/unified-runtime).
If CUDA is installed in components, provide the NVML development library
with `-DCUDA_nvml_LIBRARY=<path-to-nvml.lib>` and add the directory
containing `nvml.h` to `INCLUDE`.

```powershell
$llvm = 'C:/tools/llvm-7.2.1'
$ur = 'C:/work/build/ur-cuda'
cmake -S "$llvm/unified-runtime" -B $ur -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl "-DCUDAToolkit_ROOT=$cuda" `
    -DUR_BUILD_ADAPTER_CUDA=ON -DUMF_BUILD_SHARED_LIBRARY=OFF `
    -DUR_ENABLE_SANITIZER=OFF -DUR_ENABLE_TRACING=OFF `
    -DUR_BUILD_EXAMPLES=OFF -DUR_BUILD_TESTS=OFF -DUR_BUILD_TOOLS=OFF
cmake --build $ur --target ur_adapter_cuda
$env:UR_ADAPTERS_FORCE_LOAD = "$ur/bin/ur_adapter_cuda.dll"
```

## Build SPHinXsys and FunDEMGamma

Skip the Git commands if you have the pinned revision with its original line
endings. FunDEMGamma verifies the source contents and configures the external
targets from its own build directory.

```powershell
git -c core.autocrlf=false clone https://github.com/Xiangyu-Hu/SPHinXsys.git $sph
git -C $sph -c core.autocrlf=false checkout --detach fe6c7ea38f0163d509cfc03e24d66ce955891aad
```

Choose a numeric CUDA architecture or a list supported by your toolkit.
For example, `75-virtual;120-real` requests DEM PTX for compute capability
7.5 and native DEM kernels for 12.0. The fluid build uses the lowest
requested capability and includes PTX for newer GPUs. A first run on a
newer GPU may take longer as the driver compiles that PTX. For a single
known GPU, use its capability in both commands if the compilers support it.
The minimum must match between the archive and application.
Use a fresh pair of build directories when changing the toolkit or
architecture list. Select the corresponding CUDA adapter at runtime.

```powershell
$arch = '75-virtual;120-real'
$common = @(
    '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    "-DCUDAToolkit_ROOT=$cuda", "-DCMAKE_CUDA_ARCHITECTURES=$arch",
    "-DFUNDEMGAMMA_SPHINXSYS_SOURCE=$sph"
)
cmake -S sph -B $archive @common "-DCMAKE_CXX_COMPILER=$dpc/bin/clang++.exe" `
    "-DCMAKE_PREFIX_PATH=$deps" "-DFUNDEMGAMMA_ONEDPL_INCLUDE_DIR=$dpl" `
    -DCMAKE_UNITY_BUILD=ON -DCMAKE_UNITY_BUILD_BATCH_SIZE=8
cmake --build $archive --target sphinxsys_3d -j 4

cmake -S . -B $build @common -DCMAKE_CXX_COMPILER=cl `
    "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc.exe" "-Dlibcudacxx_DIR=$cuda/lib/cmake/libcudacxx" `
    "-DCMAKE_PREFIX_PATH=$deps;$hdf" -DOpenMP_CXX_FLAGS=/openmp:llvm `
    -DFUNDEMGAMMA_ENABLE_CUDA=ON -DFUNDEMGAMMA_ENABLE_SPH_GPU=ON `
    "-DFUNDEMGAMMA_SPHINXSYS_BUILD_DIR=$archive" `
    -DFUNDEMGAMMA_BUILD_EXAMPLES=ON -DFUNDEMGAMMA_BUILD_TUTORIALS=OFF `
    -DFUNDEMGAMMA_BUILD_VALIDATIONS=OFF
cmake --build $build --target sphWaterImpactSquareColumn -j 4
```

Keep the archive build directory, including its object files, response file,
compile database and CMake cache. The device link needs those objects to
register all SPHinXsys kernels. Link your own executable to
`FunDEMGamma::sphCoupling` to inherit the same registration and dependencies.

## Run the square-column example

Run from a fresh result directory. Leave the DLL paths and adapter selection
in the current shell. The command below runs 2,500 steps (0.05 s). Use `gpu` for GPU 0 or replace it with a thread count
such as `8` for a CPU run in a separate directory.

```powershell
$run = New-Item -ItemType Directory -Path (Join-Path $build 'column-gpu') -ErrorAction Stop
Push-Location $run.FullName
try {
    & "$build/sph/example/sphWaterImpactSquareColumn.exe" 2500 gpu none
} finally {
    Pop-Location
}
```

With HDF5 enabled, the run writes two frames. In ParaView 6 or later, choose
**File → Load State** and open `column-gpu/output/visualization/scene.pvsm`
under the build directory. A shorter run of 320 steps records only the
initial frame. Use a new result folder when repeating the example.
See the [water impact examples](../sph/example/README.md) for the full case.

The example retains 80,376 fluid particles. Use `setExecutionGpu(0)` or
`setExecutionCpu(8)` in your own [SPH–DEM model](SPHDEM-Configuration.md).
On systems with multiple GPUs, set `CUDA_VISIBLE_DEVICES` before launch
to make a single GPU visible to both runtimes. The solver verifies that
the SPHinXsys SYCL queue and the DEM solver use the same CUDA device and
context. For a [coupled restart](SPHDEM-Configuration.md#continue-a-coupled-run),
keep the primary `.fstart` file and its SPH companion file in the same directory.
