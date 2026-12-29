# FunDEMGamma quick start for macOS

FunDEMGamma supports CPU execution on Apple silicon and Intel-based Macs.
The tutorial build requires the Xcode Command Line Tools and HDF5. Enable
OpenMP for multithreaded CPU execution. GPU and Hybrid modes require CUDA
and are unavailable on macOS.

## 1. Install the build tools

If the Xcode Command Line Tools are missing, run `xcode-select --install`
and wait for installation to finish. Install Homebrew and follow its shell
setup instructions so `brew` is available in Terminal.
[Homebrew installation](https://docs.brew.sh/Installation)

```bash
brew install cmake ninja hdf5
```

Use CMake 3.24 or newer. Run `uname -m` to check the shell architecture.
Use an `arm64` shell and Homebrew on Apple Silicon, or `x86_64` on Intel.
Homebrew typically uses `/opt/homebrew` on Apple Silicon and `/usr/local` on
Intel. The commands below obtain the actual paths with `brew --prefix`.
Check Homebrew's platform requirements for package availability on Intel Macs.
[Homebrew platform requirements](https://docs.brew.sh/Installation#macos-requirements)

## 2. Build DEM and run the sphere rebound tutorial

Clone the [FunDEMGamma repository](https://github.com/kaiqideng/FunDEMGamma)
and open its source directory in Terminal.

```bash
git clone https://github.com/kaiqideng/FunDEMGamma.git
cd FunDEMGamma
```

Configure and build the sphere rebound tutorial. HDF5 enables the tutorial
target, animation, and the `checkpoint/restart.fstart` archive. This build uses one
CPU thread. Keep unrelated files out of the tutorial's output directory.
The first initialization [clears the directory except for protected checkpoints](Model-Setup.md#continue-from-a-fast-start-archive).

```bash
gamma_dir="$PWD"
build_root="$gamma_dir/../.build/FunDEMGamma"
hdf5_dir="$(brew --prefix hdf5)"
dem_build="$build_root/macos-dem"

cmake -S "$gamma_dir" -B "$dem_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DFUNDEMGAMMA_ENABLE_OPENMP=OFF \
    -DFUNDEMGAMMA_BUILD_TUTORIALS=ON \
    -DFUNDEMGAMMA_HDF5_INCLUDE_DIR="$hdf5_dir/include" \
    -DFUNDEMGAMMA_HDF5_LIBRARY="$hdf5_dir/lib/libhdf5.dylib"
cmake --build "$dem_build" --target sphereBounce

cd "$dem_build"
./tutorial/sphereBounce/sphereBounce
```

The tutorial writes its results under
`$dem_build/tutorial/sphereBounce/sphereBounce-output/`. Its ParaView scene
is `visualization/scene.pvsm` within that directory. Expect 401 frames,
including step zero, plus `checkpoint/restart.fstart`.
See [sphere rebound settings](../tutorial/sphereBounce/README.md).

If Ninja reports an unknown `sphereBounce` target, check that
`$hdf5_dir/include/hdf5.h` and `$hdf5_dir/lib/libhdf5.dylib` exist and
rerun CMake from the source directory. The library can configure without
HDF5, but the tutorials require it.

## 3. Enable multithreaded CPU execution (optional)

Install Homebrew's LLVM OpenMP runtime and configure a separate build directory
with Apple Clang. Run these commands in the same terminal as the tutorial build.
[Homebrew LLVM OpenMP runtime](https://formulae.brew.sh/formula/libomp) ·
[CMake FindOpenMP](https://cmake.org/cmake/help/latest/module/FindOpenMP.html)

```bash
brew install libomp
omp_dir="$(brew --prefix libomp)"
parallel_build="$build_root/macos-dem-openmp"

cmake -S "$gamma_dir" -B "$parallel_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DFUNDEMGAMMA_ENABLE_OPENMP=ON \
    -DOpenMP_CXX_FLAGS="-Xclang -fopenmp" \
    -DOpenMP_CXX_INCLUDE_DIR="$omp_dir/include" \
    -DOpenMP_CXX_LIB_NAMES=omp \
    -DOpenMP_omp_LIBRARY="$omp_dir/lib/libomp.dylib" \
    -DFUNDEMGAMMA_BUILD_TUTORIALS=ON \
    -DFUNDEMGAMMA_HDF5_INCLUDE_DIR="$hdf5_dir/include" \
    -DFUNDEMGAMMA_HDF5_LIBRARY="$hdf5_dir/lib/libhdf5.dylib"
cmake --build "$parallel_build" --parallel --target sphereBounce gombocDrop
```

In your case's `configure()` method, call `setExecutionCpu(n)` with your desired
positive thread count. Both DEM tutorials select one thread with
`setExecutionCpu(1)`. Edit that call and rebuild the tutorial target to use
more threads. See the [DEM model setup guide](Model-Setup.md) for a custom case.

## 4. View the results

Install ParaView 6 or later for your Mac's architecture. In ParaView, choose
**File → Load State**. For both DEM and SPH–DEM, open
`visualization/scene.pvsm` in the output directory and press **Play**.
[ParaView downloads](https://www.paraview.org/download/)

If you move results, move the entire `visualization/` directory together.
In the load-state dialog, choose **Search files under specified directory**
and select the relocated `visualization/` directory so ParaView can resolve the
frame series and geometry library.
[ParaView state files](https://docs.paraview.org/en/latest/UsersGuide/savingResults.html)

For coupled simulations, follow the [SPH–DEM guide for macOS](DEMSPH-macOS.md).
