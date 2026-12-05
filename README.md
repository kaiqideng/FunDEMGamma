# FunDEMGamma

FunDEMGamma is a C++17 and CUDA computational core for the discrete element
method (DEM). It models spherical and level-set particles, frictional contacts,
and bonded interactions. A model can run on the CPU, on one NVIDIA GPU, or in
Hybrid mode. FunDEMGamma includes periodic contact search and can write
numerical State snapshots and VTKHDF animation frames when HDF5 is available.

The quickest way to try FunDEMGamma is to build the core and run the
[sphere rebound case](validation/sphereBounce/README.md). The same source
build provides the CMake target used by your own C++ simulation.

## 1. Set up the environment

The commands below use Ubuntu Linux or Ubuntu on WSL 2. On Windows, install
Ubuntu from PowerShell if you do not already have a WSL distribution. See the
[Microsoft WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install).

~~~powershell
wsl --install -d Ubuntu
~~~

Open an Ubuntu shell and install the build tools and plotting dependencies.

~~~bash
sudo apt update
sudo apt install -y build-essential git cmake ninja-build libhdf5-dev gnuplot-nox
~~~

| Dependency | Purpose |
| --- | --- |
| CMake 3.24 or newer and a C++17 compiler | Configure and compile FunDEMGamma |
| NVIDIA CUDA Toolkit with `nvcc` and CCCL/libcu++ | Build the GPU and Hybrid backends in the default configuration |
| NVIDIA GPU with a compatible driver | Execute GPU and Hybrid simulations and GPU tests |
| OpenMP | Use multiple CPU threads when CMake detects support |
| HDF5 development headers and library | Enable State and animation output, output tests, and the two HDF5 validation cases |
| Gnuplot | Generate figures from the validation CSV files |

For a CPU-only build, continue to the next section after installing the Ubuntu
packages. The CPU-only configuration builds with a C++ compiler and uses the
standard library for shared fixed-size arrays.

For a GPU or Hybrid build, install the complete CUDA Toolkit using NVIDIA's
[CUDA Toolkit download selector](https://developer.nvidia.com/cuda-downloads)
and [Linux installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
Choose a toolkit compatible with your host compiler and GPU. For WSL 2, install
the NVIDIA driver on Windows and the toolkit inside Ubuntu. Follow the
[NVIDIA WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

Verify the common tools.

~~~bash
git --version
cmake --version
g++ --version
ninja --version
~~~

For a GPU or Hybrid build, verify the toolchain and device visibility. Adjust
the CUDA path if you installed the toolkit in a different location.

~~~bash
export PATH="/usr/local/cuda/bin:$PATH"
nvcc --version
nvidia-smi
~~~

## 2. Download FunDEMGamma

Clone the main branch from the
[FunDEMGamma repository](https://github.com/kaiqideng/FunDEMGamma).
The repository is currently private. Sign in with a GitHub account that has
access to clone it or use **Code → Download ZIP** on the repository page.

~~~bash
mkdir -p ~/workplace
cd ~/workplace
git clone https://github.com/kaiqideng/FunDEMGamma.git
cd FunDEMGamma
~~~

Run the remaining shell commands from the FunDEMGamma source root. If you
downloaded a ZIP, extract it and use the extracted directory as the source root.

## 3. Configure and build

Choose one configuration and keep using its `build_dir` in the following
sections. The examples use sibling build directories.

### CPU-only

~~~bash
build_dir=../.build/FunDEMGamma/cpu-release
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DBUILD_TESTING=OFF
cmake --build "$build_dir" --parallel
~~~

This configuration needs only the host toolchain. Use
`setExecutionCpu(cpuThreadCount)` in solver cases. HDF5 enables State,
animation output, and the two HDF5 validation programs. The external
comparison suite is available with either output configuration.

### CPU, GPU, and Hybrid

CUDA is enabled by default. The following commands build the CPU and CUDA
libraries.

~~~bash
build_dir=../.build/FunDEMGamma/release
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DFUNDEMGAMMA_BUILD_EXAMPLES=ON \
    -DFUNDEMGAMMA_BUILD_VALIDATIONS=ON \
    -DBUILD_TESTING=OFF
cmake --build "$build_dir" --parallel
~~~

FunDEMGamma links OpenMP when found. To build the CPU loops for serial
execution, add `-DFUNDEMGAMMA_ENABLE_OPENMP=OFF` to the configure command.
The example and validation executables build when requested explicitly by
target name.

## 4. Run a first simulation and plot the result

`sphereBounce` drops one sphere onto a fixed level-set plane. It uses the CPU
Solver, advances 20,000 steps over 2 s, and writes HDF5 State data. The
extraction command converts the saved sphere states into a CSV. Gnuplot uses
that CSV to draw the kinetic energy and sphere center height.

~~~bash
cmake --build "$build_dir" --target sphereBounce --parallel
case_bin="$build_dir/validation/sphereBounce/sphereBounce"
run_dir=$(mktemp -d "$build_dir/sphereBounce.XXXXXX")

"$case_bin" "$run_dir"
"$case_bin" --extract "$run_dir/state/init_000001_step_000000000000" \
    "$run_dir/kineticEnergy.csv"
gnuplot -c validation/sphereBounce/plotKineticEnergy.gp \
    "$run_dir/kineticEnergy.csv" "$run_dir/kineticEnergy.png"
printf 'Results: %s\n' "$run_dir"
~~~

| Case or example | Build target | Description |
| --- | --- | --- |
| [Sphere rebound](validation/sphereBounce/README.md) | `sphereBounce` | HDF5 State extraction and a Gnuplot figure |
| [Bonded cantilever](validation/bondCantilever/README.md) | `bondCantilever` | Tip displacement under a ramped load |
| [LAMMPS and PFC comparisons](validation/externalComparison/README.md) | `externalComparison` | Reference comparisons at the original and halved time steps |
| [CUDA field-layout example](examples/field-layout/scaleRadii.cu) | `scaleRadii` | Update sphere radii using a device field view |

The State output groups the fixed model and saved steps by initialization.
The animation output contains `frame_step_*.vtkhdf` and a shared
`geometry.vtkhdf` for level-set shapes. Keep the geometry library beside the
frames when inspecting or processing those shapes.

## 5. Run the regression tests

~~~bash
cmake -S . -B "$build_dir" -DBUILD_TESTING=ON
cmake --build "$build_dir" --parallel
ctest --test-dir "$build_dir" --output-on-failure
~~~

A CPU-only build registers CPU tests. In a CUDA-enabled build without
a visible CUDA device, add `-L CPU` to the CTest command.
The `GPU` label includes the Hybrid tests. HDF5 output tests are registered
when CMake finds the HDF5 headers and library.

## 6. Use FunDEMGamma in your own case

Use the [sphere rebound source](validation/sphereBounce/sphereBounce.cpp)
as a complete model construction example. Set materials, geometries,
and particles through `fundem::Solver`, select an execution mode, configure
the step size and number of steps, then call `run()`.

| Solver call | Execution |
| --- | --- |
| `setExecutionCpu(cpuThreadCount)` | Spheres and level-set particles on the CPU |
| `setExecutionGpu(gpuDeviceId)` | Spheres and level-set particles on one CUDA device |
| `setExecutionHybrid(cpuThreadCount, gpuDeviceId)` | Sphere integration and contacts involving spheres on the GPU, with level-set integration and level-set–level-set contacts on the CPU |

A separate CMake project can place the FunDEMGamma checkout beside its
`main.cpp` and use the source target directly.

~~~cmake
cmake_minimum_required(VERSION 3.24)
project(ParticleCase LANGUAGES CXX CUDA)

add_subdirectory(FunDEMGamma)
add_executable(particleCase main.cpp)
target_link_libraries(particleCase PRIVATE FunDEMGamma::FunDEMGamma)
~~~

For a CPU-only application, declare `project(ParticleCase LANGUAGES CXX)`
and configure its build with `-DFUNDEMGAMMA_ENABLE_CUDA=OFF`. Include
`"solver/Solver.h"` in C++ code. The [design notes](DESIGN.md) cover source
organization, the storage layout, and solver conventions.

## 7. VS Code and common setup problems

For WSL, open the FunDEMGamma directory in a WSL VS Code window and install
the recommended CMake Tools and Microsoft C/C++ extensions. From the source
root, run `cmake --preset wsl-debug` for a CUDA-enabled Debug build.
The preset generates `../.build/FunDEMGamma/wsl-debug/compile_commands.json`
for C/C++ IntelliSense. Use `cmake --build --preset wsl-debug` to compile it.
For a CPU-only build, point IntelliSense at `compile_commands.json` in your
chosen CPU build directory.

- **CMake cannot find `nvcc`.** Select `-DFUNDEMGAMMA_ENABLE_CUDA=OFF` for
  a CPU-only build. To build GPU or Hybrid support, add the toolkit's `bin`
  directory to `PATH` before configuring. For a custom installation, pass
  `-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc` and
  `-DCUDAToolkit_ROOT=/path/to/cuda` in a fresh build directory.
- **CMake cannot find CCCL.** Install the toolkit's development package that
  provides the CCCL headers and CMake configuration. With a custom install,
  set `CCCL_DIR` to the directory containing `cccl-config.cmake`.
- **`sphereBounce` or `bondCantilever` is missing.** Install `libhdf5-dev`
  before configuring. If using a custom HDF5 installation, set
  `FUNDEMGAMMA_HDF5_INCLUDE_DIR` to the directory containing `hdf5.h` and
  `FUNDEMGAMMA_HDF5_LIBRARY` to the HDF5 library file, then configure again.
- **A GPU run cannot find a working device.** Check the driver with
  `nvidia-smi` and verify that the selected device ID is visible. Check
  compiler and driver requirements in the
  [NVIDIA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
