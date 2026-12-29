# FunDEMGamma quick start for Ubuntu and Windows with WSL 2

The CPU-only build requires no CUDA installation. The CUDA build also
supports GPU and Hybrid execution. Both tutorials explicitly select one
CPU thread in `configure()`, regardless of the build configuration.
For native Windows, use the [Windows quick start](QuickStart-Windows.md).
For Apple Silicon or Intel on macOS, follow the
[macOS quick start](QuickStart-macOS.md). For fluid coupling, see the
[SPH–DEM guide for Ubuntu and WSL](DEMSPH-Ubuntu-WSL.md).

## 1. Prepare the environment in VS Code

Use the VS Code integrated terminal to prepare the environment, download the
source, build FunDEMGamma, and run the tutorials.

On Windows, install VS Code and its Microsoft **WSL** extension. If Ubuntu
is missing, run this command in an administrator PowerShell terminal, restart
if prompted, and finish the first Ubuntu launch.
[Microsoft WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install)

~~~powershell
wsl --install -d Ubuntu
~~~

In VS Code, open the Command Palette with **Ctrl+Shift+P**, select
**WSL: Connect to WSL using Distro…**, and choose **Ubuntu**. Check that the
lower-left corner shows **WSL: Ubuntu**. Install the Microsoft **C/C++**
extension in that WSL window. Then use **Terminal → New Terminal** to open
an Ubuntu shell. On native Ubuntu, open VS Code normally and use its integrated
terminal. [VS Code WSL guide](https://code.visualstudio.com/docs/remote/wsl)

Install the build tools in the Ubuntu terminal.

~~~bash
sudo apt update
sudo apt install -y build-essential git cmake ninja-build libhdf5-dev
~~~

| Dependency | Purpose |
| --- | --- |
| CMake 3.24 or newer and a C++17 compiler | Configure and compile FunDEMGamma |
| CUDA Toolkit 12.0 or newer with `nvcc`, CUB and libcu++ | Only for the GPU and Hybrid build |
| NVIDIA GPU with a compatible driver | Only for running GPU or Hybrid simulations |
| OpenMP | Use multiple CPU threads when CMake detects support |
| HDF5 development headers and library | Enable fast-start archives, animation, both tutorials, and the bonded cantilever validation case |
| Gnuplot (optional) | Generate figures from the validation CSV files with the Ubuntu package `gnuplot-nox` |

If Ubuntu supplies CMake older than 3.24, install a newer version before
configuring FunDEMGamma. [CMake downloads](https://cmake.org/download/)

Install ParaView 6 or later to play the tutorial animations.
[ParaView downloads](https://www.paraview.org/download/)

For a CPU-only build, skip the CUDA installation and GPU checks below.

For a GPU or Hybrid build, install CUDA Toolkit 12.0 or newer using NVIDIA's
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

## 2. Download and open FunDEMGamma

In the VS Code Ubuntu terminal, clone the
[FunDEMGamma repository](https://github.com/kaiqideng/FunDEMGamma) and open the
checkout as a VS Code workspace.

~~~bash
mkdir -p ~/workplace
cd ~/workplace
git clone https://github.com/kaiqideng/FunDEMGamma.git
cd FunDEMGamma
code .
~~~

You can also download the ZIP from the repository page and open the extracted
folder with **File → Open Folder** in the Ubuntu workspace. In the FunDEMGamma
window, open a new integrated terminal in the source root for the CMake commands.

## 3. Configure and build

Choose one configuration. The commands build both tutorials and their
dependencies. Each configuration uses its own build directory. Keep the same shell open
so `build_dir` remains set for the tutorial commands.

**Check HDF5 before building.** CMake can configure the library without
creating the tutorial targets. Install `libhdf5-dev` before configuring,
or follow [Custom HDF5 installation](#custom-hdf5-installation) below.

### CPU-only

~~~bash
build_dir="$PWD/../.build/FunDEMGamma/cpu-release"
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DFUNDEMGAMMA_BUILD_TUTORIALS=ON
cmake --build "$build_dir" --parallel --target sphereBounce gombocDrop
~~~

This configuration uses the host toolchain and HDF5. Select CPU execution
for your simulations with `setExecutionCpu(cpuThreadCount)`.

### CPU, GPU, and Hybrid

This configuration builds the CPU and CUDA libraries. Both tutorials select
CPU execution in their source.

~~~bash
build_dir="$PWD/../.build/FunDEMGamma/release"
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DFUNDEMGAMMA_ENABLE_CUDA=ON \
    -DFUNDEMGAMMA_BUILD_TUTORIALS=ON
cmake --build "$build_dir" --parallel --target sphereBounce gombocDrop
~~~

FunDEMGamma links OpenMP when found. To build the CPU loops for serial
execution, add `-DFUNDEMGAMMA_ENABLE_OPENMP=OFF` to the configure command.
Both tutorial targets require HDF5.

### Custom HDF5 installation

Skip this section if both tutorials built successfully. If Ninja reports
an unknown `sphereBounce` or `gombocDrop` target, check the current build.

~~~bash
grep '^FUNDEMGAMMA_HDF5_' "$build_dir/CMakeCache.txt"
~~~

If either entry ends in `NOTFOUND`, install `libhdf5-dev` and repeat the
configuration above. For a custom installation, use the same `build_dir`
and run the following from the source root. Replace the paths with the
directory containing `hdf5.h` and your HDF5 shared library file.

~~~bash
cmake -S . -B "$build_dir" \
    -DFUNDEMGAMMA_HDF5_INCLUDE_DIR=/path/to/hdf5/include \
    -DFUNDEMGAMMA_HDF5_LIBRARY=/path/to/hdf5/lib/libhdf5.so
cmake --build "$build_dir" --parallel --target sphereBounce gombocDrop
~~~

## 4. Tutorials

After [building with HDF5](#3-configure-and-build), enter the build directory
for both tutorials.

~~~bash
cd "$build_dir"
~~~

Each tutorial writes the numbered VTKHDF frames and shared geometry library
under its output folder's `animation/` directory. Open `animation.pvsm` with
**File → Load State** in ParaView 6 or later and press **Play**. The scene builds
the particle surfaces from the saved radii, geometry, and poses. Keep
`geometry.vtkhdf` beside the numbered `frame_step_*.vtkhdf` files.
Both tutorials write `restart.fstart` in their output folders when the run
finishes.

Use a directory dedicated to simulation results. The first initialization
clears old contents while preserving the existing `restart.fstart`, its
associated extension file, and any archive selected as the input checkpoint.
Each tutorial page explains how to select a different directory.

For Windows ParaView with a WSL solver, you can pass a dedicated output
folder on a mounted Windows drive as the last argument to `sphereBounce`.
If you copy results, keep the entire `animation/` directory together.
Choose **Search files under specified directory** when loading the scene.

### Tutorial 1. Sphere rebound

A sphere with a 5 mm radius falls from rest onto a horizontal plane and rebounds
elastically. The case runs for 2 s and saves a frame every 0.005 s.
[Source](../tutorial/sphereBounce/sphereBounce.cpp) ·
[Case settings](../tutorial/sphereBounce/README.md)

~~~bash
./tutorial/sphereBounce/sphereBounce
~~~

Open `tutorial/sphereBounce/sphereBounce-output/animation/animation.pvsm`
from the build directory. The 20,000 steps produce 401 frames including
step zero. The `restart.fstart` file is one directory above `animation/`.

### Tutorial 2. Gömböc drop

The Gömböc drops onto a fixed plane. The tutorial builds its signed-distance grid
from [Gomboc.obj](../tutorial/gombocDrop/Gomboc.obj) at startup. The default
run covers 120 s at a 0.00005 s time step and saves a frame every 0.05 s.
[Source](../tutorial/gombocDrop/gombocDrop.cpp) ·
[Case settings](../tutorial/gombocDrop/README.md)

~~~bash
./tutorial/gombocDrop/gombocDrop
~~~

The executable reads the copy of `Gomboc.obj` placed beside it by CMake.
Open `tutorial/gombocDrop/gombocDrop-output/animation/animation.pvsm`
from the build directory to view the result.

For a shorter trial, pass the mesh, a separate output directory, and a step
count. This command runs 10,000 steps (0.5 s) and writes 11 animation frames.

~~~bash
./tutorial/gombocDrop/gombocDrop ./tutorial/gombocDrop/Gomboc.obj ./gomboc-drop-short 10000
~~~

Open `gomboc-drop-short/animation/animation.pvsm` from the build directory.

### Other examples and validation cases

| Case or example | Build target | Description |
| --- | --- | --- |
| [Bonded cantilever](../validation/bondCantilever/README.md) | `bondCantilever` | Tip displacement under a ramped load |
| [LAMMPS and PFC comparisons](../validation/externalComparison/README.md) | `externalComparison` | Reference comparisons at the original and halved time steps |
| [CUDA field-layout example](../examples/field-layout/scaleRadii.cu) | `scaleRadii` | Update sphere radii using a device field view |

Build these from the source directory with
`cmake --build "$build_dir" --parallel --target <target>`, substituting the
target name from the table. The field-layout example requires a CUDA build.

## 5. Use FunDEMGamma in your own case

The [DEM model setup guide](Model-Setup.md) shows how to configure, build,
and continue a custom C++ case on your platform.

## 6. IntelliSense and common setup problems

The CMake commands above generate `compile_commands.json` in the selected
build directory. In VS Code, open **C/C++: Edit Configurations (UI)** from the
Command Palette. Under **Advanced Settings → Compile commands**, select that
file. Then use **Go to Definition** or **Go to Declaration** on a symbol such
as `setTimeStep`. [Microsoft C/C++ IntelliSense guide](https://code.visualstudio.com/docs/cpp/configure-intellisense)

For a CUDA Debug build, run `cmake --preset wsl-debug` from the source root.
The bundled VS Code settings already point to that preset's
`compile_commands.json`. Build the tutorials with
`cmake --build --preset wsl-debug --target sphereBounce gombocDrop`.
For CPU-only development, use the CPU configuration above and select
its compile database instead of the CUDA preset.

- **CMake cannot find `nvcc`.** Select `-DFUNDEMGAMMA_ENABLE_CUDA=OFF` for
  a CPU-only build. To build GPU or Hybrid support, add the toolkit's `bin`
  directory to `PATH` before configuring. For a custom installation, pass
  `-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc` and
  `-DCUDAToolkit_ROOT=/path/to/cuda` in a fresh build directory.
- **CMake cannot find libcudacxx.** Install the toolkit's development package that
  provides the libcu++ headers and CMake configuration. With a custom install,
  set `libcudacxx_DIR` to the directory containing `libcudacxx-config.cmake`.
- **A tutorial or validation target is missing.** Check [HDF5 detection](#custom-hdf5-installation) and the [requirements for each validation case](../validation/README.md#build-requirements).
- **A GPU run cannot find a working device.** Check the driver with
  `nvidia-smi` and verify that the selected device ID is visible. Check
  compiler and driver requirements in the
  [NVIDIA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
