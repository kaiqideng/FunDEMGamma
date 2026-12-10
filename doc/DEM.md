# DEM user guide for Ubuntu and Windows WSL

This guide covers setting up the project, running the DEM tutorials, and
building your own DEM case. For Apple Silicon or Intel on macOS, follow the
[macOS guide](macOS.md). For fluid coupling, see the
[SPH–DEM guide](SPH-DEM.md).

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

Install the build and plotting tools in the Ubuntu terminal.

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
| HDF5 development headers and library | Enable fast-start archives, animation, both tutorials and HDF5-dependent tests and validation |
| Gnuplot | Generate figures from the validation CSV files |

To play the tutorial animations, download and install [ParaView 6 or later](https://www.paraview.org/download/).
The generated scenes were verified with ParaView 6.1.1.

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

## 2. Download and open FunDEMGamma

In the VS Code Ubuntu terminal, clone the
[FunDEMGamma repository](https://github.com/kaiqideng/FunDEMGamma) and open the
checkout as a VS Code workspace. Use a GitHub account with repository access.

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

Choose one configuration and keep using its `build_dir` in the following
sections. The examples use sibling build directories.

### CPU-only

~~~bash
build_dir="$PWD/../.build/FunDEMGamma/cpu-release"
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DFUNDEMGAMMA_BUILD_TUTORIALS=ON \
    -DFUNDEMGAMMA_BUILD_VALIDATIONS=ON \
    -DBUILD_TESTING=OFF
cmake --build "$build_dir" --parallel
~~~

This configuration needs only the host toolchain. Use
`setExecutionCpu(cpuThreadCount)` in solver cases. HDF5 enables fast-start
archives, animation, and the HDF5 tutorials and validation programs. The external
comparison suite is available with either output configuration.

### CPU, GPU, and Hybrid

CUDA is enabled by default. The following commands build the CPU and CUDA
libraries.

~~~bash
build_dir="$PWD/../.build/FunDEMGamma/release"
cmake -S . -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DFUNDEMGAMMA_BUILD_EXAMPLES=ON \
    -DFUNDEMGAMMA_BUILD_TUTORIALS=ON \
    -DFUNDEMGAMMA_BUILD_VALIDATIONS=ON \
    -DBUILD_TESTING=OFF
cmake --build "$build_dir" --parallel
~~~

FunDEMGamma links OpenMP when found. To build the CPU loops for serial
execution, add `-DFUNDEMGAMMA_ENABLE_OPENMP=OFF` to the configure command.
The normal build compiles both tutorials when `FUNDEMGAMMA_BUILD_TUTORIALS`
is enabled and HDF5 is available. Build examples and validation cases by
requesting their targets explicitly.

## 4. Tutorials

After [building with HDF5](#3-configure-and-build), enter the build directory
for both tutorials.

~~~bash
cd "$build_dir"
~~~

Each tutorial writes the numbered VTKHDF frames and shared geometry library
under its output folder's `animation/` directory.
The solver refreshes `animation.pvsm` as frames are saved. After the run,
open it with **File → Load State** in ParaView 6.1 and press Play. The
scene builds the particle surfaces from the saved radii, geometry and poses.
Both tutorials write `restart.fstart` in their output folders when the run finishes.
The first initialization clears the contents of the chosen output folder.
Each case README explains how to select a different folder.

For Windows ParaView with a WSL solver, use an output directory on a
mounted Windows drive, such as `/mnt/c/...`. If you move a result folder,
choose **Search files under specified directory** when loading its scene.

### Tutorial 1

A 5 mm sphere falls from rest onto a horizontal plane and rebounds
elastically. The case runs for 2 s and saves a frame every 0.005 s.
[Source](../tutorial/sphereBounce/sphereBounce.cpp) ·
[Case settings](../tutorial/sphereBounce/README.md)

~~~bash
./tutorial/sphereBounce/sphereBounce
~~~

Open `tutorial/sphereBounce/sphereBounce-output/animation/animation.pvsm`
from the build directory to view the result.

### Tutorial 2

The Gömböc drops onto a fixed plane with the release pose from
FunDEMSoftware Example 1. The tutorial builds the signed-distance grid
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

### Other examples and validation cases

| Case or example | Build target | Description |
| --- | --- | --- |
| [Bonded cantilever](../validation/bondCantilever/README.md) | `bondCantilever` | Tip displacement under a ramped load |
| [LAMMPS and PFC comparisons](../validation/externalComparison/README.md) | `externalComparison` | Reference comparisons at the original and halved time steps |
| [CUDA field-layout example](../examples/field-layout/scaleRadii.cu) | `scaleRadii` | Update sphere radii using a device field view |

Keep the shared `geometry.vtkhdf` beside the
`frame_step_*.vtkhdf` files when inspecting or processing level-set shapes.

## 5. Run the regression tests

Run these commands from the FunDEMGamma source root.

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

Include [`solver/DEMSolver.h`](../src/solver/DEMSolver.h), derive a case class
from `fundem::DEMSolver`, and override `configure()`. In `main()`, create the
case, call `configure()`, and then call `run()`. The solver initializes,
advances, and finalizes the run.

See the [Configuration API](Configuration.md) for the full list of model
classes, setters, getters, and registration order.

### Solver settings in configure()

| What you configure | Calls on the derived solver |
| --- | --- |
| CPU execution | `setExecutionCpu(cpuThreadCount)` |
| Single-GPU execution | `setExecutionGpu(gpuDeviceId)` |
| Hybrid execution | `setExecutionHybrid(cpuThreadCount, gpuDeviceId)`. Spheres and contacts involving spheres run on the GPU. Level-set integration and level-set–level-set contacts run on the CPU. |
| Domain and gravity | `setDomain(minimum, maximum)`, `setPeriodicAxes(periodicX, periodicY, periodicZ)`, `setGravity(gravity)` |
| Integration | `setTimeStep(timeStep)` in seconds and `addSteps(stepCount)` to set the stopping step relative to the current step |
| Output | `setOutputDirectory(directory)`, `setAnimationOutputIntervalSteps(intervalSteps)`, and `setAnimationOutputFields(fields)` with an `AnimationOutputFields` object |

Set execution and output options before the first initialization. Animation
intervals are positive step counts, and the stopping step follows the same
animation cadence as every other step. A successful run with steps writes
`restart.fstart` regardless of its animation cadence.

### Model classes to configure and add

Create each object, set its properties, and register it with `add()`. Use
the indices returned by the same solver when binding dependent objects.

| Add in this order | What to customize |
| --- | --- |
| `ParticleMaterial` and `BondMaterial` | Set particle density and elastic properties, or bond stiffness and fracture parameters. Save the indices from `add(material)`. |
| `LinearContactMaterial` and `LevelSetContactMaterial` | Bind the material pair with `setParticleMaterialIndices(particleMaterials(), firstIndex, secondIndex)`. Set the stiffness, damping and friction for that pair. The linear law covers contacts involving spheres. The level-set law covers contacts between level-set particles. |
| Level-set geometry | Prepare a `GeometryInput` or use a class such as `levelset::PlaneWall` or `levelset::TriangleMesh`. Build the level-set grid with `buildLevelsetGrid(...)` on those shapes before calling `add(geometry)`. |
| `Sphere` and `LevelSetParticle` | Set position, orientation and initial velocities. Bind a sphere with `setRadiusAndParticleMaterialIndex(particleMaterials(), radius, materialIndex)`. Bind a level-set particle with `setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, materialIndex)`. |
| `Bond` | Bind the two registered particles with `setParticlePair(...)` using `spheres()` or `levelSetParticles()`. Set the bond material, cross section and stiffness before `add(bond)`. |

This minimal CPU example adds one falling sphere.

~~~cpp
#include "solver/DEMSolver.h"

class ParticleCase final : public fundem::DEMSolver
{
public:
    void configure() override
    {
        setExecutionCpu(1);
        setDomain({0, 0, 0}, {1, 1, 1});
        setGravity({0, 0, -9.81});
        setTimeStep(1.e-4);
        addSteps(2000);
        setOutputDirectory("particle-case-output");
        setAnimationOutputIntervalSteps(50);

        fundem::ParticleMaterial material;
        material.setDensity(2500);
        material.setYoungModulus(1.e7);
        material.setPoissonRatio(0.25);
        const int materialIndex = static_cast<int>(add(material));

        fundem::Sphere sphere;
        sphere.setRadiusAndParticleMaterialIndex(particleMaterials(), 0.005, materialIndex);
        sphere.setPosition({0.5, 0.5, 0.5});
        add(sphere);
    }
};

int main()
{
    ParticleCase solver;
    solver.configure();
    solver.run();
}
~~~

See the [sphere rebound](../tutorial/sphereBounce/sphereBounce.cpp) for a fixed
plane and linear contact, the [Gömböc](../tutorial/gombocDrop/gombocDrop.cpp) for
mesh import and initial orientation, and the
[bonded cantilever](../validation/bondCantilever/bondCantilever.cpp) for bonds.

### Continue from a fast-start archive

In an HDF5 build, use a fresh instance of the case class that supplies any
prescribed motion and external-load callbacks. Select execution and output
settings, then call `loadFastStart(path)` with the previous `restart.fstart`.
The archive supplies the model and saved solver state. Call `addSteps(n)` to
schedule additional steps and then `run()`. Use a new output directory to keep
the source archive and its animation. The continued run uses global step
numbers and writes its own `restart.fstart` on completion.

### Optional callbacks

In the same case class, override `applyPrescribedMotionCpu()` to set poses
or velocities before contact search, or `applyExternalLoadsCpu()` to add
force and torque after contact and bond loads have been assembled. CUDA builds
provide the corresponding `Gpu` and `Hybrid` methods in
[`DEMSolver.h`](../src/solver/DEMSolver.h). Use the supplied CUDA stream for device
work in those callbacks.

### Build your own case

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
`"solver/DEMSolver.h"` in C++ code. The [design notes](../DESIGN.md) cover source
organization, the storage layout, and solver conventions.

## 7. IntelliSense and common setup problems

The CMake commands above generate `compile_commands.json` in the selected
build directory. In VS Code, open **C/C++: Edit Configurations (UI)** from the
Command Palette. Under **Advanced Settings → Compile commands**, select that
file. Then use **Go to Definition** or **Go to Declaration** on a symbol such
as `setTimeStep`. [Microsoft C/C++ IntelliSense guide](https://code.visualstudio.com/docs/cpp/configure-intellisense)

For a CUDA Debug build, run `cmake --preset wsl-debug` and
`cmake --build --preset wsl-debug` from the source root. The bundled VS Code
settings already point to that preset's `compile_commands.json`.

- **CMake cannot find `nvcc`.** Select `-DFUNDEMGAMMA_ENABLE_CUDA=OFF` for
  a CPU-only build. To build GPU or Hybrid support, add the toolkit's `bin`
  directory to `PATH` before configuring. For a custom installation, pass
  `-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc` and
  `-DCUDAToolkit_ROOT=/path/to/cuda` in a fresh build directory.
- **CMake cannot find CCCL.** Install the toolkit's development package that
  provides the CCCL headers and CMake configuration. With a custom install,
  set `CCCL_DIR` to the directory containing `cccl-config.cmake`.
- **An HDF5 tutorial or validation target is missing.** Install `libhdf5-dev`
  before configuring. If using a custom HDF5 installation, set
  `FUNDEMGAMMA_HDF5_INCLUDE_DIR` to the directory containing `hdf5.h` and
  `FUNDEMGAMMA_HDF5_LIBRARY` to the HDF5 library file, then configure again.
- **A GPU run cannot find a working device.** Check the driver with
  `nvidia-smi` and verify that the selected device ID is visible. Check
  compiler and driver requirements in the
  [NVIDIA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
