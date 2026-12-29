# Set up a DEM model

[Documentation index](README.md) ·
[Windows quick start](QuickStart-Windows.md) ·
[Ubuntu and WSL 2 quick start](QuickStart-Ubuntu-WSL.md) ·
[macOS quick start](QuickStart-macOS.md)

- [Select solver settings](#solver-settings-in-configure)
- [Register model objects and run a falling sphere](#model-classes-to-configure-and-add)
- [Continue from a fast-start archive](#continue-from-a-fast-start-archive)
- [Add motion and load callbacks](#optional-callbacks)
- [Build a separate CMake project](#build-your-own-case)

Include [`solver/DEMSolver.h`](../src/solver/DEMSolver.h), derive a case class
from `fundem::DEMSolver`, and override `configure()`. In `main()`, create the
case, call `configure()`, and then call `run()`. The solver initializes,
advances, and finalizes the run. Keep these calls on the same host thread.
The execution setters select the OpenMP thread count or CUDA device on that thread.

See the [Configuration API](Configuration.md) for the full list of model
classes, setters, getters, and registration order.

## Solver settings in configure()

| What you configure | Calls on the derived solver |
| --- | --- |
| CPU execution | `setExecutionCpu(cpuThreadCount)` |
| Single-GPU execution | `setExecutionGpu(gpuDeviceId)`. Standalone DEM `run()` uses [continuous device execution](Configuration.md#continuous-gpu-execution). |
| Hybrid execution | `setExecutionHybrid(cpuThreadCount, gpuDeviceId)`. Spheres and contacts involving spheres run on the GPU. Level-set integration and level-set–level-set contacts run on the CPU. |
| Domain and gravity | `setDomain(minimum, maximum)`, `setPeriodicAxes(periodicX, periodicY, periodicZ)`, `setGravity(gravity)` |
| Integration | `setTimeStep(timeStep)` in seconds and `addSteps(stepCount)` to set the stopping step relative to the current step |
| Output | `setOutputDirectory(directory)`, `setAnimationOutputIntervalSteps(intervalSteps)`, and `setAnimationOutputFields(fields)` with an `AnimationOutputFields` object |

Set execution and output options before the first initialization. Animation
intervals are positive step counts, and the stopping step follows the same
animation cadence as every other step. With HDF5 enabled, completing a run
with steps writes `restart.fstart` regardless of the animation cadence.

## Model classes to configure and add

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

## Continue from a fast-start archive

**Choose a dedicated output directory.** With HDF5, the first initialization
clears the contents of that directory, including unrelated files. It keeps
the published `restart.fstart`, its companion if present, and any paths
containing the chosen input checkpoint or its companion. Never point the
output at a source directory or a folder of input meshes.

In an HDF5 build, use a fresh instance of the case class that supplies any
prescribed motion and external-load callbacks. Select execution and output
settings, then call `loadFastStart(path)` with the previous `restart.fstart`.
The archive restores the model and saved physical state. The continued run
starts its step index and elapsed time at zero. Call `addSteps(n)` for the
number of steps to advance, then call `run()`. Set a new output directory to
keep the source archive and its animation. The continued run writes its own
`restart.fstart` on completion.

For example, replace the body of `ParticleCase::configure()` above with
the following. Run from the same working directory as the original case.

~~~cpp
setExecutionCpu(1);
setOutputDirectory("particle-case-continuation");
setAnimationOutputIntervalSteps(50);
loadFastStart("particle-case-output/restart.fstart");
addSteps(1000);
~~~

The saved archive supplies the particle and its material. Adding them
before loading the archive would violate the fresh-solver requirement.
To extend an in-memory case, call `addSteps(n)` from a method in the
derived class after `run()` returns, then call `run()` again. This keeps
the existing step count, clock and output cadence.

## Optional callbacks

In the same case class, override `applyPrescribedMotionCpu()` to set poses
or velocities before contact search, or `applyExternalLoadsCpu()` to add
force and torque after contact and bond loads have been assembled. CUDA builds
provide the corresponding `Gpu` and `Hybrid` methods in
[`DEMSolver.h`](../src/solver/DEMSolver.h). Use the supplied CUDA stream for device
work in those callbacks. Implement the [GPU callbacks](Configuration.md#gpu-callbacks)
once for initialization, explicit stepping and continuous runs. Read the
step from `*evaluationStepDevice` in a kernel on the supplied stream.

## Build your own case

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
