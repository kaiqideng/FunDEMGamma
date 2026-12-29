# Set up a DEM model

[Documentation index](README.md) ·
[Windows quick start](QuickStart-Windows.md) ·
[Ubuntu and WSL 2 quick start](QuickStart-Ubuntu-WSL.md) ·
[macOS quick start](QuickStart-macOS.md)

A case is a C++ class that defines a simulation. The example below models a
sphere in free fall, compares the final elevation with the analytical
solution and shows how to continue from a checkpoint.

**Use a dedicated output directory.** In a build with HDF5, the first
initialization clears that directory, including unrelated files. See
[which checkpoints are preserved](#continue-from-a-fast-start-archive).

- [Select solver settings](#solver-settings-in-configure)
- [Register model objects and run a falling sphere](#model-classes-to-configure-and-add)
- [Continue from a fast-start archive](#continue-from-a-fast-start-archive)
- [Add motion and load callbacks](#optional-callbacks)
- [Build a separate CMake project](#build-your-own-case)

## Solver settings in configure()

Derive your case from [`fundem::DEMSolver`](../src/solver/DEMSolver.h).
Override `configure()` to call the protected methods below. In `main()`,
call `configure()` and then `run()` on the same thread. The execution
settings apply to that thread. The solver handles initialization, time
integration and finalization inside `run()`.

See the [configuration reference](Configuration.md) for units, defaults
and constraints.

| What you configure | Calls on the derived solver |
| --- | --- |
| CPU execution | `setExecutionCpu(cpuThreadCount)` |
| Single-GPU execution | `setExecutionGpu(gpuDeviceId)`. Standalone DEM `run()` uses [continuous device execution](Configuration.md#continuous-gpu-execution). |
| Hybrid execution | `setExecutionHybrid(cpuThreadCount, gpuDeviceId)`. The GPU integrates spheres and evaluates contacts involving spheres. The CPU integrates level-set particles and evaluates contacts between them. |
| Domain and gravity | `setDomain(minimum, maximum)`, `setPeriodicAxes(periodicX, periodicY, periodicZ)`, `setGravity(gravity)` |
| Integration | `setTimeStep(timeStep)` in seconds and `addSteps(stepCount)` to set the stopping step relative to the current step |
| Output | `setOutputDirectory(directory)`, `setAnimationOutputIntervalSteps(intervalSteps)`, and `setAnimationOutputFields(fields)` with an `AnimationOutputFields` object |

Set execution, output, domain bounds and periodic axes before the first
successful initialization. These settings then stay fixed for that solver.
The domain bounds define the search region. For a physical floor or a
container, add a wall geometry and a level-set particle.

With HDF5, a new run with steps writes a frame at step zero and at each
positive multiple of the animation interval. There is no extra frame
when the stopping step falls between intervals. A successful run
still writes `checkpoint/restart.fstart`. See the [output layout](Configuration.md#output-settings-and-configuration-locks).
Without HDF5 the solver advances in memory.

## Model classes to configure and add

Create each object, set its properties, and register it with `add()`. Use
the indices returned by the same solver when binding dependent objects.

| Add in this order | What to customize |
| --- | --- |
| `ParticleMaterial` and `BondMaterial` | Set particle density and elastic properties, or bond elastic and fracture properties. Save the indices from `add(material)`. |
| `LinearContactMaterial` and `LevelSetContactMaterial` | Bind the material pair with `setParticleMaterialIndices(particleMaterials(), firstIndex, secondIndex)`. Set the stiffness, damping and friction for that pair. For contacts involving a sphere, `LinearContactMaterial` uses Hertz–Mindlin stiffness by default. Call `setStiffnessEnabled(true)` to use prescribed linear stiffnesses. For contacts between two level-set particles, set a positive normal stiffness per unit area on `LevelSetContactMaterial` to resist penetration. |
| Level-set geometry | Supply a `GeometryInput` with a signed-distance grid, or call `buildLevelsetGrid(...)` on a shape such as `levelset::PlaneWall` or `levelset::TriangleMesh` before `add(geometry)`. |
| `Sphere` and `LevelSetParticle` | Set position, orientation and initial velocities. Bind a sphere with `setRadiusAndParticleMaterialIndex(particleMaterials(), radius, materialIndex)`. Bind a level-set particle with `setGeometryAndParticleMaterialIndices(geometries(), particleMaterials(), geometryIndex, materialIndex)`. |
| `Bond` | Bind the two registered particles with `setParticlePair(...)` using `spheres()` or `levelSetParticles()`. Set the bond material, cross section and stiffness before `add(bond)`. |

Save this CPU example as `main.cpp`. A sphere of radius 5 mm starts at rest
with its center at a height of 0.5 m. With no floor or other particles,
gravity is the only acceleration. The solver advances 2,000 steps of
0.1 ms each for a total of 0.2 s.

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

With HDF5, expect 41 frames at steps 0, 50, …, 2,000. Load
`particle-case-output/visualization/scene.pvsm` in ParaView 6 or later.
At the last frame, compare the center elevation with the free-fall solution
`z(t) = z₀ − g t²/2`. At `t = 0.2 s`, the expected elevation is `0.3038 m`.

See the [sphere rebound](../tutorial/sphereBounce/sphereBounce.cpp) for a fixed
plane and linear contact, the [Gömböc](../tutorial/gombocDrop/gombocDrop.cpp) for
mesh import and initial orientation, and the
[bonded cantilever](../validation/bondCantilever/bondCantilever.cpp) for bonds.

## Continue from a fast-start archive

**Choose a dedicated output directory.** With HDF5, the first initialization
clears the contents of that directory, including unrelated files. It keeps
the published `checkpoint/restart.fstart` and its companion if present.
It also protects checkpoints published directly in the output root by
older versions, and paths containing the selected input checkpoint or its
companion. Keep source files and input meshes outside the output directory.

In an HDF5 build, use a fresh instance of the case class that supplies any
prescribed motion and external-load callbacks. Select execution and output
settings, then call `loadFastStart(path)` with the previous main archive.
The archive restores the model and saved physical state. The continued run
starts its step index and elapsed time at zero. Call `addSteps(n)` for the
number of steps to advance, then call `run()`. Set a new output directory to
keep the source archive and its animation. The continued run writes its own
`checkpoint/restart.fstart` on completion.

For example, replace the body of `ParticleCase::configure()` above with
the following. Run from the same working directory as the original case.

~~~cpp
setExecutionCpu(1);
setOutputDirectory("particle-case-continuation");
setAnimationOutputIntervalSteps(50);
loadFastStart("particle-case-output/checkpoint/restart.fstart");
addSteps(1000);
~~~

The archive restores the particle and its material. Leave the new solver’s
model tables empty until `loadFastStart()` populates them.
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

Place `main.cpp`, `CMakeLists.txt` and the `FunDEMGamma/` checkout in one
directory. Use this `CMakeLists.txt` for the CPU example.

~~~cmake
cmake_minimum_required(VERSION 3.24)
project(ParticleCase LANGUAGES CXX)

add_subdirectory(FunDEMGamma)
add_executable(particleCase main.cpp)
target_link_libraries(particleCase PRIVATE FunDEMGamma::FunDEMGamma)
~~~

From that directory, run these commands with Ninja and a C++17 compiler.

~~~sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFUNDEMGAMMA_ENABLE_CUDA=OFF
cmake --build build --target particleCase
./build/particleCase
~~~

On Windows, use a developer shell and run `./build/particleCase.exe`. The
example writes its output relative to your working directory when CMake
finds HDF5. Follow the [platform guides](README.md#build-and-run) for the
HDF5 development package.

For GPU or Hybrid execution, add `CUDA` to the project's `LANGUAGES` list,
configure a separate build directory with `-DFUNDEMGAMMA_ENABLE_CUDA=ON`
and select the desired backend in `configure()`. Building with CUDA alone
leaves this example on the CPU.
