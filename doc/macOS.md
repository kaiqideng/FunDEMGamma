# FunDEMGamma on macOS

Use the CPU backend on Apple Silicon or Intel. This guide builds with Apple's
Command Line Tools, HDF5 output, and OpenMP disabled. For project setup and
configuration, see the [DEM manual](DEM.md) and the [SPH–DEM manual](SPH-DEM.md).

## 1. Install the build tools

Install the Xcode Command Line Tools if they are missing. Install Homebrew and
follow its shell setup instructions so `brew` is available in Terminal.
[Homebrew installation](https://docs.brew.sh/Installation)

```bash
xcode-select --install
brew install cmake ninja hdf5
```

Use CMake 3.24 or newer. Run `uname -m` to check the shell architecture.
Use an `arm64` shell and Homebrew on Apple Silicon, or `x86_64` on Intel.
Homebrew typically uses `/opt/homebrew` on Apple Silicon and `/usr/local` on
Intel. The commands below obtain the actual paths with `brew --prefix`.
Check Homebrew's platform requirements for package availability on Intel Macs.
[Homebrew platform requirements](https://docs.brew.sh/Installation#macos-requirements)

## 2. Build DEM and run the sphere rebound tutorial

Open the FunDEMGamma source root in Terminal. If you need the checkout,
clone it with a GitHub account that has repository access.

```bash
git clone --branch SPHCoupling https://github.com/kaiqideng/FunDEMGamma.git
cd FunDEMGamma
```

Configure and build the tutorial. HDF5 enables the tutorial target, animation
and the `restart.fstart` archive. OpenMP with
Apple Clang requires a separate runtime. This configuration disables OpenMP
and runs DEM on one CPU thread.
[Homebrew LLVM OpenMP runtime](https://formulae.brew.sh/formula/libomp)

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

(cd "$dem_build" && ./tutorial/sphereBounce/sphereBounce)
```

The tutorial writes its results under
`$dem_build/tutorial/sphereBounce/sphereBounce-output/`. Its ParaView scene
is `animation/animation.pvsm` within that directory.
[Sphere rebound settings](../tutorial/sphereBounce/README.md)

## 3. Build and run SPH–DEM (optional)

The CPU SPH–DEM backend builds the pinned SPHinXsys revision from source in
3D double precision. Install Eigen 3, TBB, Boost, and spdlog.
[Homebrew Eigen 3 formula](https://formulae.brew.sh/formula/eigen@3)

```bash
brew install eigen@3 tbb boost spdlog
```

SPHinXsys also needs a native Simbody installation. If you already have one,
set `simbody_prefix` to its install prefix and skip the following build.
Otherwise, build Simbody 3.8 locally with Apple's Accelerate framework
providing BLAS and LAPACK. This installation uses only the Simbody libraries.
[Simbody 3.8 release](https://github.com/simbody/simbody/releases/tag/Simbody-3.8)

```bash
simbody_src="$gamma_dir/../simbody-3.8"
simbody_build="$build_root/macos-simbody"
simbody_prefix="$build_root/macos-simbody-install"

git clone --branch Simbody-3.8 --depth 1 https://github.com/simbody/simbody.git "$simbody_src"
cmake -S "$simbody_src" -B "$simbody_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$simbody_prefix" \
    -DBLA_VENDOR=Apple \
    -DBUILD_VISUALIZER=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DINSTALL_DOCS=OFF
cmake --build "$simbody_build" --parallel 4
cmake --install "$simbody_build"
```

Check out the exact SPHinXsys revision. If you already have this revision,
set `sphinxsys_dir` to its absolute path and skip the two Git commands.

```bash
sphinxsys_dir="$gamma_dir/../SPHinXsys"
git clone https://github.com/Xiangyu-Hu/SPHinXsys.git "$sphinxsys_dir"
git -C "$sphinxsys_dir" checkout --detach fe6c7ea38f0163d509cfc03e24d66ce955891aad

sph_build="$build_root/macos-sph-dem"
sph_prefixes="$simbody_prefix;$(brew --prefix eigen@3);$(brew --prefix)"
cmake -S "$gamma_dir" -B "$sph_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$sph_prefixes" \
    -DFUNDEMGAMMA_ENABLE_CUDA=OFF \
    -DFUNDEMGAMMA_ENABLE_OPENMP=OFF \
    -DFUNDEMGAMMA_BUILD_EXAMPLES=ON \
    -DFUNDEMGAMMA_SPHINXSYS_SOURCE="$sphinxsys_dir" \
    -DFUNDEMGAMMA_HDF5_INCLUDE_DIR="$hdf5_dir/include" \
    -DFUNDEMGAMMA_HDF5_LIBRARY="$hdf5_dir/lib/libhdf5.dylib"
cmake --build "$sph_build" --target sphWaterImpactSquareColumn --parallel 4

sph_run="$sph_build/square-column-run"
mkdir -p "$sph_run"
(cd "$sph_run" && "$sph_build/sph/example/sphWaterImpactSquareColumn" 2500 1)
```

The square-column example runs 2,500 DEM steps with one SPHinXsys worker.
It saves paired DEM and fluid frames at DEM times 0 and 0.05 s under
`$sph_run/output/animation/`, wall forces and torques in
`$sph_run/output/diagnostics/wall_loads.csv`, and the final fast-start pair
`$sph_run/output/restart.fstart` and `$sph_run/output/restart.sph.<checkpoint_id>.fstart`.
Keep the checkpoint files together when moving the run. Use a separate run
directory to keep existing results.
[Square-column settings](../sph/example/README.md)

## 4. View the results

Install ParaView 6 or later for your Mac's architecture. In ParaView, choose
**File → Load State**. Open `animation.pvsm` for DEM or `coupling.pvsm` for
SPH–DEM, then press **Play**. For the square-column case, select **Ground
surfaces** and change its representation to **Wireframe** to see the water.
[ParaView downloads](https://www.paraview.org/download/)

If you move results, move the entire `animation/` directory together.
In the load-state dialog, choose **Search files under specified directory**
and select the relocated `animation/` directory so ParaView can resolve the
frame series and geometry library.
[ParaView state files](https://docs.paraview.org/en/latest/UsersGuide/savingResults.html)
