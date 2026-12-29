# FunDEMGamma SPH–DEM on macOS

`fundem::SPHDEMSolver` couples a single three-dimensional fluid phase to
rigid bodies with level-set geometry. On macOS, both solvers run on the CPU
in double precision. The solver [coordinates fluid and solid time steps](SPHDEM-Configuration.md#coupling-time-and-wall-loads)
using the estimated acoustic time limit.

## Build the coupling library

Prepare the Xcode Command Line Tools, Homebrew, CMake, Ninja, and HDF5 as
described in the [macOS quick start](QuickStart-macOS.md#1-install-the-build-tools).
Run the commands below from the FunDEMGamma source directory. Install
Eigen 3, TBB, Boost, and spdlog.
[Homebrew Eigen 3 formula](https://formulae.brew.sh/formula/eigen@3)

```bash
brew install eigen@3 tbb boost spdlog
gamma_dir="$PWD"
build_root="$gamma_dir/../.build/FunDEMGamma"
hdf5_dir="$(brew --prefix hdf5)"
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
    -DBUILD_VISUALIZER=OFF -DBUILD_EXAMPLES=OFF -DINSTALL_DOCS=OFF
cmake --build "$simbody_build" --parallel 4 --target SimTKcommon SimTKmath SimTKsimbody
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
cmake --build "$sph_build" --target FunDEMGamma_sphCoupling --parallel 4
```

## Run a water impact example

```bash
cmake --build "$sph_build" --target sphWaterImpactSquareColumn --parallel 4
mkdir "$sph_build/column" &&
    (cd "$sph_build/column" && ../sph/example/sphWaterImpactSquareColumn 2500 1 none)
```

This runs 0.05 s on the CPU and saves two frames, at 0 and 0.05 s.
In ParaView 6 or later, choose **File → Load State** and open
`column/output/visualization/scene.pvsm` under the build directory.
Use a separate output directory for each run to preserve previous results.
See [both water impact examples](../sph/example/README.md) for longer runs.

## Configure and run a coupled model

- [Configure a coupled model](SPHDEM-Configuration.md#configure-a-coupled-model)
- [View coupled results](SPHDEM-Configuration.md#view-coupled-results)
- [Continue a coupled run](SPHDEM-Configuration.md#continue-a-coupled-run)
