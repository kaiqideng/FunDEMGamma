# Validation cases

[Documentation index](../doc/README.md)

Choose a case by the quantity you want to check. Each guide gives the
build commands, reference data and limits of the comparison. Run the
commands from the FunDEMGamma source root unless the guide specifies
another directory.

| Solver | Case | What it checks |
| --- | --- | --- |
| DEM | [Bonded cantilever](bondCantilever/README.md) | Beam deflection against a reference solution |
| DEM | [LAMMPS and PFC comparisons](externalComparison/README.md) | Contact and restitution behavior against reference cases |
| SPH–DEM | [Circular jets](sphJet/README.md) | Emission, free flight, wall reaction, and restart |
| SPH–DEM | [Free-surface tension](sphSurfaceTension/README.md) | Droplet pressure and oscillation, and jet breakup |

## Build requirements

Configure with `-DFUNDEMGAMMA_BUILD_VALIDATIONS=ON`. The targets below run
on the CPU. A CPU-only build can use `-DFUNDEMGAMMA_ENABLE_CUDA=OFF`.

| Target | Additional requirements |
| --- | --- |
| `externalComparison` | Python 3 for analysis. The reference data are included. |
| `bondCantilever` | HDF5 for the solver output. Gnuplot for the displacement plot. |
| `sphJet`, `capillaryDroplet`, `capillaryJet` | HDF5 and the [SPH–DEM build for your platform](../doc/README.md#build-and-run). |

If a target is missing, check these dependencies and rerun CMake.
Keep the output of each run in a separate directory.

The [external comparison report guide](externalComparison/report/README.md)
explains how to build the manuscript and locate the numerical tables.
