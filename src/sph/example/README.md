# Water impact on a square column

This CPU example reproduces the geometry and initial water blocks from the FunDEM
Software `damBreakSquareColumn.fundem.json` case, titled *Dam break around a square
column*. The source project has SHA-256
`eb0bb613574dd5d51cd66904ddb8fe2ae839e4183ed7f4dac177360016f7f0d8`.

| Setting | Value |
| --- | --- |
| Closed tank interior and center | `(1.60, 0.61, 0.75) m` and `(0.80, 0.305, 0.375) m` |
| Fixed column dimensions and center | `(0.12, 0.12, 0.75) m` and `(0.96, 0.30, 0.375) m` |
| Initial fluid | 80,376 particles at rest in five lattice blocks |
| Fluid and wall particle spacing | `0.01 m` on a lattice with a world origin of `(0, 0, 0)` |
| Smoothing length | `0.013 m` |
| Fluid density, sound speed and viscosity | `1000 kg/m³`, `24.26107994298687 m/s`, `0.001 Pa·s` |
| Gravity | `(0, 0, −9.81) m/s²` |
| DEM step and duration | `20 µs`, 150,000 steps, `3.0 s` |
| Animation output | Every 2,500 steps, or `0.05 s` |

The original FunDEM solver sampled walls within two smoothing lengths of each
physical surface. This example represents that region as bounded LevelSet bands
so Gamma's interior sampling can use the original world lattice. Each wall
retains the original box surface and DEM pose. The fluid and fluid-wall
interactions use the SPHinXsys backend.

## Build and run

Configure the Gamma build with the [pinned SPHinXsys source](../../../doc/SPH-DEM.md) and
`FUNDEMGAMMA_BUILD_EXAMPLES=ON`. Enable HDF5 to write the fluid and rigid
visualization.

```bash
cmake --build /path/to/build --target sphWaterImpactSquareColumn
mkdir -p square-column-run
cd square-column-run
/path/to/build/src/sph/example/sphWaterImpactSquareColumn
```

The executable accepts optional positional arguments `[steps] [cpuThreads]
[none|linear]`. Without arguments it runs the complete 3 s case on eight CPU
threads with kernel correction off (`none`). For a short check, pass `2500 8`
to write the initial frame and the 0.05 s frame. Pass `2500 8 linear` to enable
SPHinXsys linear kernel correction for the same short case. Use separate run
directories to retain both results when comparing `none` and `linear`.

Open `output/animation/coupling.pvsm` in ParaView. The wall-load log is
`output/diagnostics/wall_loads.csv`, where LevelSet row 0 is the tank and
row 1 is the fixed column. With HDF5, the completed run also saves
`output/SPHDEM.fstart`.
