# FunDEMGamma Design

This document describes the numerical models, data layouts, solver workflow, file formats and code conventions of FunDEMGamma. For platform setup and the public APIs, use the [documentation index](doc/README.md).

## 1. Physical models and numerical methods

FunDEMGamma uses the FunDEM physical models and numerical methods as its baseline.

The solver uses SI units throughout. Length is in metres (m), mass in kilograms (kg), time in seconds (s) and angles in radians (rad). Derived quantities follow the same convention, including force in newtons (N) and stress in pascals (Pa).

Convert inputs to SI before passing them to the solver. For example, a particle radius entered as 3 mm reaches the solver as 0.003 m. Convert results from SI when an output requests another unit. This gives each physical quantity one consistent unit across solver calculations.

The DEM solver supports sphere and level-set particles. See [contact materials](doc/design/Data-Model.md#contact-materials) for the contact laws, [contact detection](doc/design/Solver-Workflow.md#contact-detection) for how the solver defines the world-space contact normal, and [the solver framework](doc/design/Solver-Workflow.md#solver-framework) for periodic boundaries and time integration.

The `FunDEMGamma` CMake target disables implicit multiply-add contraction on the CPU and GPU. The GNU/Clang host options are `-fno-fast-math -ffp-contract=off` (MSVC uses `/fp:strict`). NVCC uses `--fmad=false` for device code and forwards the host options through `-Xcompiler`. Targets that link `FunDEMGamma` inherit the options when compiling shared numerical headers. Out-of-tree callers that compile the headers directly must use equivalent settings. This preserves separate rounding for ordinary products and sums. Geometry import uses ordinary multiplication and addition for its conservative search radius. Level-set lookup uses explicit `fma` for the subcell displacement and physical face coordinate.

## 2. Core objects and data organization

The [data model](doc/design/Data-Model.md) describes particle state, ownership, layouts and history.

- <a id="source-directories"></a>[Source directories](doc/design/Data-Model.md#source-directories)
- <a id="grid-and-pair-indices"></a>[Grid and pair indices](doc/design/Data-Model.md#grid-and-pair-indices)
- <a id="material-defaults"></a>[Material defaults](doc/design/Data-Model.md#material-defaults)
- <a id="material-properties"></a>[Material properties](doc/design/Data-Model.md#material-properties)
- <a id="contact-materials"></a>[Contact materials](doc/design/Data-Model.md#contact-materials)
- <a id="host-and-device-storage"></a>[Host and device storage](doc/design/Data-Model.md#host-and-device-storage)
- <a id="level-set-geometry"></a>[Level-set geometry](doc/design/Data-Model.md#level-set-geometry)
- <a id="interaction-defaults"></a>[Interaction defaults](doc/design/Data-Model.md#interaction-defaults)
- <a id="global-surface-nodes"></a>[Global surface nodes](doc/design/Data-Model.md#global-surface-nodes)
- <a id="contacts"></a>[Contacts](doc/design/Data-Model.md#contacts)
- <a id="bonds"></a>[Bonds](doc/design/Data-Model.md#bonds)
- <a id="contact-history-records"></a>[Contact history records](doc/design/Data-Model.md#contact-history-records)
- <a id="spatial-grid-records"></a>[Spatial grid records](doc/design/Data-Model.md#spatial-grid-records)
- <a id="neighbor-search-and-contact-history-ranges"></a>[Neighbor search and contact history ranges](doc/design/Data-Model.md#neighbor-search-and-contact-history-ranges)
- <a id="interaction-storage-design"></a>[Interaction storage design](doc/design/Data-Model.md#interaction-storage-design)
- <a id="building-and-uploading-an-interaction-layout"></a>[Building and uploading an interaction layout](doc/design/Data-Model.md#building-and-uploading-an-interaction-layout)

## 3. Solver workflow and execution backends

The [solver workflow](doc/design/Solver-Workflow.md) follows model initialization, integration and output across CPU, GPU and Hybrid execution.

- <a id="particle-motion-integration"></a>[Particle motion integration](doc/design/Solver-Workflow.md#particle-motion-integration)
- <a id="contact-detection"></a>[Contact detection](doc/design/Solver-Workflow.md#contact-detection)
- <a id="verlet-candidate-caches"></a>[Verlet candidate caches](doc/design/Solver-Workflow.md#verlet-candidate-caches)
- <a id="execution-preconditions"></a>[Execution preconditions](doc/design/Solver-Workflow.md#execution-preconditions)
- <a id="assembling-particle-forces-and-torques"></a>[Assembling particle forces and torques](doc/design/Solver-Workflow.md#assembling-particle-forces-and-torques)
- <a id="single-contact-updates"></a>[Single-contact updates](doc/design/Solver-Workflow.md#single-contact-updates)
- <a id="single-bond-updates"></a>[Single-bond updates](doc/design/Solver-Workflow.md#single-bond-updates)
- <a id="solver-framework"></a>[Solver framework](doc/design/Solver-Workflow.md#solver-framework)
- <a id="animation-file-output"></a>[Animation file output](doc/design/Solver-Workflow.md#animation-file-output)
- <a id="fast-start-archives"></a>[Fast-start archives](doc/design/Solver-Workflow.md#fast-start-archives)

## 4. External interfaces and data formats

Use the [DEM reference](doc/Configuration.md) and [SPH–DEM reference](doc/SPHDEM-Configuration.md) for input fields, units and row identifiers. The [solver framework](doc/design/Solver-Workflow.md#solver-framework) defines how to prepare, advance and finalize a model. [Animation files](doc/design/Solver-Workflow.md#animation-file-output) store fields for visualization and analysis. [Fast-start archives](doc/design/Solver-Workflow.md#fast-start-archives) store the state required to continue a run.

## 5. Validation and performance

The [validation index](validation/README.md) links DEM and SPH–DEM cases, including the bonded cantilever and LAMMPS/PFC comparisons.

Report the workload and hardware alongside any performance measurement. Include particle and contact counts, time per step and peak memory where relevant.

## 6. Code style

The [code style guide](doc/design/Code-Style.md) defines the conventions for FunDEMGamma contributions. Outside `src/math/`, every non-static data member ends with one underscore, including public fields in host and device views.

- <a id="naming"></a>[Naming](doc/design/Code-Style.md#naming)
  - [Grids, cells and coordinate frames](doc/design/Code-Style.md#grids-cells-and-coordinate-frames)
- <a id="declarations-and-definitions"></a>[Declarations and definitions](doc/design/Code-Style.md#declarations-and-definitions)
- <a id="include-order"></a>[Include order](doc/design/Code-Style.md#include-order)
- <a id="formatting"></a>[Formatting](doc/design/Code-Style.md#formatting)
- <a id="division"></a>[Division](doc/design/Code-Style.md#division)
- <a id="comments"></a>[Comments](doc/design/Code-Style.md#comments)
