# FunDEMGamma performance notes

## Development benchmark for sphere-pair caching

The sphere-pair Verlet candidate cache was measured in a development checkout.
The public baseline uses a spatial grid and performs a direct sphere-pair
search each step. The cached variant stores candidates within the contact
distance plus a skin and checks them against the current positions each step.
It rebuilds the grid and candidate table when any sphere center moves at
least half the skin from its position at the last rebuild.

Each paired run started from the same dense, triply periodic packing of
55,296 spheres of diameter 5 mm. The time step was 10 µs and the cache skin
was 0.5 mm. After 250 warm-up steps, 300 steps were timed. The CPU was an
Intel Core i5-14600K with 16 OpenMP threads. The GPU was an NVIDIA GeForce
RTX 5060. Whole-step timings exclude setup, warm-up, final download and file
output. The GPU timing includes completion of the timed CUDA work.

| Environment | Timed work | Direct search (ms/step) | Cached search (ms/step) | Time reduction |
| --- | --- | ---: | ---: | ---: |
| WSL CPU | Sphere-pair search | 22.18 | 15.94 | 28.2% |
| WSL CPU | Sphere-pair search and sphere grid update | 23.92 | 15.94 | 33.4% |
| WSL CPU | Whole step | 43.80 | 36.26 | 17.2% |
| Windows CPU | Whole step | 33.11 | 24.80 | 25.1% |
| Windows GPU | Whole step | 6.74 | 3.85 | 42.9% |

All 331,735 final contact pairs matched within each backend's direct and
cached runs. The largest measured difference in the normal force magnitude
was approximately 5.2 × 10⁻¹² N.

The WSL CPU run reused the cache throughout its 300 measured steps.
Frequent rebuilds reduce the achievable speedup. The GPU test measured whole
steps. These results describe sphere-pair caching in this workload. The
[Configuration API](Configuration.md) documents the public solver interface.
