# Bonded cantilever

Eleven spheres lie along X with 0.4 m center spacing. The center-to-center span is 4 m. The first sphere is fixed in translation and rotation, and ten elastic bonds connect consecutive spheres.

| Parameter | Value |
| --- | --- |
| Sphere diameter and density | 0.4 m and 7800 kg/m³ |
| Circular bond diameter | 0.4 m |
| Bond Young's modulus and Poisson ratio | 200 GPa and 0.3 |
| Gravity | Zero |
| Tip force | Linear ramp from 0 to +100 kN in Z over 0–1 s, then held to 10 s |
| Global damping coefficient | 0.1 |
| Time step and duration | 40 µs × 250,000 steps = 10 s |
| Tip displacement sampling | Every 125 steps, including step 0 (5 ms) |

The bonds carry the entire load because the sphere contact stiffness is zero. At each step, the solver adds the tip load before applying global damping. For a moving sphere, the damping force is \( -0.1\,|\mathbf F|\,\hat{\mathbf v} \). The damping torque uses the resultant torque magnitude and the direction of angular velocity. Each damping term vanishes when its corresponding velocity is zero.

The displacement is the last sphere's Z coordinate relative to its step-zero coordinate. The plot includes the instantaneous Euler–Bernoulli static reference \(F(t)L^3/(3EI)\), with \(I=\pi D^4/64\). At the full force the reference is 8.4882636 mm.

## Run and plot

Install the HDF5 development files and Gnuplot with Cairo support. Run these commands from the FunDEMGamma source directory.

~~~sh
build_dir=../.build/FunDEMGamma/bond-cantilever
cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFUNDEMGAMMA_ENABLE_CUDA=OFF -DFUNDEMGAMMA_BUILD_VALIDATIONS=ON
cmake --build "$build_dir" --target bondCantilever
run_dir=$(mktemp -d /tmp/fundem-bond-cantilever.XXXXXX)

"$build_dir/validation/bondCantilever/bondCantilever" "$run_dir"
gnuplot -c validation/bondCantilever/plotTipDisplacement.gp \
  "$run_dir/tipDisplacement.csv" "$run_dir/tipDisplacement.png"
~~~

The solver samples the free-end position in the load callback and writes
`tipDisplacement.csv` alongside the final `restart.fstart`. The callback checks
the fixed center, and the validation compares the final displacement with
the static reference.

## Recorded result

The recorded CPU run sampled the free end 2,001 times. The displacement at 1 s was +8.518032 mm. The peak sampled displacement was +8.610080 mm at 1.010 s. At 10 s the displacement was +8.488224 mm, compared with +8.488264 mm for the static reference.
