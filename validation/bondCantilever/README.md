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

The bonds carry the entire load because the sphere contact stiffness is zero.
The case adds the tip load before applying global damping. The damping
force opposes the velocity and has magnitude 0.1 times the resultant
force magnitude. The damping torque similarly opposes angular velocity.
Each term vanishes when the corresponding velocity is zero.

The displacement is the change in the last sphere's Z coordinate from
step zero. The plot compares it with the static Euler–Bernoulli deflection
$F(t)L^3/(3EI)$, where $I=\pi D^4/64$. At full load the reference is
8.4882636 mm. The reference assumes small deflections and neglects
shear deformation and inertia. The simulated beam can overshoot the
static displacement as the load reaches its plateau. The 2% tolerance
applies only to the displacement at 10 s.

## Run and plot

Install the HDF5 development files and Gnuplot with Cairo support. Run these commands from the FunDEMGamma source directory.

~~~sh
build_dir=../.build/FunDEMGamma/bond-cantilever
cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFUNDEMGAMMA_ENABLE_CUDA=OFF -DFUNDEMGAMMA_BUILD_VALIDATIONS=ON
cmake --build "$build_dir" --target bondCantilever
run_dir=$(mktemp -d /tmp/fundem-bond-cantilever.XXXXXX) || exit 1
printf 'Results directory: %s\n' "$run_dir"

"$build_dir/validation/bondCantilever/bondCantilever" "$run_dir"
gnuplot -c validation/bondCantilever/plotTipDisplacement.gp \
  "$run_dir/time_series/tipDisplacement.csv" "$run_dir/tipDisplacement.png"
~~~

The load callback samples the free-end position and checks the fixed
center at each sample. The solver saves `checkpoint/restart.fstart` at
completion. The case then writes `time_series/tipDisplacement.csv` with
both displacements in meters and the applied force in newtons. Multiply
the displacement columns by 1,000 to compare them with the values below.

## Recorded result

The recorded CPU run sampled the free end 2,001 times. The displacement at 1 s was +8.518032 mm. The peak sampled displacement was +8.610080 mm at 1.010 s. At 10 s the displacement was +8.488224 mm, compared with +8.488264 mm for the static reference.
