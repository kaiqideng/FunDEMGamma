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
| State output cadence | Every 125 steps, including step 0 (5 ms) |

The density, loading direction, damping law and beam stiffness definitions follow the prior FunDEM fiber case. The time step follows the FunDEMBeta FiberTest. Sphere contact stiffness is set to zero. After the tip load is applied, the damping force is \( -0.1\,|\mathbf F|\,\hat{\mathbf v} \), with the corresponding torque term based on angular velocity.

The displacement is the last sphere's Z coordinate relative to its step-zero coordinate. The plot includes the instantaneous Euler–Bernoulli static reference \(F(t)L^3/(3EI)\), with \(I=\pi D^4/64\). At the full force the reference is 8.4882636 mm.

## Run and plot

From the FunDEMGamma root, configure with HDF5 headers and libraries available and build the case.

~~~sh
cmake --preset wsl-debug
cmake --build --preset wsl-debug --target bondCantilever
case_bin=../.build/FunDEMGamma/wsl-debug/validation/bondCantilever/bondCantilever
run_dir=$(mktemp -d /tmp/fundem-bond-cantilever.XXXXXX)

"$case_bin" "$run_dir"
"$case_bin" --extract "$run_dir/state" "$run_dir/tipDisplacement.csv"
gnuplot -c validation/bondCantilever/plotTipDisplacement.gp \
  "$run_dir/tipDisplacement.csv" "$run_dir/tipDisplacement.png"
~~~

The extraction command reads the saved step, time and sphere positions from `state/step_<step>/spheres.h5`. It checks the fixed center and compares the final displacement with the static reference.

## Recorded result

The CPU `DEMSolver` produced 2,001 State snapshots. The free-end displacement at 1 s was +8.518032 mm. The peak sampled displacement was +8.610080 mm at 1.010 s. At 10 s the displacement was +8.488224 mm, compared with +8.488264 mm for the static reference.
