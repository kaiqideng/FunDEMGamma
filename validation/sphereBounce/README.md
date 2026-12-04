# Tutorial 3 · 小球弹性反弹

小球在重力作用下从静止释放，撞击固定水平面后弹性反弹。输入取自 [MercuryDPM Tutorial 3 源码](https://tiplath.github.io/docs.mercurydpm.github.io/de/dbe/Tcodes.html#T3code)。

| 参数 | 值 |
| --- | --- |
| 球半径 | 0.005 m |
| 球密度 | 2500 kg/m³ |
| 初始球心 | (0.25, 0.25, 0.5) m |
| 初始线速度和角速度 | 0 |
| 计算域 | 各轴 0–0.5 m |
| 重力 | (0, 0, −9.81) m/s² |
| 底面 | z = 0，固定 |
| 接触 | 无阻尼、无摩擦的线性法向弹簧，恢复系数为 1 |
| 法向刚度 | 258.385639 N/m |
| 时间步和时长 | 0.0001 s × 20,000 步，共 2 s |

教程用 5 ms 和两个等质量球的等效质量标定刚度。本例保留该刚度，底面用覆盖球轨迹的固定 Level Set 平面表示。Gamma 的普通材料表需要杨氏模量与泊松比，因此分别设为 10 MPa 与 0.25；本例的法向力直接使用表中的线性刚度。

## Run and plot

Run these commands from the FunDEMGamma root with HDF5 headers and libraries available at CMake configure time. Use a new output directory for each run.

~~~sh
cmake --preset wsl-debug
cmake --build --preset wsl-debug --target sphereBounce
case_bin=../.build/FunDEMGamma/wsl-debug/validation/sphereBounce/sphereBounce
run_dir=$(mktemp -d /tmp/fundem-sphere-bounce.XXXXXX)

"$case_bin" "$run_dir"
"$case_bin" --extract "$run_dir/state/init_000001_step_000000000000" "$run_dir/kineticEnergy.csv"
gnuplot -c validation/sphereBounce/plotKineticEnergy.gp \
  "$run_dir/kineticEnergy.csv" "$run_dir/kineticEnergy.png"
~~~

The CPU Solver writes native HDF5 State snapshots at steps 0 through 20,000. The extraction command can also be run on the same initialization directory later. It reads the sphere's inverse mass from `model/spheres.h5`, and the time, full-step velocity, height, and vertical force from each `step_*/spheres.h5`. The sphere–wall contact count comes from `sphere_level_set_contact_ranges.h5`. The CSV reports kinetic energy as `0.5 * |velocity|^2 / inverse_mass`. The centered impact leaves angular velocity zero.

Extraction verifies the saved step and time, the analytical descent before first impact, the linear normal force, and the first rebound height. Gnuplot saves the energy and sphere height curves together as a PNG.

The CPU run produced 20,001 State samples and three impacts. First contact occurred at step 3177 (0.3177 s), first separation at step 3248 (0.3248 s), and the first rebound reached 0.499987838 m. The State-derived CSV matched the previous callback-derived CSV byte for byte.

The commands above save the generated CSV and PNG in the run directory.
