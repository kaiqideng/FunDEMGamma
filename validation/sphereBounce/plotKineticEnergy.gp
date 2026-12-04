# Usage: gnuplot -c plotKineticEnergy.gp DATA.csv FIGURE.png
if (ARGC != 2) exit error "Expected the CSV and PNG paths."

set terminal pngcairo size 1440,1020 enhanced font "DejaVu Sans,17"
set encoding utf8
set output ARG2
set datafile separator ","
set datafile columnheaders

set style line 1 linecolor rgb "#146B8B" linewidth 4
set style line 2 linecolor rgb "#9D521E" linewidth 4
set style line 3 linecolor rgb "#6B7580" linewidth 1.5 dashtype 2
set border 3 linewidth 1.15 linecolor rgb "#45525E"
set tics nomirror out
set grid ytics back linecolor rgb "#DFE7ED"
set xrange [0:2]
set xtics 0.25

set multiplot title "MercuryDPM Tutorial 3 · Elastic sphere rebound" font "DejaVu Sans,25"
set lmargin at screen 0.14
set rmargin at screen 0.96

set label 1 "FunDEMGamma State  |  Δt = 10^{-4} s  |  Restitution = 1" at screen 0.14,0.906 front \
    font "DejaVu Sans,14" textcolor rgb "#45525E"
set bmargin at screen 0.51
set tmargin at screen 0.87
set format x ""
set yrange [0:7]
set ytics 1
set ylabel "Kinetic energy (mJ)"
unset key
plot ARG1 using 2:($5*1000) with lines linestyle 1

unset label 1
set bmargin at screen 0.13
set tmargin at screen 0.43
set format x "%g"
set yrange [-0.025:0.55]
set ytics 0.1
set xlabel "Time (s)"
set ylabel "Sphere center height (m)"
set key at graph 0.98,0.96 right top font "DejaVu Sans,13"
plot ARG1 using 2:3 with lines linestyle 2 notitle, \
     0.005 with lines linestyle 3 title "First-touch height (5 mm)"

unset multiplot
unset output
