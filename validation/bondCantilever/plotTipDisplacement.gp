# Usage: gnuplot -c plotTipDisplacement.gp DATA.csv FIGURE.png
if (ARGC != 2) exit error "Expected the CSV and PNG paths."

set terminal pngcairo size 1440,1020 enhanced font "DejaVu Sans,17"
set encoding utf8
set output ARG2
set datafile separator ","
set datafile columnheaders

set style line 1 linecolor rgb "#146B8B" linewidth 4
set style line 2 linecolor rgb "#AC5B27" linewidth 2.2 dashtype 2
set style line 3 linecolor rgb "#6B7580" linewidth 1.4 dashtype 2
set border 3 linewidth 1.15 linecolor rgb "#45525E"
set tics nomirror out
set grid ytics back linecolor rgb "#DFE7ED"
set xrange [0:10]
set xtics 1

set multiplot title "Bonded cantilever · Free-end Z displacement" font "DejaVu Sans,26"
set lmargin at screen 0.14
set rmargin at screen 0.96

set label 1 "11 spheres  |  4 m span  |  +100 kN at 1 s, held to 10 s  |  g = 0" at screen 0.14,0.904 front \
    font "DejaVu Sans,14" textcolor rgb "#45525E"
set bmargin at screen 0.52
set tmargin at screen 0.87
set format x ""
set yrange [-0.25:9.6]
set ytics 2
set ylabel "Tip Z displacement (mm)"
set key at graph 0.96,0.12 right bottom font "DejaVu Sans,14"
plot ARG1 using 2:($3*1e3) with lines linestyle 1 title "FunDEMGamma tip displacement", \
     ARG1 using 2:($5*1e3) with lines linestyle 2 title "Static beam reference"

unset key
unset label 1
set bmargin at screen 0.12
set tmargin at screen 0.43
set format x "%g"
set autoscale y
set ytics autofreq
set xlabel "Time (s)"
set ylabel "Displacement − reference (µm)"
plot 0 with lines linestyle 3, \
     ARG1 using 2:(($3-$5)*1e6) with lines linestyle 1 linewidth 2.6

unset multiplot
unset output
