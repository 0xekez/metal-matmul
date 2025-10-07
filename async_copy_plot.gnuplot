set terminal svg enhanced

color="#000000"

unset border
set border lc rgb color
set key textcolor rgb color
set xlabel textcolor rgb color
set ylabel textcolor rgb color

set xtics nomirror
set ytics nomirror

set xlabel "Cooperating SIMD Groups →"
set ylabel "Time (Microseconds) →"
set key off

plot "async_copy_measurements.csv" using 1:($2*1e6) with linespoints lw 2 linetype 6 lc rgb color