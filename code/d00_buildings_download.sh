#!/bin/sh
# Overture buildings (release 2026-10-21.0) for urban Istanbul in 0.25 x 0.1 degree tiles, with retries.
cd "$(dirname "$0")/../data/raw/bld_tiles"
for x in 28.00 28.25 28.50 28.75 29.00 29.25; do
 for y in 40.80 40.90 41.00 41.10 41.20; do
  f="b_${x}_${y}.parquet"
  [ -s "$f" ] && continue
  x2=$(python -c "print(round($x+0.25,2))"); y2=$(python -c "print(round($y+0.1,2))")
  for t in 1 2 3 4; do
   overturemaps download --bbox $x,$y,$x2,$y2 -f geoparquet --type building -r 2026-10-21.0 -o "$f" >/dev/null 2>&1 && [ -s "$f" ] && break
   rm -f "$f"; sleep 20
  done
  echo "$f $(ls -la "$f" 2>/dev/null | awk '{print $5}')"
 done
done
echo finished
