#!/bin/bash
# Wall time and peak memory of catalog.paint_sources, one fresh process per case.
# Usage (from the repository root, inside validation/slurm/run.sh with 16 CPUs): bash validation/bench_catalog.sh
# Writes validation/results/bench_catalog.jsonl.
set -euo pipefail
out=validation/results/bench_catalog.jsonl
: > "$out"
run() { python -u validation/bench_catalog.py --nthreads 16 "$@" | tail -n 1 | tee -a "$out"; }

for n in 1000000 10000000 100000000; do run --lmax 2048 --npts "$n" --dtype float64 --reduced-shear; done
run --lmax 2048 --npts 100000000 --dtype float64 --reduced-shear --block-size 16000000
run --lmax 2048 --npts 100000000 --dtype float32 --reduced-shear --block-size 16000000
for dt in float64 float32; do
    for n in 1000000 10000000 100000000; do run --lmax 8192 --npts "$n" --dtype "$dt" --reduced-shear; done
done
run --lmax 8192 --npts 100000000 --dtype float64 --reduced-shear --block-size 16000000
for bs in 8000000 16000000 32000000; do run --lmax 8192 --npts 100000000 --dtype float32 --reduced-shear --block-size "$bs"; done
for dt in float32 float64; do
    run --lmax 8192 --npts 140000000 --dtype "$dt" --nbins 4 --reduced-shear
    run --lmax 8192 --npts 140000000 --dtype "$dt" --nbins 4
done
