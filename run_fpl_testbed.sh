#!/usr/bin/env bash
# ForgePlotLib test bed. Runs serially: one Vulkan process at a time.
# Matched-mask ladder: puncture mask 0.35, boundary mask 0.38 at every N (as in CARTOON_PRECISION.md).
cd "$(dirname "$0")"
mkdir -p runs/fpl_testbed
PY=.venv-slang/Scripts/python
run() { # name N precision steps obs frame
  h=$($PY -c "print(3.0/$2)")
  pm=$($PY -c "print(0.35/$h)"); bm=$($PY -c "print(0.38/$h)")
  echo "=== $1 start $(date +%T) mask_cells=$pm boundary_cells=$bm"
  $PY run_vulkan_puncture_mots.py --cartoon --resolution $2 --precision $3 --steps $4 \
    --observation-cadence $5 --frame-cadence $6 --checkpoint-cadence $4 \
    --mask-cells $pm --boundary-mask-cells $bm \
    --output-directory runs/fpl_testbed/$1 > runs/fpl_testbed/$1.log 2>&1
  echo "=== $1 exit $? $(date +%T)"
}
run m_n096_fp64  96 fp64 400 40 8
run m_n120_fp64 120 fp64 500 50 10
run m_n144_fp64 144 fp64 600 60 12
run m_n120_fp32 120 fp32 500 50 10
