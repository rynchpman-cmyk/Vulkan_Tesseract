#!/usr/bin/env bash
# Horizon-formation ladder (Xie & Prasad 2609.11819 test). Serial: one Vulkan process at a time.
cd "$(dirname "$0")"
PY=.venv-slang/Scripts/python
mkdir -p runs/formation
run() { # N
  n=$1; steps=$(( 32 * n / 12 ))       # dt = 0.12/N -> t_end = 0.32
  obs=$(( 2 * n / 12 ))                # forward observation every 0.02
  h=$($PY -c "print(3.0/$n)"); pm=$($PY -c "print(0.35/$h)"); bm=$($PY -c "print(0.38/$h)")
  echo "=== n$n start $(date +%T) steps=$steps"
  $PY run_vulkan_puncture_mots.py --cartoon --resolution $n --precision fp64 --steps $steps \
    --observation-cadence $obs --checkpoint-cadence $steps --frame-cadence 1 --frame-window 0.14 0.32 \
    --mask-cells $pm --boundary-mask-cells $bm --output-directory runs/formation/n$n > runs/formation/n$n.log 2>&1
  echo "=== n$n exit $? $(date +%T)"
}
run 120
run 96
run 144
run 192
