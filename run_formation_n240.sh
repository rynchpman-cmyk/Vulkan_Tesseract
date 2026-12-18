#!/usr/bin/env bash
# Fourth grid for the native-finder t* convergence check. One Vulkan process.
cd "$(dirname "$0")"
PY=.venv-slang/Scripts/python
n=240; steps=420   # dt = 0.12/N = 5e-4 -> t_end = 0.21
h=$($PY -c "print(3.0/$n)"); pm=$($PY -c "print(0.35/$h)"); bm=$($PY -c "print(0.38/$h)")
echo "=== n$n start $(date +%T)"
$PY run_vulkan_puncture_mots.py --cartoon --resolution $n --precision fp64 --steps $steps \
  --observation-cadence 40 --checkpoint-cadence $steps --frame-cadence 1 --frame-window 0.14 0.21 \
  --mask-cells $pm --boundary-mask-cells $bm --output-directory runs/formation/n$n > runs/formation/n$n.log 2>&1
echo "=== n$n exit $? $(date +%T)"
$PY -B formation_track.py runs/formation/n$n --finder cartoon --degree 24 --t-max 0.21 \
  --seed-from runs/formation/n192/formation_native.json --out runs/formation/n$n/formation_native.json \
  > runs/formation/n${n}_native.log 2>&1
echo "=== track exit $? $(date +%T)"
