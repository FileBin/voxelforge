#!/usr/bin/env bash
# Приёмка «покой без сна»: все формы, два числа итераций. Печатает только ИТОГ.
set -u
cd /home/filebin/.hermes/cache/scratch/vf-s2inert
export VF_SHADERS=$PWD/shaders/spv-out
for shape in ball cube plate shard wedge; do
  for it in 20 50; do
    echo "=== $shape IT=$it ==="
    VF_SHAPE=$shape VF_IT=$it VF_TICKS=${TICKS:-200} VF_EVERY=100 VF_MODE=rest \
      nix develop .#headless --command bash -c \
      "VF_SHADERS=$VF_SHADERS VF_SHAPE=$shape VF_IT=$it VF_TICKS=${TICKS:-200} VF_EVERY=100 VF_MODE=rest ./target/release/examples/probe_rest_ball" 2>&1 \
      | rg "^(ФОРМА|  ИТОГ)|такт  ?(1|50|100|150|200) " 
  done
done
