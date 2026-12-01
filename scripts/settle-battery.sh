#!/usr/bin/env bash
# Прогон probe_rest_ball по формам/IT/конфигам в фоне, логи в $OUT.
#   scripts/settle-battery.sh <outdir> [ticks] [shapes...]
set -u
cd "$(dirname "$0")/.."
# Локальные пути среды (SPIR-V, ICD lavapipe): .probe-env.sh не в репозитории —
# он машинный. Нужен VF_SHADERS (например, `nix build .#spirv`).
[ -f ./.probe-env.sh ] && . ./.probe-env.sh
: "${VF_SHADERS:?нужен VF_SHADERS (см. docs/agents/environment.md)}"
out="${1:-/tmp/settle}"; ticks="${2:-200}"; shift 2 || true
shapes="${*:-shard plate wedge cube ball}"
mkdir -p "$out"
for it in 20 50; do
  for s in $shapes; do
    for cfg in "rot:1" "norot:0"; do
      tag="${s}_it${it}_${cfg%%:*}"
      VF_TAIL=100 VF_SHAPE=$s VF_IT=$it VF_TICKS=$ticks VF_EVERY=50 \
        VF_DEP_ROT=${cfg##*:} "$P/probe_rest_ball" >"$out/$tag.log" 2>&1
      echo "$tag: $(grep -h 'ХВОСТ' "$out/$tag.log" | tail -1)"
    done
  done
done
