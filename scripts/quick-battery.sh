#!/usr/bin/env bash
# Быстрая приёмка (5 сцен) для подбора режима коррекции.
#   scripts/quick-battery.sh <outdir> [ENV=…]…
set -u
cd "$(dirname "$0")/.."
# Локальные пути среды (SPIR-V, ICD lavapipe): .probe-env.sh не в репозитории —
# он машинный. Нужен VF_SHADERS (например, `nix build .#spirv`).
[ -f ./.probe-env.sh ] && . ./.probe-env.sh
: "${VF_SHADERS:?нужен VF_SHADERS (см. docs/agents/environment.md)}"
out="${1:-/tmp/q}"; shift || true
mkdir -p "$out"
CONFIGS=("DEFAULT=")
if [ "$#" -gt 0 ]; then CONFIGS=("$@"); fi
for cfg in "${CONFIGS[@]}"; do
  tag=${cfg%%=*}; envs=${cfg#*=}
  {
    VF_TAIL=100 VF_SHAPE=shard VF_IT=20 VF_TICKS=200 VF_EVERY=100 \
      env $envs "$P/probe_rest_ball" >"$out/rest_shard20_${tag}.log" 2>&1
    echo "shard IT20 [$tag] $(rg --no-filename 'ХВОСТ' "$out/rest_shard20_${tag}.log" | tail -1)"
    VF_TAIL=100 VF_SHAPE=wedge VF_IT=50 VF_TICKS=200 VF_EVERY=100 \
      env $envs "$P/probe_rest_ball" >"$out/rest_wedge50_${tag}.log" 2>&1
    echo "wedge IT50 [$tag] $(rg --no-filename 'ХВОСТ' "$out/rest_wedge50_${tag}.log" | tail -1)"
    env $envs VF_TICKS=60 "$P/probe_rot_split" >"$out/tip_${tag}.log" 2>&1
    echo "tip [$tag] $(rg --no-filename 'ИТОГ' "$out/tip_${tag}.log" | tail -1)"
    env $envs VF_SCENES=heap VF_TICKS=160 VF_N=45 "$P/probe_pen_scenes" >"$out/heap_${tag}.log" 2>&1
    echo "heap [$tag] $(rg --no-filename 'ИТОГ кладка' "$out/heap_${tag}.log" | tail -1)"
    env $envs VF_TICKS=200 "$P/probe_pile_rest" >"$out/pile_${tag}.log" 2>&1
    echo "pile [$tag] $(rg --no-filename 'ИТОГ куча' "$out/pile_${tag}.log" | tail -1)"
    env $envs VF_SCENES=stack VF_TICKS=120 "$P/probe_pen_scenes" >"$out/stack_${tag}.log" 2>&1
    echo "stack [$tag] $(rg --no-filename 'ИТОГ столб' "$out/stack_${tag}.log" | tail -1)"
  } >>"$out/summary.txt" 2>&1
done
echo DONE >>"$out/summary.txt"
