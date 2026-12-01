#!/usr/bin/env bash
# Батарея приёмки: формы в покое (IT 20/50), опрокидывание, столб, кладка, куча.
#   scripts/accept-battery.sh <outdir> [ENV=…]…
# Каждый аргумент ENV=… — отдельная конфигурация (A/B).
set -u
cd "$(dirname "$0")/.."
# Локальные пути среды (SPIR-V, ICD lavapipe): .probe-env.sh не в репозитории —
# он машинный. Нужен VF_SHADERS (например, `nix build .#spirv`).
[ -f ./.probe-env.sh ] && . ./.probe-env.sh
: "${VF_SHADERS:?нужен VF_SHADERS (см. docs/agents/environment.md)}"
out="${1:-/tmp/acc}"; shift || true
mkdir -p "$out"
CONFIGS=("DEFAULT=")
if [ "$#" -gt 0 ]; then CONFIGS=("$@"); fi

for cfg in "${CONFIGS[@]}"; do
  tag=${cfg%%=*}; envs=${cfg#*=}
  {
    for it in 20 50; do
      for s in shard plate wedge cube; do
        VF_TAIL=100 VF_SHAPE=$s VF_IT=$it VF_TICKS=200 VF_EVERY=100 \
          env $envs "$P/probe_rest_ball" >"$out/rest_${s}_it${it}_${tag}.log" 2>&1
        echo "rest $s IT=$it [$tag] $(rg --no-filename 'ХВОСТ' "$out/rest_${s}_it${it}_${tag}.log" | tail -1)"
      done
    done
    env $envs VF_TICKS=60 "$P/probe_rot_split" >"$out/tip_${tag}.log" 2>&1
    echo "[$tag] $(rg --no-filename 'ИТОГ' "$out/tip_${tag}.log" | tail -1)"
    env $envs VF_SCENES=stack VF_TICKS=120 "$P/probe_pen_scenes" >"$out/stack_${tag}.log" 2>&1
    echo "[$tag] $(rg --no-filename 'ИТОГ столб' "$out/stack_${tag}.log" | tail -1)"
    env $envs VF_SCENES=heap VF_TICKS=160 VF_N=45 "$P/probe_pen_scenes" >"$out/heap_${tag}.log" 2>&1
    echo "[$tag] $(rg --no-filename 'ИТОГ кладка' "$out/heap_${tag}.log" | tail -1)"
    env $envs VF_TICKS=200 "$P/probe_pile_rest" >"$out/pile_${tag}.log" 2>&1
    echo "[$tag] $(rg --no-filename 'ИТОГ куча' "$out/pile_${tag}.log" | tail -1)"
  } >>"$out/summary.txt" 2>&1
  echo "конфиг $tag готов" >>"$out/summary.txt"
done
echo DONE >>"$out/summary.txt"
