#!/usr/bin/env bash
# A/B позиционной коррекции и bias на четырёх наборах чисел.
#   scripts/ab-battery.sh <outdir>
set -u
cd "$(dirname "$0")/.."
# Локальные пути среды (SPIR-V, ICD lavapipe): .probe-env.sh не в репозитории —
# он машинный. Нужен VF_SHADERS (например, `nix build .#spirv`).
[ -f ./.probe-env.sh ] && . ./.probe-env.sh
: "${VF_SHADERS:?нужен VF_SHADERS (см. docs/agents/environment.md)}"
out="${1:-/tmp/ab}"; mkdir -p "$out"

CFGS=(
  "base:"
  "norot:VF_DEP_ROT=0"
  "nobias:VF_BIAS=0"
  "norot_nobias:VF_DEP_ROT=0 VF_BIAS=0"
)

tagcfg() { echo "$1" | tr ' ' '_' | tr -d ':'; }

for cfg in "${CFGS[@]}"; do
  tag=${cfg%%:*}; envs=${cfg#*:}
  # 1) осколок и пластина в покое, IT=20/50, хвост с 100-го
  for it in 20 50; do
    for s in shard plate; do
      VF_TAIL=100 VF_SHAPE=$s VF_IT=$it VF_TICKS=200 VF_EVERY=50 \
        env $envs "$P/probe_rest_ball" >"$out/rest_${s}_it${it}_${tag}.log" 2>&1
      echo "rest $s IT=$it $tag: $(grep -h 'ХВОСТ' "$out/rest_${s}_it${it}_${tag}.log" | tail -1)" >>"$out/summary.txt"
    done
  done
  # 2) призма на ребре: опрокидывание
  env $envs VF_TICKS=60 "$P/probe_rot_split" >"$out/tip_${tag}.log" 2>&1
  grep -h 'ИТОГ\|ВКЛАД' "$out/tip_${tag}.log" >>"$out/summary.txt"
  sed -i "s|^|  [$tag] |" /dev/null 2>/dev/null || true
  # 3) столб 8 и кладка 45 (просадка — то, ради чего bias)
  env $envs VF_SCENES=stack VF_TICKS=120 VF_N=45 "$P/probe_pen_scenes" >"$out/stack_${tag}.log" 2>&1
  echo "[$tag] $(grep -h 'ИТОГ столб' "$out/stack_${tag}.log" | tail -1)" >>"$out/summary.txt"
  env $envs VF_SCENES=heap VF_TICKS=160 VF_N=45 "$P/probe_pen_scenes" >"$out/heap_${tag}.log" 2>&1
  echo "[$tag] $(grep -h 'ИТОГ кладка' "$out/heap_${tag}.log" | tail -1)" >>"$out/summary.txt"
  # 4) куча 45 + шар: покой (сон выкл, 200 тактов)
  env $envs VF_TICKS=200 "$P/probe_pile_rest" >"$out/pile_${tag}.log" 2>&1
  echo "[$tag] $(grep -h 'ИТОГ куча' "$out/pile_${tag}.log" | tail -1)" >>"$out/summary.txt"
done
echo DONE >>"$out/summary.txt"
