#!/usr/bin/env bash
# probe_tip: призма на ребре (z45 x7), IT=50 — «до» на исходных шейдерах и
# «после» на текущих. Пишет логи в $1 и печатает ИТОГ-строки.
#   scripts/tip-ab.sh /tmp/tipspv <spv-до> <spv-после>
set -u
cd "$(dirname "$0")/.."
# Локальные пути среды (SPIR-V, ICD lavapipe): .probe-env.sh не в репозитории —
# он машинный. Нужен VF_SHADERS (например, `nix build .#spirv`).
[ -f ./.probe-env.sh ] && . ./.probe-env.sh
: "${VF_SHADERS:?нужен VF_SHADERS (см. docs/agents/environment.md)}"
out="${1:-/tmp/tipspv}"; mkdir -p "$out"
BEFORE="${2:?нужен SPV до}"
AFTER="${3:?нужен SPV после}"
for pair in "before:$BEFORE" "after:$AFTER"; do
  tag=${pair%%:*}; spv=${pair#*:}
  for it in 50; do
    VF_SHADERS=$spv VF_SHAPE=prism VF_IT=$it VF_TICKS=120 VF_EVERY=40 \
      timeout 900 "$P/probe_tip" >"$out/${tag}_it${it}.log" 2>&1
    echo "$tag IT=$it: $(rg --no-filename 'ИТОГ' "$out/${tag}_it${it}.log" | tail -1)" >>"$out/summary.txt"
    rg --no-filename 'такт' "$out/${tag}_it${it}.log" | tail -3 >>"$out/summary.txt"
  done
done
echo DONE >>"$out/summary.txt"
