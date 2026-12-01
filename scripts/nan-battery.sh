#!/usr/bin/env bash
# ПРИЁМКА ДЕТЕКТОРА НЕЧИСЕЛ (`VF_NAN_TRACE=1`).
#
# Гоняет шесть сцен по 200 тактов и печатает, СКОЛЬКО РАЗ детектор поймал
# NaN/inf за прогон. Приёмка — ноль в каждой строке.
#
# Зачем два режима подшагов. Дефолт проб (10 подшагов × 18 итераций) — это
# режим ИЗМЕРЕНИЙ, а игра живёт на 2×50 (решение владельца, см.
# references/contact-solver-and-penetration.md). Нечисло в контакте ловилось
# ТОЛЬКО на 2×50: при десяти подшагах шаг позы вчетверо короче, и вырожденная
# точка не успевала выйти за допуск. Поэтому обе колонки обязательны.
#
#   scripts/nan-battery.sh [outdir]
#   VF_SHADERS=$(nix build .#spirv --print-out-paths --no-link) scripts/nan-battery.sh
set -u
cd "$(dirname "$0")/.."
[ -f ./.probe-env.sh ] && . ./.probe-env.sh
: "${VF_SHADERS:?нужен VF_SHADERS (nix build .#spirv -o shaders/spv-out)}"
P="${P:-./target/release/examples}"
out="${1:-/tmp/nan}"
mkdir -p "$out"
export VF_NAN_TRACE=1

run() { # имя сцены, sub, it
  local sc="$1" sub="$2" it="$3" log="$out/$1-$2x$3.log"
  case "$sc" in
    under_shard)
      VF_SUB="$sub" VF_IT="$it" VF_TICKS=200 "$P/probe_under_shard" >"$log" 2>&1 ;;
    *)
      VF_SUB="$sub" VF_IT="$it" VF_TICKS=200 VF_N=45 VF_SCENES="$sc" \
        "$P/probe_pen_scenes" >"$log" 2>&1 ;;
  esac
  local n
  n=$(rg -c '^\[nan\]' "$log" 2>/dev/null || true)
  n=${n:-0}
  local summary
  summary=$(rg --no-filename 'ИТОГ' "$log" | tail -1)
  printf '%-12s %-6s подшагов %s×%-3s · сообщений детектора %s · %s\n' \
    "$sc" "$( [ "$n" = 0 ] && echo OK || echo 'ЕСТЬ NaN' )" "$sub" "$it" "$n" "$summary"
}

echo "детектор нечисел: 200 тактов на сцену · шейдеры $VF_SHADERS"
for reg in "10 18" "2 50" "8 50"; do
  # shellcheck disable=SC2086
  set -- $reg
  for sc in sink heap pile50 fast under_shard shoot; do
    run "$sc" "$1" "$2"
  done
done
