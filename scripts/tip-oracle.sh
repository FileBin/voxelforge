#!/usr/bin/env bash
# ОРАКУЛ «остриё»: один и тот же набор прогонов ДО и ПОСЛЕ правки.
#   scripts/tip-oracle.sh logs/base
# Пишет по файлу на прогон и сводку `summary.txt` (только ИТОГ-строки).
set -u
cd "$(dirname "$0")/.."
out="${1:?укажите каталог}"
mkdir -p "$out"
export VF_SHADERS="${VF_SHADERS:-shaders/spv-out}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/nix/store/nc0hbgkzl5lqjg8rp9inyzb4ix5113v1-mesa-26.3.1/share/vulkan/icd.d/lvp_icd.x86_64.json}"
P=./target/release/examples

run() { # run <тег> <проба> <env…>
  local tag="$1" bin="$2"; shift 2
  env "$@" "$P/$bin" >"$out/$tag.log" 2>&1
  echo "  $tag → $(grep -c -e ИТОГ "$out/$tag.log") строк ИТОГ"
}

SHAPES="ball cube plate shard wedge rdshard"
for s in $SHAPES; do
  run "${s}_rest120" probe_rest_ball VF_SHAPE=$s VF_MODE=rest VF_TICKS=120 VF_EVERY=40 VF_SPIN=4 VF_SPIN_AXIS=y
  run "${s}_rest240" probe_rest_ball VF_SHAPE=$s VF_MODE=rest VF_TICKS=240 VF_EVERY=240
  run "${s}_spin50" probe_rest_ball VF_SHAPE=$s VF_MODE=rest VF_TICKS=50 VF_EVERY=50 VF_SPIN=6 VF_SPIN_AXIS=x
  run "${s}_impact" probe_rest_ball VF_SHAPE=$s VF_MODE=impact VF_SPEEDS=5,10,26 VF_DROP_H=0.05
  run "${s}_tilt10" probe_rest_ball VF_SHAPE=$s VF_MODE=rest VF_TICKS=120 VF_EVERY=60 VF_SPIN=4 VF_TILT=10
  run "${s}_tip15" probe_rest_ball VF_SHAPE=$s VF_MODE=impact VF_SPEEDS=5,10 VF_DROP_H=0.03 VF_TILT=15 VF_TILTX=8
done
run pen_heap probe_pen_scenes VF_SCENES=heap VF_N=45 VF_TICKS=120
run pen_pile50 probe_pen_scenes VF_SCENES=pile50 VF_TICKS=120
run pen_plate probe_pen_scenes VF_SCENES=plate VF_TICKS=120
run pen_fast probe_pen_scenes VF_SCENES=fast VF_TICKS=60
run under_shard probe_under_shard VF_TICKS=60
# rest200 — вне сравнения: probe_settle_pen на 260 тактах роняет слот
# (спящее тело читается как pos=−400 м); это ДО правки и ПОСЛЕ одинаково.
{
  echo "=== оракул $out (git $(git rev-parse --short HEAD), грязь: $(git status --porcelain | wc -l)) ==="
  for f in "$out"/*.log; do
    echo "--- $(basename "$f" .log)"
    grep -e "ИТОГ" -e "кладка" -e "плита" -e "макс" -e "проник" -e "удар" -e "раскалыв" "$f" | grep -v -e "^$" || true
  done
} >"$out/summary.txt"
echo "сводка: $out/summary.txt ($(wc -l <"$out/summary.txt") строк)"
