#!/usr/bin/env bash
# ТАБЛИЦА «ЦЕНА / ФИЗИКА ОТ ЧИСЛА ПОДШАГОВ».
#
# Гоняет одни и те же сцены `probe_pair_cost` при разном числе подшагов на такт
# и печатает только строки `PC|` (их разбирает человек или скрипт). Окружение
# ЧИСТОЕ: `env -i` с явным списком, потому что унаследованный VF_CCD=0 молча
# выключает CCD и замер врёт.
#
#   scripts/measure-substeps.sh                 # 8 6 4 3 2
#   SUBSTEPS_LIST="8 4" scripts/measure-substeps.sh
#
# Пишет в stdout; перенаправляйте в файл, прогон идёт минуты.
set -euo pipefail
cd "$(dirname "$0")/.."
SPV=${VF_SHADERS:-$(nix build .#spirv --print-out-paths --no-link 2>/dev/null | tail -1)}
ICD=/nix/store/nc0hbgkzl5lqjg8rp9inyzb4ix5113v1-mesa-26.3.1/share/vulkan/icd.d/lvp_icd.x86_64.json
BIN=target/release/examples/probe_pair_cost
SUBSTEPS_LIST=${SUBSTEPS_LIST:-8 6 4 3 2}

run() {
  # shellcheck disable=SC2086
  env -i PATH="$PATH" HOME="$HOME" \
    VK_ICD_FILENAMES=$ICD VF_SHADERS=$SPV VF_PERF=1 "$@" $BIN \
    2>/dev/null | sed -n 's/^\(PC|.*\)$/\1/p'
}

for S in $SUBSTEPS_LIST; do
  echo "=== подшагов $S ==="
  echo "-- rest: куча стоит 200 тактов"
  run PROBE_SUBSTEPS=$S PROBE_SCENE=rest
  echo "-- fly: шар 0/26/120/240 летит В СТОРОНУ"
  run PROBE_SUBSTEPS=$S PROBE_SCENE=fly PROBE_SPEEDS=0,26,120,240 PROBE_TICKS=6
  echo "-- impact: шар 26/60/120/240 В КУЧУ (раскол)"
  run PROBE_SUBSTEPS=$S PROBE_SCENE=impact PROBE_SPEEDS=26,60,120,240 VF_FRACTURE=1
done
