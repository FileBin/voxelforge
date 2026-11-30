#!/usr/bin/env bash
# Запуск пробы/бинаря с ЧИСТЫМ окружением: все унаследованные VF_* снимаются
# (иначе, например, VF_CCD=0 молча выключает CCD и замер врёт), затем
# выставляются только заданные здесь.
#
#   bash scripts/clean-run.sh <binary> [args...]      (VF_PERF=1 по умолчанию)
set -u
SPV=${SPV:-}
BIN=$1
shift
mapfile -t KEEP < <(env | grep -v '^VF_' || true)
exec env -i "${KEEP[@]}" \
  VF_PERF=${VF_PERF:-1} \
  ${SPV:+VF_SHADERS=$SPV} \
  ${VK_ICD_FILENAMES:+VK_ICD_FILENAMES=$VK_ICD_FILENAMES} \
  "$BIN" "$@"
