#!/usr/bin/env bash
# Пересчёт координат мыши (точки окна -> пиксели образа) без Vulkan и без окна.
#
#   scripts/view-input-test.sh
#
# Зачем: на HiDPI/фракционном масштабе точка окна != пиксель образа, а луч
# выбора тела строится по размеру ОБРАЗА. Пересчёт обязан быть точным — иначе
# клик по телу снова «не выбирает тело». Здесь это число, а не глаза.
#
# Выход: 0 — все проверки прошли, 1 — провал (печатает, что именно).
set -u
cd "$(dirname "$0")/.." || exit 2

CC="${CC:-cc}"
if ! command -v "$CC" >/dev/null 2>&1; then
    exec nix shell nixpkgs#gcc --command bash "$0" "$@"
fi

OUT="${TMPDIR:-/tmp}/vf_input_map_test"
"$CC" -O2 -std=c11 -Wall -Wextra -I c c/vf_input_map_test.c -o "$OUT" -lm || exit 2
"$OUT"
