#!/usr/bin/env bash
# Раскладка панели F7 без Vulkan и без окна: перенос строк по словам и
# ФИКСИРОВАННЫЙ прямоугольник панели (не зависящий от чисел в HUD).
#
#   scripts/ui-layout-test.sh
#
# Выход: 0 — все проверки прошли, 1 — провал (печатает, что именно).
set -u
cd "$(dirname "$0")/.." || exit 2

CC="${CC:-cc}"
if ! command -v "$CC" >/dev/null 2>&1; then
    exec nix shell nixpkgs#gcc --command bash "$0" "$@"
fi

OUT="${TMPDIR:-/tmp}/vf_textwrap_test"
"$CC" -O2 -std=c11 -Wall -Wextra -I c c/vf_textwrap_test.c -o "$OUT" || exit 2
"$OUT"
