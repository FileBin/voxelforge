#!/usr/bin/env bash
# ИНВАРИАНТ ДЕБАГГЕРА: включённая диагностика НЕ МЕНЯЕТ НИЧЕГО.
#
# Дебаггер — чистый наблюдатель. Если включение `VF_DBG=1` меняет позы,
# тайминг тактов или картинку — это дефект архитектуры, а не «мелочь».
# Скрипт ловит именно это: два прогона одного сценария (одинаковый сид,
# одинаковое число тактов) — с дебаггером и без, — позы обязаны совпасть
# БИТ-В-БИТ.
#
# ПОЧЕМУ СЦЕНАРИЙ ДЕТЕРМИНИРОВАННЫЙ. `atomicAdd` (счётчики пар/контактов)
# даёт недетерминированный порядок: два ОДИНАКОВЫХ прогона обычной падающей
# сцены расходятся уже на 20-м такте (проверено на RADV и на lavapipe). Гейт
# «бит-в-бит» имеет смысл только там, где движок сам детерминирован: здесь —
# тело в покое при выключенной гравитации и без CCD/раскола. Тот же путь такта
# (все стадии, публикация, запись кольца) при этом исполняется целиком.
#
# ЗАПУСК — ТОЛЬКО ЧЕРЕЗ scripts/headless-run.sh (вложенный sway, без окна на
# рабочем столе владельца) и на РЕАЛЬНОЙ видеокарте (RADV), не на lavapipe.
#
#   scripts/dbg-invariant.sh            # 300 тактов, два прогона
#   DBG_TICKS=600 scripts/dbg-invariant.sh
#
# Выход: 0 — инвариант держится, 5 — дебаггер влияет на мир.
set -u
cd "$(dirname "$0")/.." || exit 2

# sway живёт только в headless-девшелле — перезапуститься в нём, если его нет.
if ! command -v sway >/dev/null 2>&1; then
    exec nix develop .#headless --command bash "$0" "$@"
fi

TICKS="${DBG_TICKS:-300}"
SEED="${DBG_SEED:-8919}"
WORK="${DBG_WORK:-/tmp/dbg-invariant}"
rm -rf "$WORK"; mkdir -p "$WORK"

export VF_SHADERS="${VF_SHADERS:-}"
if [ ! -f "$VF_SHADERS/static_clamp.spv" ]; then
    VF_SHADERS=$(nix build .#spirv --print-out-paths --no-link 2>/dev/null | tail -1)
    export VF_SHADERS
fi
# Реальная карта: deprecated-алиас ICD в девшелле указывает на lavapipe и
# ВЫИГРЫВАЕТ у VK_DRIVER_FILES — снять его.
unset VK_ICD_FILENAMES
if [ -z "${VK_DRIVER_FILES:-}" ]; then
    export VK_DRIVER_FILES="$(ls /nix/store/*-mesa-*/share/vulkan/icd.d/radeon_icd.x86_64.json 2>/dev/null | tail -1)"
fi
# WLR_RENDERER=gl: пиксманный композитор не отдаёт поверхности ни одного
# формата Vulkan — окно не открывается вовсе.
export WLR_RENDERER="${WLR_RENDERER:-gl}"
# Детерминированный сценарий (см. шапку).
export VF_GRAVITY=0 VF_FRACTURE=0 VF_CCD=0

BIN="${DBG_BIN:-./target/release/voxelforge-live}"
[ -x "$BIN" ] || { echo "нет бинаря $BIN (собрать: cargo build --release --features live)" >&2; exit 2; }

run() { # $1 = имя прогона, $2 = 1|0 (дебаггер), $3 = файл лога поз
    VF_POSE_LOG="$3" VF_DBG="$2" VF_SEED="$SEED" \
        HEADLESS_CPUS="${DBG_CPUS:-0-11}" HEADLESS_SECONDS="${DBG_SECONDS:-1200}" \
        bash scripts/headless-run.sh "$BIN" "$TICKS" 0 >"$WORK/$1.out" 2>&1
    echo "$?"
}

a=$(run off 0 "$WORK/pose-off.log")
b=$(run on  1 "$WORK/pose-on.log")

echo "прогоны: без дебаггера exit=$a, с дебаггером exit=$b"
[ "$a" = "0" ] && [ "$b" = "0" ] || { echo "ОШИБКА: прогон упал, инвариант не проверен" >&2; exit 3; }

# ИНВАРИАНТ ПАР: КАЖДАЯ пара в трассе обязана удовлетворять оболочке на СВОЁМ
# такте. Дебаггер пишет это числом в строке такта (`PAIR_VIOL` — пара, прошедшая
# сферой, то есть без теста плоскостями; `PAIR_STALE` — слот пары занят другим
# телом). Оба обязаны быть нулём: иначе пара на экране относится не к тем телам
# или к невыполненному тесту, и любой визуальный спор недоказуем.
vlines=$(grep -c "PAIR_VIOL 0 · PAIR_STALE 0" "$WORK/on.out" || true)
bad=$(grep -c -e "PAIR_VIOL [1-9]" -e "PAIR_STALE [1-9]" "$WORK/on.out" || true)
echo "инвариант пар: тактов с 'PAIR_VIOL 0 · PAIR_STALE 0' = $vlines, нарушений = $bad"
if [ "$bad" != "0" ]; then
    echo "НАРУШЕНИЕ: пара в трассе без теста плоскостями или с подменённым слотом" >&2
    grep -e "PAIR_VIOL [1-9]" -e "PAIR_STALE [1-9]" "$WORK/on.out" | head -5 >&2
    exit 6
fi

# Позы: строки вида "T <такт> ..." — сравниваем байты целиком, без допусков.
# ВАЖНО: `cmp` в этой среде — Go-реализация u-root, которая на РАЗНЫХ файлах
# всё равно возвращает 0 (проверено). Сравнение — `diff -q`.
if diff -q "$WORK/pose-off.log" "$WORK/pose-on.log" >/dev/null; then
    echo "ИНВАРИАНТ: позы совпали бит-в-бит ($TICKS тактов, сид $SEED)"
    exit 0
fi

echo "НАРУШЕНИЕ: дебаггер меняет мир" >&2
diff "$WORK/pose-off.log" "$WORK/pose-on.log" | head -20 >&2
echo "логи: $WORK/pose-off.log · $WORK/pose-on.log" >&2
exit 5
