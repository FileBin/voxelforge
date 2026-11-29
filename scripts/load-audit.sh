#!/usr/bin/env bash
# Замер «сколько GPU занят нашими потоками» до и после ограничителя такта.
#
#   SPV=$(nix build .#spirv --print-out-paths --no-link) \
#     bash scripts/load-audit.sh [бинарник] [кадров] [тел]
#
# Один и тот же сценарий (lavapipe, headless-композитор, `--fill N`) прогоняется
# трижды: без ограничителя, с бюджетом такта и с фиксированным простоем GPU.
# Печатает последние окна `[load]` каждого режима — по ним сравниваются
# занятость тактом, тактов/с и кадров/с.
#
# Почему `VF_THREADED=1`: скриптовый прогон (`--frames`) по умолчанию идёт
# ОДНИМ потоком, и тактового потока с очередями в нём нет вовсе. Голодание
# кадра тяжёлым тактом видно только в потоковом режиме — том же, что в окне.
set +e
BIN="${1:-./target/release/voxelforge-live}"
FRAMES="${2:-60}"
FILL="${3:-40}"
SPV="${SPV:?нужен SPV=<каталог SPIR-V>: nix build .#spirv --print-out-paths --no-link}"
OUT="${OUT_DIR:-/tmp/load-audit}"
mkdir -p "$OUT"

run() { # имя, переменные ограничителя (VAR=значение ...)
    local tag="$1"
    shift
    local log="$OUT/$tag.log"
    env VF_THREADED=1 VF_LOAD=1 VF_PERF=1 VF_SHADERS="$SPV" HEADLESS_SECONDS=900 \
        HEADLESS_EXTRA="--fill $FILL" "$@" \
        nix develop .#headless --command bash -c \
        "VF_THREADED=1 VF_LOAD=1 VF_PERF=1 VF_SHADERS=$SPV HEADLESS_SECONDS=900 \
         HEADLESS_EXTRA='--fill $FILL' scripts/headless-run.sh $BIN $FRAMES 30" \
        >"$log" 2>&1
    local dir
    dir=$(sed -n 's/^LOG_DIR=//p' "$log" | tail -1)
    echo "$tag: $(grep '^HEADLESS' "$log" | tail -1)"
    echo "  лог: $dir/live.log"
}

echo "сцена: тел $FILL · кадров $FRAMES · lavapipe"
run base
run budget8 VF_TICK_BUDGET_MS=8
run gap16 VF_TICK_MIN_GAP_MS=16

for tag in base budget8 gap16; do
    dir=$(sed -n 's/^LOG_DIR=//p' "$OUT/$tag.log" | tail -1)
    echo
    echo "=== $tag"
    grep "\[load\] окно" "$dir/live.log" 2>/dev/null | tail -6
done
echo
echo "«пауза 2000 мс» — потолок паузы: такт длиннее ~0.4 с бюджет 8 мс уже не"
echo "держит, и занятость остаётся выше целевых 16 %."
