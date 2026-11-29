#!/usr/bin/env bash
# Проба дрожания показа: N прогонов живого окна в headless (sway) на КАЖДОМ
# режиме показа, лог кадра на кадр, затем разбор числами.
#
#   scripts/fifo-jitter-run.sh [кадров] [прогонов] [fifo,mailbox]
#
#   кадров   — сколько кадров в прогоне (по умолчанию 600)
#   прогонов — сколько раз повторить каждый режим (по умолчанию 3)
#   режимы   — через запятую (по умолчанию "fifo,mailbox")
#
# Прогон идёт ЖИВЫМИ двумя потоками (`VF_THREADED=1`): такт физики в своём
# потоке по своему ритму, кадр — в главном. Это тот же путь, что в окне у
# пользователя; `--frames` только задаёт длину прогона.
#
# Устройство: если доступен настоящий GPU (renderD128 + radeon ICD в сторе),
# берётся он — на lavapipe живой цикл физику не догоняет (такт там сотни мс), и
# мерить нечего. Иначе остаётся lavapipe (и это печатается предупреждением).
#
# Измеряемое (scripts/frame-jitter.py):
#   * кадры, у которых банк поз переписали ПОД кадром и запись НЕ упорядочена
#     ожиданием кадра, — это и есть «позы меняются внутри кадра»;
#   * пропуски ритма (интервал > 1.5 медианы) и двойные шаги позы;
#   * голод по образам (acquire > 5 мс), fps.
set -u
cd "$(dirname "$0")/.."
FRAMES="${1:-600}"
RUNS="${2:-3}"
MODES="${3:-fifo,mailbox}"
TICK_ARGS="${FIFO_EXTRA:---tick 10 --substeps 4 --iterations 8}"
SIZE="${FIFO_SIZE:-600x400}"
OUT="${FIFO_OUT:-$(mktemp -d /tmp/fifo-jitter.XXXXXX)}"
mkdir -p "$OUT"

# --- устройство -----------------------------------------------------------------
GPU=""
RADV="$(ls -t /nix/store/*-mesa-*/share/vulkan/icd.d/radeon_icd.x86_64.json 2>/dev/null | head -n1)"
if [ -e /dev/dri/renderD128 ] && [ -n "$RADV" ]; then
    MESA_DIR="${RADV%%/share/vulkan/icd.d/*}"
    GBM_LIB="$(ls -d /nix/store/*mesa-libgbm-*/lib 2>/dev/null | tail -n1)"
    if [ -d "$MESA_DIR/lib/gbm" ] && [ -n "$GBM_LIB" ]; then
        GPU="$RADV"
        export WLR_RENDERER=gl
        export GBM_BACKENDS_PATH="$MESA_DIR/lib/gbm"
        export LIBGL_DRIVERS_PATH="$MESA_DIR/lib/dri"
        export LD_LIBRARY_PATH="$GBM_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export VK_ICD_FILENAMES="$RADV" VK_DRIVER_FILES="$RADV"
    fi
fi
[ -z "$GPU" ] && echo "fifo-jitter: настоящего GPU нет — lavapipe (живой цикл будет медленным)" >&2

SPV="$(nix build .#spirv --print-out-paths --no-link)"
export VF_SHADERS="$SPV"
if [ ! -x target/release/voxelforge-live ]; then
    nix develop --command bash -c "env -u VF_BODY_CAP cargo build --release --locked --features live" >/dev/null || exit 1
fi

run_one() {
    local mode="$1" i="$2" log="$OUT/$mode-$i.log"
    # MAILBOX/IMMEDIATE не привязаны к развёртке: без ограничителя прогон
    # молотит тысячи кадров и такт физики не публикует ничего — сравнивать
    # режимы можно только на одном ритме (60 Гц, как у FIFO).
    local fps=""
    [ "$mode" != "fifo" ] && fps="${FIFO_FPS:-60}"
    local envs=(VF_SIZE="$SIZE" VF_THREADED=1 VF_FRAME_LOG=1 VF_PRESENT="$mode"
                HEADLESS_EXTRA="$TICK_ARGS")
    [ -n "$fps" ] && envs+=(VF_FPS="$fps")
    env "${envs[@]}" \
        nix develop .#headless --command bash scripts/headless-run.sh \
        target/release/voxelforge-live "$FRAMES" 100,300,500 >"$OUT/$mode-$i.out" 2>&1
    local d
    d="$(sed -n 's/^LOG_DIR=//p' "$OUT/$mode-$i.out" | tail -1)"
    if [ -n "$d" ] && [ -f "$d/live.log" ]; then
        cp "$d/live.log" "$log"
    else
        echo "fifo-jitter: прогон $mode-$i не оставил лога" >&2
    fi
    sed -n 's/^\(\[frame-log\].*\)/  \1/p' "$OUT/$mode-$i.out" | tail -1
    sed -n 's/^\(\[queues\] AMD[^ ]*[^·]*\).*/  устройство: \1/p' "$OUT/$mode-$i.out" | head -1
    sed -n 's/^\(\[queues\] llvmpipe.*\)/  устройство: lavapipe/p' "$OUT/$mode-$i.out" | head -1
}

for mode in ${MODES//,/ }; do
    for i in $(seq 1 "$RUNS"); do
        echo "fifo-jitter: $mode, прогон $i/$RUNS, $FRAMES кадров"
        run_one "$mode" "$i"
    done
done

echo
python3 scripts/frame-jitter.py "$OUT"/*.log
echo
echo "fifo-jitter: логи в $OUT"
