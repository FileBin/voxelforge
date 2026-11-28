#!/usr/bin/env bash
# Снимок живого окна под виртуальным композитором: запускаем sway(headless),
# ждём, пока приложение нарисует несколько кадров (счётчик в его логе), и только
# потом снимаем кадр grim'ом. Скрипт headless-run.sh снимает раньше, чем окно
# успевает появиться, и получается чёрный кадр.
set +e
BIN="${1:-target/debug/voxelforge-live}"
FRAMES="${2:-60}"
SHOTS="${3:-10,30}"
OUT="${4:-/tmp/shot.png}"
SHADERS="${VF_SHADERS:-$(cd "$(dirname "$0")/.." && pwd)/spv}"
WAIT="${SNAP_WAIT:-12}"
shift 4 2>/dev/null
EXTRA="$*"

WORK="$(mktemp -d)"
export XDG_RUNTIME_DIR="$WORK/runtime"
export HOME="$WORK/home"
mkdir -p "$XDG_RUNTIME_DIR" "$HOME"
chmod 700 "$XDG_RUNTIME_DIR"
export WLR_BACKENDS=headless WLR_RENDERER=pixman WLR_LIBINPUT_NO_DEVICES=1
export SDL_VIDEODRIVER=wayland SDL_VIDEO_DRIVER=wayland XDG_SESSION_TYPE=wayland
export VK_DRIVER_FILES="${VK_DRIVER_FILES:-${VK_ICD_FILENAMES:-}}"
if [ -z "$VK_DRIVER_FILES" ]; then
    icd="$(ls -t /nix/store/*mesa-26.3.1/share/vulkan/icd.d/lvp_icd.x86_64.json 2>/dev/null | head -n1)"
    [ -n "$icd" ] && export VK_DRIVER_FILES="$icd"
fi

sway -c /dev/null >"$WORK/sway.log" 2>&1 &
SWAY_PID=$!
unset WAYLAND_DISPLAY
DETECTED=""
for _ in $(seq 1 100); do
    for sock in "$XDG_RUNTIME_DIR"/wayland-[0-9]*; do
        case "$sock" in *.lock) continue ;; esac
        [ -S "$sock" ] && DETECTED="$(basename "$sock")" && break
    done
    [ -n "$DETECTED" ] && break
    sleep 0.1
done
[ -z "$DETECTED" ] && { echo "нет композитора" >&2; kill -9 $SWAY_PID; exit 3; }
export WAYLAND_DISPLAY="$DETECTED"

"$BIN" --shaders "$SHADERS" --frames "$FRAMES" --shots "$SHOTS" $EXTRA >"$WORK/live.log" 2>&1 &
APP=$!
sleep "$WAIT"
grim "$OUT" >"$WORK/grim.log" 2>&1
echo "кадр: $OUT ($(stat -c%s "$OUT" 2>/dev/null) байт)"
echo "--- лог ---"
tail -6 "$WORK/live.log"
kill -9 $APP $SWAY_PID 2>/dev/null
