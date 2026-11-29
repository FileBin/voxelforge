#!/usr/bin/env bash
# Отладка headless-прогона: поднять композитор, запустить окно и снять стеки
# ВСЕХ потоков через gdb через N секунд. Только для разбора зависаний —
# в проверках не используется.
#   scripts/headless-stacks.sh <секунды> [аргументы окна...]
set -u
WAIT="${1:-5}"; shift || true
BIN="${BIN:-target/release/voxelforge-live}"
WORK="$(mktemp -d)"
export XDG_RUNTIME_DIR="$WORK/runtime" HOME="$WORK/home"
mkdir -p "$XDG_RUNTIME_DIR" "$HOME"; chmod 700 "$XDG_RUNTIME_DIR"
export WLR_BACKENDS=headless WLR_RENDERER=pixman WLR_LIBINPUT_NO_DEVICES=1
export SDL_VIDEODRIVER=wayland XDG_SESSION_TYPE=wayland
icd="$(ls -t /nix/store/*-mesa-*/share/vulkan/icd.d/lvp_icd.x86_64.json 2>/dev/null | head -n1)"
[ -n "$icd" ] && export VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd"
sway -c /dev/null >"$WORK/sway.log" 2>&1 &
SWAY_PID=$!
unset WAYLAND_DISPLAY
for _ in $(seq 1 100); do
    for s in "$XDG_RUNTIME_DIR"/wayland-[0-9]*; do
        case "$s" in *.lock) continue ;; esac
        [ -S "$s" ] && WAYLAND_DISPLAY="$(basename "$s")" && break
    done
    [ -n "${WAYLAND_DISPLAY:-}" ] && break
    sleep 0.1
done
export WAYLAND_DISPLAY
"$BIN" --shaders "$VF_SHADERS" "$@" >"$WORK/live.log" 2>&1 &
APP=$!
sleep "$WAIT"
echo "--- threads: tid comm wchan state (мс в run) ---"
for t in /proc/"$APP"/task/*; do
    tid="$(basename "$t")"
    printf '%s %-22s %-24s %s\n' "$tid" "$(cat "$t/comm" 2>/dev/null)" \
        "$(cat "$t/wchan" 2>/dev/null)" "$(awk '{print $3, "utime_ms=" int($14/1e6)}' "$t/stat" 2>/dev/null)"
done
echo "--- /proc/APP/status (Threads, VmRSS) ---"
awk '/Threads|VmRSS/ {print}' /proc/"$APP"/status 2>/dev/null
kill -9 "$APP" 2>/dev/null; kill -9 "$SWAY_PID" 2>/dev/null
echo "LOG_DIR=$WORK"
