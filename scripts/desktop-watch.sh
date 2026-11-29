#!/usr/bin/env bash
# Хроника рабочего стола во время прогона движка.
#
# Зачем: когда стол «ложится», мы каждый раз получаем один снимок после факта —
# dmesg, journal и цифры VRAM, снятые руками и не в тот момент. Нужен ряд во
# времени: что происходило за секунды ДО поломки и в момент её. Скрипт пишет
# CSV (VRAM, память процессов, PID композитора, строки журнала) и печатает
# сводку при выходе.
#
# Использование:
#   scripts/desktop-watch.sh                 # писать в /tmp/desktop-watch-<время>.csv
#   OUT=~/watch.csv PERIOD_MS=250 scripts/desktop-watch.sh
#   APP=voxelforge scripts/desktop-watch.sh  # имя процесса приложения для учёта RSS
#
# Остановить — Ctrl+C; в конце печатается сводка: пик VRAM, смена PID KWin,
# число строк журнала про ошибки.
set -u

PERIOD_MS="${PERIOD_MS:-500}"
APP="${APP:-voxelforge}"
OUT="${OUT:-/tmp/desktop-watch-$(date +%Y%m%d-%H%M%S).csv}"
JOURNAL="$OUT.journal"

say() { printf '%s\n' "$*" >&2; }

# Видеокарта: берём первый card*, у которого vendor AMD (0x1002), иначе NVIDIA
# (0x10de), иначе любой с mem_info_vram_used. В jail/на lavapipe такого нет —
# тогда VRAM-колонки будут пустыми, остальное работает.
vram_used=""; vram_total=""
for d in /sys/class/drm/card*/device; do
    [ -r "$d/vendor" ] || continue
    v="$(cat "$d/vendor" 2>/dev/null)"
    case "$v" in
        0x1002|0x10de) ;;
        *) continue ;;
    esac
    if [ -r "$d/mem_info_vram_used" ]; then
        vram_used="$d/mem_info_vram_used"
        vram_total="$d/mem_info_vram_total"
        break
    fi
done

kwin_pid() {
    systemctl --user show -p MainPID --value plasma-kwin_wayland.service 2>/dev/null || echo 0
}
app_pids() { pgrep -x "$APP" 2>/dev/null | tr '\n' ' '; }

rss_kb() {  # суммарный RSS процесса по имени, КБ
    local total=0 p r
    for p in $(app_pids); do
        r=$(awk '/^VmRSS:/{print $2}' "/proc/$p/status" 2>/dev/null)
        [ -n "${r:-}" ] && total=$((total + r))
    done
    echo "$total"
}

printf 'time_ms,vram_used_mib,vram_total_mib,kwin_pid,app_pids,app_rss_kib\n' > "$OUT"
say "пишу: $OUT (период ${PERIOD_MS} мс, приложение '$APP')"
[ -n "$vram_used" ] && say "VRAM: $vram_used" || say "VRAM: не найдена (jail/llvmpipe?) — колонки будут пустыми"

# Журнал пользователя: KWin и DRM пишут туда без root. dmesg недоступен
# (kernel.dmesg_restrict=1), поэтому ядерные сообщения появятся только если
# пользователь сам выполнит sudo dmesg — об этом ниже.
journalctl --user -f -n 0 -o short-iso 2>/dev/null \
    | grep --line-buffered -iE 'kwin|drm|egl|vulkan|plane|gpufault|reset' \
    > "$JOURNAL" 2>/dev/null &
JPID=$!

start=$(date +%s%3N)
first_kwin="$(kwin_pid)"
peak_vram=0
kwin_changes=0
cleanup() {
    kill "$JPID" 2>/dev/null
    local end dur
    end=$(date +%s%3N); dur=$((end - start))
    {
        echo
        echo "--- сводка ---"
        echo "длительность: $((dur / 1000)) с · строк: $(($(wc -l < "$OUT") - 1))"
        echo "пик VRAM: ${peak_vram} МиБ"
        echo "KWin PID: было $first_kwin, стало $(kwin_pid) (смен: $kwin_changes)"
        echo "строк журнала про ошибки: $(wc -l < "$JOURNAL" 2>/dev/null || echo 0) → $JOURNAL"
        echo "CSV: $OUT"
    } >&2
    exit 0
}
trap cleanup INT TERM

while :; do
    now_ms=$(date +%s%3N)
    vu=""; vt=""
    if [ -n "$vram_used" ]; then
        vu=$(( $(cat "$vram_used" 2>/dev/null || echo 0) / 1048576 ))
        vt=$(( $(cat "$vram_total" 2>/dev/null || echo 0) / 1048576 ))
        [ "$vu" -gt "$peak_vram" ] && peak_vram=$vu
    fi
    kp="$(kwin_pid)"
    [ "$kp" != "$first_kwin" ] && { kwin_changes=$((kwin_changes + 1)); first_kwin="$kp"; }
    printf '%s,%s,%s,%s,"%s",%s\n' \
        "$((now_ms - start))" "$vu" "$vt" "$kp" "$(app_pids)" "$(rss_kb)" >> "$OUT"
    sleep "$(awk -v ms="$PERIOD_MS" 'BEGIN{printf "%.3f", ms/1000}')"
done
