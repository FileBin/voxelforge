#!/usr/bin/env bash
# Сравнение режимов очередей на ОДНОМ сценарии спама выстрелами в пустоту.
#
#   scripts/spam-modes.sh [бинарник] [выстрелов] [тактов на выстрел]
#
# Запускает probe_spam_shots дважды — с VF_QUEUES=one и с настройкой по
# умолчанию (две очереди там, где драйвер их даёт) — и печатает одну таблицу:
# сколько submit'ов в тактовом потоке, значение таймлайна, номер публикации,
# какой банк объявлен кадру, и как ведёт себя расхождение по шагам. Плюс
# счётчики мира (ёмкость, тетовый пул, дропы, «призрачные» слоты мешей).
#
# Драйвер выбирается снаружи: VK_ICD_FILENAMES=... (lavapipe — одна очередь
# у драйвера, поэтому оба прогона окажутся одномочередными; на RADV — две).
# Слой валидации включается как обычно: VF_VALIDATION=1 (плюс VK_LAYER_PATH).
set +e
BIN="${1:-target/release/examples/probe_spam_shots}"
SHOTS="${2:-16}"
TICKS="${3:-6}"
OUT="${OUT_DIR:-out}"
mkdir -p "$OUT"

if [ ! -x "$BIN" ]; then
    echo "spam-modes: '$BIN' не исполняемый (соберите пример probe_spam_shots)" >&2
    exit 2
fi

ICD="${VK_ICD_FILENAMES:-<по умолчанию>}"
echo "ICD: $ICD · выстрелов $SHOTS · тактов на выстрел $TICKS · валидация: ${VF_VALIDATION:-нет}"

run_mode() {
    local tag="$1"
    local log="$OUT/spam_$tag.log"
    local t0 t1
    t0=$(date +%s)
    if [ "$tag" = "one" ]; then
        VF_QUEUES=one VF_SHOTS="$SHOTS" VF_TICKS="$TICKS" \
            VF_SHADERS="$VF_SHADERS" "$BIN" >"$log" 2>&1
    else
        VF_QUEUES=two VF_SHOTS="$SHOTS" VF_TICKS="$TICKS" \
            VF_SHADERS="$VF_SHADERS" "$BIN" >"$log" 2>&1
    fi
    local rc=$?
    t1=$(date +%s)
    echo "$log $rc $((t1 - t0))"
}

echo
printf '| что | одна очередь | две очереди |\n|---|---|---|\n'
one=$(run_mode one)
two=$(run_mode two)
L1=$(echo "$one" | cut -d' ' -f1); R1=$(echo "$one" | cut -d' ' -f2); T1=$(echo "$one" | cut -d' ' -f3)
L2=$(echo "$two" | cut -d' ' -f1); R2=$(echo "$two" | cut -d' ' -f2); T2=$(echo "$two" | cut -d' ' -f3)

field() { # файл, что искать (grep -e)
    grep -e "$2" "$1" | tail -1
}

qline() { sed -n 's/.*очередей: \(.*\) · режим.*/\1/p' "$1" | tail -1; }
lastpub() { sed -n 's/.*выстрел *[0-9]*: submit.ов такта *\([0-9]*\).*/\1/p' "$1" | tail -1; }
pub_no() { sed -n 's/.*публикаций *\([0-9]*\) ·.*/\1/p' "$1" | tail -1; }
drift() { sed -n 's/.*ДРЕЙФ: первый выстрел \(.*\) · Δ(T−P) выросло.*/\1/p' "$1" | tail -1; }
drift2() { sed -n 's/.*последний \(.*\) · Δ(T−P) выросло.*/\1/p' "$1" | tail -1; }
errs() { grep -c 'VUID-\|\[ERROR\]' "$1"; }

printf '| очередей (семейства/приоритеты) | %s | %s |\n' "$(qline "$L1")" "$(qline "$L2")"
printf '| submit'"'"'ов в тактовом потоке (последний выстрел) | %s | %s |\n' "$(lastpub "$L1")" "$(lastpub "$L2")"
printf '| номер публикации (последний выстрел) | %s | %s |\n' "$(pub_no "$L1")" "$(pub_no "$L2")"
printf '| Δ на первом выстреле | %s | %s |\n' "$(drift "$L1")" "$(drift "$L2")"
printf '| Δ на последнем выстреле | %s | %s |\n' "$(drift2 "$L1")" "$(drift2 "$L2")"
printf '| ИТОГ (ёмкость/пересоздания/дропы) | %s | %s |\n' \
    "$(field "$L1" '^ИТОГ')" "$(field "$L2" '^ИТОГ')"
printf '| ошибок валидации (VUID/ERROR) | %s | %s |\n' "$(errs "$L1")" "$(errs "$L2")"
printf '| время прогона, с | %s | %s |\n' "$T1" "$T2"
printf '| код возврата | %s | %s |\n' "$R1" "$R2"
echo
echo "логи: $L1 · $L2"
echo "CSV (выстрел,такт,живых,ёмк,пересозданий,спавнов,отказов,выт,ttl,гр,тетов,пул,с_SDF,частей,макс,пар,меш0,меш1,призраков,без_меша,дроп_марчера,дропы,вне_диспатча,тетов_устр,submit,таймлайн,pub,pub_кадра,банк,значение):"
echo "  sed -n 's/^CSV,/CSV,one,/p' $L1; sed -n 's/^CSV,/CSV,two,/p' $L2"
