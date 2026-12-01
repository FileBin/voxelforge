#!/usr/bin/env bash
# СНИМОК СЦЕНЫ: проверка «сохранил → загрузил → продолжил».
#
# Гоняет три прогона живого окна headless (sway + lavapipe):
#
#   A  оригинал: 120 кадров, выстрелы на 20/40/60, лог поз;
#   B  те же первые 30 кадров + снимок на 30-м такте;
#   C  --load снимка B, 90 кадров, выстрелы на 10/30 (= кадры 40/60 оригинала).
#
# Затем сверяет позы по устойчивому id:
#   A↔C  — «продолжение совпадает с оригиналом» (то, что просит приёмка);
#   A↔A2 — КОНТРОЛЬ: второй прогон ОРИГИНАЛА. Пока движок сам не воспроизводит
#          себя побитово, расхождение A↔C сравнивается именно с этим разбросом.
#
#   scripts/snapshot-check.sh [кадров=120] [снимок-на=30]
#
# Код возврата: 0 — A↔C в допуске (1e-3 м / 1e-2 1/с); 1 — нет.
# Снимок A↔A2 печатается всегда: без него вердикт не читается.
set -u
# Композитор (sway) и lavapipe живут в devShell .#headless: если их нет в PATH,
# перезапускаемся в нём — иначе прогон упадёт на «композитор не поднялся».
if ! command -v sway >/dev/null 2>&1; then
    ROOT0=$(cd "$(dirname "$0")/.." && pwd)
    exec nix develop "$ROOT0#headless" --command bash "$0" "$@"
fi
FRAMES=${1:-120}
AT=${2:-30}
REST=$((FRAMES - AT))
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN="$ROOT/target/release/voxelforge-live"
# Выстрелы оригинала. Продолжение стреляет в те же кадры МИРА, но нумерация
# кадров в нём начинается заново: кадр s оригинала = кадр s−AT продолжения.
SHOTS_A="20,40,60"
SHOTS_C=""
IFS=',' read -r -a _shots <<< "$SHOTS_A"
for s in "${_shots[@]}"; do
    if [ "$s" -ge "$AT" ]; then
        SHOTS_C="${SHOTS_C:+$SHOTS_C,}$((s - AT))"
    fi
done
[ -z "$SHOTS_C" ] && SHOTS_C=999999

[ -x "$BIN" ] || { echo "[snapshot] нет $BIN — собери: cargo build --release --locked --features live"; exit 2; }
SPV=${VF_SHADERS:-$(nix build "$ROOT#spirv" --print-out-paths --no-link)}
ICD=${VK_ICD_FILENAMES:-$(ls -t /nix/store/*-mesa-*/share/vulkan/icd.d/lvp_icd.x86_64.json 2>/dev/null | head -n1)}

work=$(mktemp -d)
snaps="$work/snaps"
mkdir -p "$snaps"
export VK_ICD_FILENAMES="$ICD" VF_SHADERS="$SPV"
# Прицел — В ТОЧКУ, а не по камере: после --load камера смотрит на другое тело,
# и «выстрел по камере» ушёл бы в другую сторону (мерили бы камеру).
export VF_SHOT_TARGET="${VF_SHOT_TARGET:-0,0.6,0}"

run() { # имя кадры выстрелы лог [доп. аргументы бинаря]
    local name=$1 frames=$2 shots=$3 log=$4
    shift 4
    local extra="$*"
    env ${RUN_ENV[@]+"${RUN_ENV[@]}"} VF_POSE_LOG="$log" HEADLESS_EXTRA="$extra" \
        bash "$ROOT/scripts/headless-run.sh" "$BIN" "$frames" "$shots" \
        >"$work/$name.out" 2>&1
    local rc=$?
    echo "  $name: exit=$rc $(rg -N 'конец:' "$work/$name.out" | tail -1)"
    return $rc
}
RUN_ENV=()

echo "=== A: оригинал, $FRAMES кадров, выстрелы $SHOTS_A"
run A "$FRAMES" "$SHOTS_A" "$work/a.log"
echo "=== B: снимок на такте $AT"
RUN_ENV=(VF_SNAPSHOT_AT="$AT" VF_SNAPSHOT_DIR="$snaps")
run B "$AT" "$SHOTS_A" "$work/b.log"
RUN_ENV=()
snap=$(ls "$snaps"/*.vfsnap 2>/dev/null | head -1)
if [ -z "$snap" ]; then echo "[snapshot] снимок не снялся — смотри $work"; echo "WORK=$work"; exit 3; fi
echo "  файл: $snap ($(stat -c%s "$snap") байт)"
echo "=== C: --load, $REST кадров, выстрелы $SHOTS_C"
run C "$REST" "$SHOTS_C" "$work/c.log" "--load $snap"
echo "=== A2: КОНТРОЛЬ — второй прогон оригинала"
run A2 "$FRAMES" "$SHOTS_A" "$work/a2.log"

echo
echo "=== ОРИГИНАЛ против второго прогона оригинала (разброс самого движка)"
python3 "$ROOT/scripts/pose-diff.py" "$work/a.log" "$work/a2.log"
echo
echo "=== ОРИГИНАЛ против продолжения из снимка (с такта $((AT + 1)))"
python3 "$ROOT/scripts/pose-diff.py" "$work/a.log" "$work/c.log" $((AT + 1)) "$FRAMES"
rc=$?
echo
echo "WORK=$work"
exit $rc
