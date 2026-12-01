#!/usr/bin/env bash
# РУЧНОЙ РАНДОМ-ТЕСТ — обязательный шаг приёмки для агентов.
#
# Стреляет в живом приложении headless: N выстрелов в СЛУЧАЙНЫЕ кадры из
# СЛУЧАЙНЫХ точек, половина в куб, половина в полностью случайном направлении
# (мимо, в пустоту). Пишет лог поз и прогоняет анализатор аномалий; отдельно
# ловит тела с нулевой массой (осколок, который родился без тетов, — он висит
# в воздухе и физика его не двигает).
#
#   scripts/random-battery.sh [прогонов=6] [кадров=400] [выстрелов=12]
#
# Код возврата 0 — чисто, 1 — есть аномалии (печатаются строками).
set -u
RUNS=${1:-6}
FRAMES=${2:-400}
SHOTS=${3:-12}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN="$ROOT/target/release/voxelforge-live"
ICD=${VK_ICD_FILENAMES:-/nix/store/nc0hbgkzl5lqjg8rp9inyzb4ix5113v1-mesa-26.3.1/share/vulkan/icd.d/lvp_icd.x86_64.json}
SPV=${VF_SHADERS:-$(nix build "$ROOT#spirv" --print-out-paths --no-link)}

# Сон прячет дефекты (уснувшее тело не дрожит и не проваливается), поэтому
# по умолчанию гоняем БЕЗ сна; VF_BATTERY_SLEEP=1 — контрольный прогон со сном.
NOSLEEP=${VF_BATTERY_SLEEP:+0}; NOSLEEP=${NOSLEEP:-1}
MODE=$([ "$NOSLEEP" = 1 ] && echo "без сна" || echo "со сном")

[ -x "$BIN" ] || { echo "[random] нет $BIN — собери: cargo build --release --locked --features live"; exit 2; }

work=$(mktemp -d)
bad=0
: > "$work/итог.txt"

for i in $(seq 1 "$RUNS"); do
    seed=$((1000 + i * 7919))
    log="$work/pose-$i.log"
    out="$work/run-$i.out"
    VF_SHADERS="$SPV" VK_ICD_FILENAMES="$ICD" \
        VF_RANDOM_SHOTS="$SHOTS" VF_SEED="$seed" VF_POSE_LOG="$log" \
        VF_NO_SLEEP="$NOSLEEP" \
        bash "$ROOT/scripts/headless-run.sh" "$BIN" "$FRAMES" >"$out" 2>&1
    rc=$?

    line=$(printf 'прогон %d (%s, сид %d): ' "$i" "$MODE" "$seed")
    [ $rc -eq 0 ] || { line+="exit=$rc "; bad=$((bad + 1)); }

    if [ -s "$log" ]; then
        # аномалии: телепорт/перекрут/энергия по анализатору
        rep=$(python3 "$ROOT/scripts/pose-anomaly.py" "$log" 2>/dev/null)
        an=$(rg -a '^АНОМАЛИЙ' <<<"$rep" | tail -1 | tr -d '\n')
        nanom=$(sed -n 's/^АНОМАЛИЙ \([0-9]*\).*/\1/p' <<<"$an")
        push=$(rg -a '^PUSH:' <<<"$rep" | tail -1 | tr -d '\n')
        # тела с нулевой массой: сколько разных тел и максимум одновременно
        read -r nzero mzero <<< "$(python3 "$ROOT/scripts/pose-massless.py" "$log")"
        shots=$(rg -ac '^\[shot\]' "$out" || true)
        line+="выстрелов ${shots:-0} · без массы ${nzero:-0} (макс за такт ${mzero:-0}) · ${an:-аномалий 0} · ${push:-PUSH: —}"
        [ "${nzero:-0}" -eq 0 ] || bad=$((bad + 1))
        [ "${nanom:-0}" -eq 0 ] || bad=$((bad + 1))
    else
        line+="лога нет "
        bad=$((bad + 1))
    fi
    echo "$line" | tee -a "$work/итог.txt"
done

echo "--- РАНДОМ-БАТАРЕЯ: прогонов $RUNS · выстрелов $SHOTS · кадров $FRAMES"
if [ "$bad" -eq 0 ]; then
    echo "РАНДОМ: ЧИСТО"
    exit 0
else
    echo "РАНДОМ: АНОМАЛИЙ $bad — смотри $work"
    exit 1
fi
