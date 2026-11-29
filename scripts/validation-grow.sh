#!/usr/bin/env bash
# Регресс класса «освободили буфер под записанными командами».
#
# Малая ёмкость (VF_BODY_CAP=8) + спам выстрелов заставляют `grow_capacity`
# сработать при живой записи кадра. Именно на росте старый код освобождал
# буферы, которые кадр уже привязал в отправленном command buffer:
#   VUID-vkDestroyBuffer-buffer-00922 … in use by VkDescriptorSet …
#   in use by VkCommandBuffer   →   radv GPUVM fault   →   GPU reset.
#
# Гонка существует только в ДВУХ потоках (как в живом окне), поэтому проба
# включает потоковый режим и для скриптового прогона (VF_THREADED=1), а окно
# между `vf_idle`/ожиданием такта и первым `vkDestroyBuffer` расширяет
# VF_PROBE_GROW_GAP_MS — иначе оно микросекундное и сломанный код проходит
# «чисто» случайно. Сценарий повторяется RUNS раз (по одному-двум ростам за
# прогон — итого несколько).
#
# Гейт: каждый прогон exit=0, «итог: ошибок 0», ни одной строки
# VUID-vkDestroyBuffer и ни одного роста без предшествующего ожидания такта.
#
#   scripts/validation-grow.sh [бинарник] [кадров] [шаг выстрелов]
#
# Переменные: VF_BODY_CAP (8), RUNS (3), VF_LAYER, VF_PROBE_GROW_GAP_MS (200),
#             HEADLESS_SECONDS, VF_SHADERS.
set +e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/target/release/voxelforge-live}"
FRAMES="${2:-80}"
STEP="${3:-2}"
RUNS="${RUNS:-3}"

# Слой — только через VK_LAYER_PATH: LD_LIBRARY_PATH подсовывает чужую Mesa
# (см. docs/agents/pitfalls.md), а sync включается фичей через
# VkValidationFeaturesEXT (VF_VALIDATION_SYNC), не ключом VK_LAYER_ENABLES.
if [ -z "${VF_LAYER:-}" ]; then
    VF_LAYER=""
    for d in $(ls -d /nix/store/*-vulkan-validation-layers-* 2>/dev/null | sort -rV); do
        if [ -d "$d/share/vulkan/explicit_layer.d" ]; then VF_LAYER="$d"; break; fi
    done
fi
if [ -z "$VF_LAYER" ] || [ ! -d "$VF_LAYER/share/vulkan/explicit_layer.d" ]; then
    echo "validation-grow: нет слоя валидации (VF_LAYER=…)" >&2
    exit 3
fi
export VK_LAYER_PATH="$VF_LAYER/share/vulkan/explicit_layer.d"
unset LD_LIBRARY_PATH
# SPIR-V: без него бинарь ищет shaders/spv (его нет) и падает на первом же
# пайплайне, а валидатор при этом ругается на биндинги — то есть проба
# «проваливается» не по делу. Поэтому берём каталог сами: env → сборка → spv-out.
if [ -z "${VF_SHADERS:-}" ]; then
    if [ -d "$ROOT/shaders/spv-out" ] && [ -f "$ROOT/shaders/spv-out/solve.spv" ]; then
        VF_SHADERS="$ROOT/shaders/spv-out"
    else
        VF_SHADERS="$(cd "$ROOT" && nix build .#spirv --print-out-paths --no-link 2>/dev/null | tail -1)"
    fi
fi
if [ -z "${VF_SHADERS:-}" ] || [ ! -f "$VF_SHADERS/solve.spv" ]; then
    echo "validation-grow: нет SPIR-V (VF_SHADERS=…)" >&2
    exit 4
fi
export VF_SHADERS
export VF_VALIDATION=1
export VF_VALIDATION_SYNC="${VF_VALIDATION_SYNC:-1}"
export VF_BODY_CAP="${VF_BODY_CAP:-8}"
# Гонка «такт растит ёмкость, кадр записывается» существует только в двух
# потоках (живое окно). Скриптовый прогон по умолчанию однопоточный, поэтому
# проба включает тот же потоковый режим; иначе она проверяет не тот код.
export VF_THREADED="${VF_THREADED:-1}"
# ПРОБА: пауза между ожиданием такта и первым vkDestroyBuffer на росте
# ёмкости. Кадр успевает отправить свои команды в это окно, и на момент
# destroy у него есть pending command buffer — ровно состояние из аварии.
export VF_PROBE_GROW_GAP_MS="${VF_PROBE_GROW_GAP_MS:-200}"

# Спам: выстрел каждые STEP кадров, первый — на кадре 2.
SHOTS="$(python3 - "$FRAMES" "$STEP" <<'EOF'
import sys
frames, step = int(sys.argv[1]), int(sys.argv[2])
print(",".join(str(f) for f in range(2, frames, step)))
EOF
)"

echo "validation-grow: $RUNS прогона по $FRAMES кадров, выстрелы каждые $STEP," \
     "VF_BODY_CAP=$VF_BODY_CAP, зазор $VF_PROBE_GROW_GAP_MS мс, слой $(basename "$VF_LAYER")"

FAIL=0
TOT_GROWS=0
TOT_ERRORS=0
TOT_DESTROY=0
LAST_LOG=""
for run in $(seq 1 "$RUNS"); do
    OUT="$(HEADLESS_SECONDS="${HEADLESS_SECONDS:-180}" \
           bash "$ROOT/scripts/headless-run.sh" "$BIN" "$FRAMES" "$SHOTS")"
    RC=$?
    LOG_DIR="$(printf '%s\n' "$OUT" | sed -n 's/^LOG_DIR=//p' | tail -1)"
    LOG="$LOG_DIR/live.log"
    if [ -z "$LOG_DIR" ] || [ ! -f "$LOG" ]; then
        echo "validation-grow: прогон $run — нет лога приложения" >&2
        FAIL=1
        continue
    fi
    LAST_LOG="$LOG"
    ERRS="$(sed -n 's/.*\[validation\] итог: ошибок \([0-9]*\),.*/\1/p' "$LOG" | tail -1)"
    DESTROY="$(grep -c 'VUID-vkDestroyBuffer' "$LOG")"
    VUIDERR="$(grep -c '^\[vuid\] error' "$LOG")"
    GROWS="$(grep -c '\[mem\] рост:' "$LOG")"
    printf 'прогон %d: exit=%d vuid_errors=%s destroy_buffer=%s валидация_ошибок=%s ростов=%s\n' \
        "$run" "$RC" "${ERRS:-?}" "$DESTROY" "$VUIDERR" "$GROWS"
    TOT_GROWS=$((TOT_GROWS + GROWS))
    TOT_ERRORS=$((TOT_ERRORS + ${ERRS:-1}))
    TOT_DESTROY=$((TOT_DESTROY + DESTROY))
    if [ "$RC" -ne 0 ] || [ "${ERRS:-1}" -ne 0 ] || [ "$DESTROY" -ne 0 ] || \
       [ "$VUIDERR" -ne 0 ] || [ "$GROWS" -eq 0 ]; then
        FAIL=1
    fi
done

echo "--- validation-grow ---"
echo "VALIDATION-GROW runs=$RUNS exit_fail=$FAIL vuid_errors=$TOT_ERRORS" \
     "destroy_buffer=$TOT_DESTROY grows=$TOT_GROWS"
if [ "$FAIL" -ne 0 ]; then
    echo "validation-grow: ПРОВАЛ (лог последнего прогона: $LAST_LOG)" >&2
    exit 5
fi
echo "validation-grow: чисто"
exit 0
