#!/usr/bin/env bash
# ПРОБА РЕСАЙЗА ОКНА: swapchain и проекция пересоздаются под новый размер.
#
# Что проверяется (на живом окне, headless — sway + lavapipe):
#  1) каждое запрошенное изменение размера дошло до поверхности и swapchain
#     пересоздан под НОВЫЙ размер (строка `[view] ресайз: WxH` на каждый размер);
#  2) у каждого swapchain образов >= 1 (а не «создали 0×0 и упали»);
#  3) баланс объектов: создано swapchain == уничтожено (строка `ресайз-итог`) —
#     ни один VkSwapchainKHR не остался висеть;
#  4) отказов пересоздания 0 (`отказов 0`);
#  5) после ПОСЛЕДНЕГО ресайза картинка рисуется: счётчик показанных кадров
#     вырос на >= MIN_TAIL после него (кадр собран, отправлен и отдан показу);
#  6) валидация чиста: `[validation] итог: ошибок 0`, нет строк `[vuid] error`,
#     нет VUID-vkDestroySwapchainKHR / VUID-vkDestroyImageView / VUID-…-00922
#     (снятие образов под записанным command buffer) и нет VK_ERROR;
#  7) прогон не упал: exit=0, дошли до «[live] конец: кадров N».
#
# Размер окна меняет САМО приложение по флагу VF_RESIZE_TEST (см.
# c/voxelforge_view.c) — так проба воспроизводима без рук и без дисплея.
#
#   scripts/validation-resize.sh [бинарник] [размеры] [кадров между ресайзами]
#
# Переменные: SIZES, VF_RESIZE_EVERY, TAIL (кадров после последнего ресайза),
#             RUNS (2), VF_LAYER, VF_SHADERS, HEADLESS_SECONDS.
set +e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/target/release/voxelforge-live}"
SIZES="${2:-${SIZES:-800x600,1280x720,640x480,1024x768,1600x900,500x500,960x540,1280x800}}"
EVERY="${3:-${VF_RESIZE_EVERY:-4}}"
TAIL="${TAIL:-24}"
RUNS="${RUNS:-2}"
MIN_TAIL="${MIN_TAIL:-8}"

# Сколько кадров прогнать: по EVERY на размер + хвост, в котором картинка
# обязана рисоваться уже в последнем размере.
FRAMES="$(python3 - "$SIZES" "$EVERY" "$TAIL" <<'EOF'
import sys
sizes = [s for s in sys.argv[1].split(",") if s.strip()]
print(len(sizes) * int(sys.argv[2]) + int(sys.argv[3]))
EOF
)"
NSIZES="$(python3 - "$SIZES" <<'EOF'
import sys
print(len([s for s in sys.argv[1].split(",") if s.strip()]))
EOF
)"

# Слой — только через VK_LAYER_PATH: LD_LIBRARY_PATH подсовывает чужую Mesa
# (docs/agents/pitfalls.md). Sync включается фичей через VkValidationFeaturesEXT.
if [ -z "${VF_LAYER:-}" ]; then
    VF_LAYER=""
    for d in $(ls -d /nix/store/*-vulkan-validation-layers-* 2>/dev/null | sort -rV); do
        if [ -d "$d/share/vulkan/explicit_layer.d" ]; then VF_LAYER="$d"; break; fi
    done
fi
if [ -z "$VF_LAYER" ] || [ ! -d "$VF_LAYER/share/vulkan/explicit_layer.d" ]; then
    echo "validation-resize: нет слоя валидации (VF_LAYER=…)" >&2
    exit 3
fi
export VK_LAYER_PATH="$VF_LAYER/share/vulkan/explicit_layer.d"
unset LD_LIBRARY_PATH

if [ -z "${VF_SHADERS:-}" ]; then
    if [ -d "$ROOT/shaders/spv-out" ] && [ -f "$ROOT/shaders/spv-out/solve.spv" ]; then
        VF_SHADERS="$ROOT/shaders/spv-out"
    else
        VF_SHADERS="$(cd "$ROOT" && nix build .#spirv --print-out-paths --no-link 2>/dev/null | tail -1)"
    fi
fi
if [ -z "${VF_SHADERS:-}" ] || [ ! -f "$VF_SHADERS/solve.spv" ]; then
    echo "validation-resize: нет SPIR-V (VF_SHADERS=…)" >&2
    exit 4
fi
export VF_SHADERS
export VF_VALIDATION=1
export VF_VALIDATION_SYNC="${VF_VALIDATION_SYNC:-1}"
# Проба ресайза живёт в самом окне: размер окна меняется по кадрам.
export VF_RESIZE_TEST="$SIZES"
export VF_RESIZE_EVERY="$EVERY"

echo "validation-resize: $RUNS прогона по $FRAMES кадров, размеров $NSIZES" \
     "(каждые $EVERY кадров, хвост $TAIL), слой $(basename "$VF_LAYER")"

FAIL=0
TOT_RESIZE=0
TOT_ERRS=0
LAST_LOG=""
for run in $(seq 1 "$RUNS"); do
    OUT="$(HEADLESS_SECONDS="${HEADLESS_SECONDS:-240}" \
           bash "$ROOT/scripts/headless-run.sh" "$BIN" "$FRAMES" 20)"
    RC=$?
    LOG_DIR="$(printf '%s\n' "$OUT" | sed -n 's/^LOG_DIR=//p' | tail -1)"
    LOG="$LOG_DIR/live.log"
    if [ -z "$LOG_DIR" ] || [ ! -f "$LOG" ]; then
        echo "validation-resize: прогон $run — нет лога приложения" >&2
        FAIL=1
        continue
    fi
    LAST_LOG="$LOG"

    VERDICT="$(python3 - "$LOG" "$NSIZES" "$MIN_TAIL" "$RC" <<'EOF'
import re, sys

log_path, want_sizes, min_tail, rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
txt = open(log_path, encoding="utf-8", errors="replace").read()
lines = txt.splitlines()

def num(pattern, default=None, cast=int):
    m = re.findall(pattern, txt)
    return cast(m[-1]) if m else default

# --- что делает окно -------------------------------------------------------
sizes_seen = re.findall(r"\[view\] resize-test: кадр \d+ -> (\d+x\d+)", txt)
resizes = re.findall(r"\[view\] ресайз: (\d+x\d+), образов (\d+) \(показано кадров до него (\d+)\)", txt)
swaps = re.findall(r"\[view\] swapchain: (\d+x\d+), (\d+) образов", txt)
summary = re.search(r"\[view\] ресайз-итог: пересоздано (\d+) · отказов (\d+) · "
                    r"OUT_OF_DATE (\d+) · SUBOPTIMAL (\d+) · кадров без образа (\d+) · "
                    r"показано кадров (\d+) · swapchain создано/уничтожено (\d+)/(\d+) · "
                    r"последний размер (\d+x\d+) · образов (\d+)", txt)
errcnt = num(r"\[validation\] итог: ошибок (\d+)", -1)
vuid = len(re.findall(r"^\[vuid\]\s+error", txt, re.M))
destroy_vuid = len(re.findall(r"VUID-vkDestroySwapchainKHR|VUID-vkDestroyImageView|"
                              r"VUID-vkDestroyImage-|VUID-vkFreeMemory-|VUID-vkDestroyFramebuffer|"
                              r"VUID-vkDestroyBuffer-buffer-00922", txt))
vkerr = len(re.findall(r"VK_ERROR_(?!OUT_OF_DATE_KHR|SURFACE_LOST_KHR)", txt))
done = re.search(r"\[live\] конец: кадров (\d+)", txt)
created = re.search(r"\[view\] swapchain:", txt)

probs = []
def bad(msg):
    probs.append(msg)

if not done:
    bad("прогон не дошёл до «[live] конец»")
if rc != 0:
    bad(f"exit={rc}")
if not created:
    bad("swapchain не создан вообще")
if len(sizes_seen) != want_sizes:
    bad(f"окно сменило размер {len(sizes_seen)} раз, ожидалось {want_sizes}")
if len(resizes) < want_sizes:
    bad(f"пересозданий swapchain {len(resizes)}, ожидалось не меньше {want_sizes}")

# каждый запрошенный размер обязан дойти до swapchain (композитор может зажать
# размер до пикселя — тогда это отдельный разбор, а не «прошло»)
want = [s for s in __import__("os").environ.get("VF_RESIZE_TEST", "").split(",") if s]
if not want:  # запуск без env (руками) — сверяем с тем, что окно реально просило
    want = sizes_seen
got = [r[0] for r in resizes]
for w in want:
    if w and w not in got:
        bad(f"размер {w} не дошёл до swapchain (видели: {sorted(set(got))})")

if any(int(r[1]) < 1 for r in resizes):
    bad("swapchain с нулём образов")

tail = 0
if not summary:
    bad("нет строки «[view] ресайз-итог»")
else:
    (recr, fails, ood, sub, skipped, presented,
     scr_created, scr_destroyed, last_size, last_n) = summary.groups()
    if int(scr_created) != int(scr_destroyed):
        bad(f"утечка: swapchain создано {scr_created}, уничтожено {scr_destroyed}")
    if int(fails) != 0:
        bad(f"отказов пересоздания {fails}")
    if int(last_n) < 1:
        bad("последний swapchain без образов")
    if int(recr) < want_sizes:
        bad(f"пересоздано {recr} < {want_sizes} запрошенных размеров")
    # кадры ПОСЛЕ последнего ресайза: он в этот момент уже показал N кадров
    tail = int(presented) - int(resizes[-1][2]) if resizes else 0
    if tail < min_tail:
        bad(f"после последнего ресайза показано {tail} кадров (< {min_tail}) — "
            f"картинка не рисуется")

# --- проекция следует за образом: аспект матрицы == W/H образа --------------
screens = re.findall(r"\[live\] экран: (\d+)x(\d+), аспект ([0-9.]+)", txt)
for w, h, a in screens:
    w, h, a = int(w), int(h), float(a)
    if h <= 0 or abs(a - w / h) > 1e-3:
        bad(f"аспект {a} не равен {w}/{h} — проекция не пересчитана под образ")
if summary and screens and screens[-1][0:2] != (summary.group(9).split("x")[0],
                                                summary.group(9).split("x")[1]):
    bad(f"последний экран {screens[-1][0]}x{screens[-1][1]} != последнего образа "
        f"{summary.group(9)}")

if vuid:
    bad(f"[vuid] error: {vuid}")
if errcnt != 0:
    bad(f"валидация: ошибок {errcnt}")
if destroy_vuid:
    bad(f"VUID уничтожения под живыми командами: {destroy_vuid}")
if vkerr:
    bad(f"VK_ERROR в логе: {vkerr}")

print(f"resizes={len(resizes)} swaps={len(swaps)} vuid_errors={errcnt} "
      f"vuid_lines={vuid} destroy_vuid={destroy_vuid} vk_error={vkerr} "
      f"presented={int(summary.group(6)) if summary else '-'} tail_after_last={tail}")
for p in probs:
    print("  ПРОВАЛ:", p)
sys.exit(1 if probs else 0)
EOF
)"
    PRC=$?
    echo "прогон $run: exit=$RC $VERDICT"
    TOT_RESIZE=$((TOT_RESIZE + $(printf '%s\n' "$VERDICT" | sed -n 's/.*resizes=\([0-9]*\).*/\1/p')))
    TOT_ERRS=$((TOT_ERRS + $(printf '%s\n' "$VERDICT" | sed -n 's/.*vuid_errors=\([0-9-]*\).*/\1/p')))
    if [ "$RC" -ne 0 ] || [ "$PRC" -ne 0 ]; then FAIL=1; fi
done

echo "--- validation-resize ---"
echo "VALIDATION-RESIZE runs=$RUNS exit_fail=$FAIL resizes=$TOT_RESIZE vuid_errors=$TOT_ERRS"
if [ "$FAIL" -ne 0 ]; then
    echo "validation-resize: ПРОВАЛ (лог последнего прогона: $LAST_LOG)" >&2
    exit 5
fi
echo "validation-resize: чисто"
exit 0
