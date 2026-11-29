#!/usr/bin/env bash
# Прогон с слоем валидации: VF_VALIDATION=1 + путь к слою в окружении.
#   scripts/validation-run.sh [frames] [shots] [icd]
# VF_VALIDATION_SYNC=1 — плюс синхронная валидация (hazard'ы на GPU).
set +e
LAYER="${VF_LAYER:-/nix/store/2p3ff6vbl8i2gyf2zvickc48k7hm9x0k-vulkan-validation-layers-1.4.357.0}"
export VK_LAYER_PATH="$LAYER/share/vulkan/explicit_layer.d"
export LD_LIBRARY_PATH="$LAYER/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VF_VALIDATION=1
# ВАЖНО: ключ `validate_sync` в VK_LAYER_ENABLES на слое 1.4.357 не срабатывает —
# слой переменную принимает, но sync-валидацию не включает (проверено заведомым
# hazard'ом: при env-включении тишина, при VkValidationFeaturesEXT — сообщение).
# Поэтому sync включается фичей через VkValidationFeaturesEXT (VF_VALIDATION_SYNC).
export VF_VALIDATION_SYNC="${VF_VALIDATION_SYNC:-1}"
# Best practices шумит на каждом кадре — только по запросу.
if [ -n "${VF_BP:-}" ]; then
  export VK_LAYER_ENABLES="validate_core=true,validate_best_practices=true"
else
  export VK_LAYER_ENABLES="validate_core=true"
fi
if [ -n "${VF_GPUAV:-}" ]; then
  export VK_LAYER_ENABLES="$VK_LAYER_ENABLES,validate_gpu_assisted=true"
fi
export VF_SHADERS="${VF_SHADERS:-$(cd "$(dirname "$0")/.." && pwd)/shaders/spv-out}"
[ -n "${3:-}" ] && export VK_ICD_FILENAMES="$3"
if [ -z "${VK_ICD_FILENAMES:-}" ]; then
  lvp="$(ls -t /nix/store/*mesa-*/share/vulkan/icd.d/lvp_icd.x86_64.json 2>/dev/null | head -n1)"
  [ -n "$lvp" ] && export VK_ICD_FILENAMES="$lvp"
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HEADLESS_SECONDS="${HEADLESS_SECONDS:-90}" \
  bash "$ROOT/scripts/headless-run.sh" "${VF_BIN:-$ROOT/target/release/voxelforge-live}" "${1:-40}" "${2:-10,30}"
