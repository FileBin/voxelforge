#!/usr/bin/env bash
# Прогон с слоем валидации: VF_VALIDATION=1 + путь к слою в окружении.
#   scripts/validation-run.sh [frames] [shots] [icd]
set +e
LAYER=/nix/store/2p3ff6vbl8i2gyf2zvickc48k7hm9x0k-vulkan-validation-layers-1.4.357.0
export VK_LAYER_PATH="$LAYER/share/vulkan/explicit_layer.d"
export LD_LIBRARY_PATH="$LAYER/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VF_VALIDATION=1
# sync-валидация: `validate_sync` — единственный ключ, который понимает слой
# 1.4.x (старые токены VALIDATION_CHECK_* и
# VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT объявлены
# устаревшими). Best practices — отдельно, он шумит на каждом кадре.
export VK_LAYER_ENABLES="${VK_LAYER_ENABLES:-validate_core=true,validate_sync=true}"
if [ -n "${VF_BP:-}" ]; then
  export VK_LAYER_ENABLES="validate_core=true,validate_sync=true,validate_best_practices=true"
fi
if [ -n "${VF_GPUAV:-}" ]; then
  export VK_LAYER_ENABLES="validate_core=true,validate_sync=true,validate_gpu_assisted=true"
fi
export VF_SHADERS="${VF_SHADERS:-$(cd "$(dirname "$0")/.." && pwd)/spv}"
[ -n "${3:-}" ] && export VK_ICD_FILENAMES="$3"
if [ -z "${VK_ICD_FILENAMES:-}" ]; then
  lvp="$(ls -t /nix/store/*mesa-26.3.1/share/vulkan/icd.d/lvp_icd.x86_64.json 2>/dev/null | head -n1)"
  [ -n "$lvp" ] && export VK_ICD_FILENAMES="$lvp"
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HEADLESS_SECONDS="${HEADLESS_SECONDS:-90}" \
  bash "$ROOT/scripts/headless-run.sh" "$ROOT/target/debug/voxelforge-live" "${1:-40}" "${2:-10,30}"
