# Среда и проверки

## Среда

- **`cargo` НЕТ в PATH.** Всё через `nix develop --command bash -c "cargo …"`.
  Иначе получишь `cargo: command not found` и потеряешь итерации.
- Сборка SPIR-V: `nix build .#spirv` (или `-o shaders/spv-out`).
- В этой оболочке **`grep` с флагами вида `-E` падает** (`flag provided but not defined`).
  Использовать `rg` или `python3`.
- `dmesg` / `journalctl` / `ps` в песочнице агента не видят процессов хоста — не полагаться.
- `/run/current-system` — bind-mount, `nix channel` отсутствует. Это норма, не поломка.

## Как запускать проверки

```bash
# сборка + юнит-тесты (быстро, обязательный минимум)
nix develop --command bash -c "cargo build --release --locked --features live && \
                               cargo test --locked -p voxelforge-world --lib"

# headless-мир (без окна)
SPV=$(nix build .#spirv --print-out-paths --no-link)
nix develop .#headless --command bash -c \
  "VF_PERF=1 VF_SHADERS=$SPV scripts/headless-run.sh ./target/release/voxelforge-live 40 20"

# пробы (измерения): probe_depth, probe_pen_pile, probe_shard_audit, probe_ccd,
# probe_mesh_shadow, probe_components, probe_scan, probe_drop_counts …
nix develop --command bash -c "VF_SHADERS=$PWD/shaders/spv-out cargo run --release --example probe_depth"

# «штырь» осколка: запечённое поле против аналитики (родитель ∩ плоскости) и
# метрики меша с устройства — по осколкам. `VF_SPIKE_LIVE=1` — на живой плите.
#   ./target/release/vf-shard-spike            (куб/шар/плита, фиксированный seed)
```

## lavapipe и реальная карта

- **lavapipe — по умолчанию** для проверок агента (в `.#headless` ICD подменяется на `lvp_icd`).
- **Реальная карта — только короткими прогонами (≤40 кадров)** и с разрешения пользователя:
  на RADV уже ловили GPUVM fault и повисшие сессии, а неудачные записи в шейдерах
  роняли рабочий стол.
- Окно (`nix run .#live`) проверяет пользователь: у агента нет дисплея,
  `VK_ERROR_SURFACE_LOST` / «нет VK_KHR_surface» — ожидаемо, а не баг.
- `VK_ICD_FILENAMES` в девшелле может быть выставлен на **radeon** — из-за этого
  headless-свапчейн падает. Для lavapipe-прогонов:
  `env -u VK_ICD_FILENAMES -u DISPLAY VK_DRIVER_FILES=<lvp_icd.json>`.

## Что считается «проверено»

1. `cargo build --release --locked --features live` → exit 0;
2. `cargo test --locked -p voxelforge-world --lib` → не меньше, чем было до правки;
3. `nix build .#spirv` → если менялись шейдеры, они собираются;
4. headless 40 кадров → `exit=0 errors=0`, ожидаемые `cracks`/`bodies`;
5. **числа до/после** на одной сцене — без них правка не принимается.
