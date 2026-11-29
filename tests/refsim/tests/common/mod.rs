//! Единый поиск каталога SPIR-V для интеграционных тестов refsim.
//!
//! Беда, из-за которой этот модуль появился: каждый тест звал
//! `find_shaders(None)`, а тот знает только `shaders/spv`. `nix build .#spirv`
//! (и `-o shaders/spv-out`, как написано в docs/agents/environment.md) кладёт
//! результат в `shaders/spv-out`, которого `find_shaders` не видел. Тест уходил
//! в `return`, `cargo test` печатал `ok`, и прогон был зелёным, ничего не
//! проверив.
//!
//! Поэтому здесь ОДИН порядок поиска и ОДНА строка отказа:
//!
//! 1. `VF_SHADERS` (явный путь; если там нет `solve.spv` — сказать об этом);
//! 2. `shaders/spv-out` — сюда пишет `nix build .#spirv -o shaders/spv-out`;
//! 3. `shaders/spv` — прежний ручной `glslc`-каталог;
//! 4. `nix build .#spirv --print-out-paths --no-link` (если `nix` есть в PATH
//!    и не выставлен `VF_NO_NIX`);
//! 5. иначе — ГРОМКИЙ skip: `SKIP: нет SPIR-V …` в stderr/stdout.
//!
//! Пути пробуются и относительно корня воркспейса (найденного вверх от
//! `CARGO_MANIFEST_DIR` по `flake.nix`), потому что `cargo test` запускает
//! бинарь с cwd = каталог пакета (`tests/refsim`), а не корень репозитория.
#![allow(dead_code)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// Печать В ОБХОД захвата libtest.
///
/// `cargo test` перехватывает `print!`/`eprint!` каждого теста и показывает
/// их только для упавших — поэтому `eprintln!("SKIP: …")` из «успешно
/// пройденного» теста в обычном прогоне не видно. Захват стоит на уровне
/// макросов std; запись прямо в поток (`stderr().write_all`) идёт в настоящий
/// дескриптор и доходит до терминала всегда. Это и есть смысл задачи: skip
/// обязан быть виден в итоге, а не тонуть в тишине.
pub fn loud(line: &str) {
    let _ = writeln!(std::io::stderr(), "{line}");
    let _ = std::io::stderr().flush();
}

/// Признак валидного каталога шейдеров: тот же критерий, что у
/// `voxelforge_world::sim::find_shaders` — в каталоге есть `solve.spv`.
fn is_shader_dir(dir: &Path) -> bool {
    dir.join("solve.spv").is_file()
}

/// Корень воркспейса: вверх от манифеста пакета до каталога с `flake.nix`.
fn workspace_root() -> Option<PathBuf> {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        if dir.join("flake.nix").is_file() || dir.join("Cargo.lock").is_file() {
            return Some(dir);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// Результат `nix build .#spirv`. Фолбэк выключен, если выставлен `VF_NO_NIX`
/// (в CI шейдеры обязана дать сама проверка, а не побочная сборка из теста).
fn nix_spirv() -> Option<PathBuf> {
    if std::env::var_os("VF_NO_NIX").is_some() {
        eprintln!("SPIR-V: nix-фолбэк выключен (VF_NO_NIX)");
        return None;
    }
    let root = workspace_root()?;
    if !root.join("flake.nix").is_file() {
        return None;
    }
    eprintln!("SPIR-V: пробую `nix build .#spirv` в {}", root.display());
    let out = Command::new("nix")
        .args(["build", ".#spirv", "--print-out-paths", "--no-link"])
        .current_dir(&root)
        .output()
        .ok()?;
    if !out.status.success() {
        eprintln!(
            "SPIR-V: `nix build .#spirv` не удался: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let p = PathBuf::from(s.lines().last().unwrap_or("").trim());
    is_shader_dir(&p).then_some(p)
}

fn resolve() -> Option<PathBuf> {
    // 1. явный путь.
    if let Ok(v) = std::env::var("VF_SHADERS") {
        if !v.is_empty() {
            let d = PathBuf::from(&v);
            if is_shader_dir(&d) {
                eprintln!("SPIR-V: VF_SHADERS={}", d.display());
                return Some(d);
            }
            eprintln!("SPIR-V: VF_SHADERS={v}, но записи solve.spv там нет — ищу дальше");
        }
    }

    // 2–3. известные каталоги: относительно cwd и относительно корня воркспейса.
    let mut roots: Vec<PathBuf> = vec![PathBuf::new()];
    if let Some(r) = workspace_root() {
        roots.push(r);
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    for rel in ["shaders/spv-out", "shaders/spv"] {
        for root in &roots {
            let p = root.join(rel);
            if is_shader_dir(&p) {
                eprintln!("SPIR-V: {}", p.display());
                return Some(p);
            }
        }
    }

    // 4. собрать через nix.
    if let Some(p) = nix_spirv() {
        eprintln!("SPIR-V: nix build .#spirv -> {}", p.display());
        return Some(p);
    }

    None
}

/// Каталог с SPIR-V или `None`, если его нет ни одним из способов выше.
/// Результат кешируется на процесс, чтобы поиск/сборка шёл один раз.
pub fn shaders() -> Option<PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(resolve).clone()
}

/// То же, но с громким пропуском: печатает строку `SKIP: нет SPIR-V …`,
/// которую видно и в обычном выводе `cargo test`, и в `--nocapture`.
///
/// `what` — что именно не проверено (имя теста), чтобы в логе было ясно,
/// какое покрытие потеряно.
pub fn shaders_or_skip(what: &str) -> Option<PathBuf> {
    match shaders() {
        Some(p) => Some(p),
        None => {
            loud(&format!(
                "SKIP: нет SPIR-V — тест `{what}` НЕ ВЫПОЛНЕН (соберите шейдеры: \
                 `nix build .#spirv -o shaders/spv-out`, либо выставьте VF_SHADERS)"
            ));
            None
        }
    }
}

/// Есть ли откуда запускать Vulkan (мягкий рендер lavapipe тоже годится).
pub fn vulkan_ready() -> bool {
    std::env::var("VK_ICD_FILENAMES")
        .map(|v| !v.is_empty())
        .unwrap_or(false)
        || std::env::var("VK_DRIVER_FILES")
            .map(|v| !v.is_empty())
            .unwrap_or(false)
        || Path::new("/dev/dri").exists()
}

/// Громкий пропуск по отсутствию Vulkan.
pub fn require_vulkan(what: &str) -> bool {
    if vulkan_ready() {
        return true;
    }
    loud(&format!(
        "SKIP: нет Vulkan-драйвера — тест `{what}` НЕ ВЫПОЛНЕН \
         (нужен VK_ICD_FILENAMES на lavapipe или /dev/dri)"
    ));
    false
}
