use std::path::Path;
use std::process::Command;

/// Собирает C-ядро статической библиотекой и линкует с ней тестовый крейт.
///
/// Без `cc`-крейта сознательно: у проекта нет ни одной внешней зависимости, и
/// `cargo build --locked` должен работать в офлайне. Хватит gcc и ar.
/// Статика, а не .so, чтобы бинарник запускался откуда угодно без rpath.
fn main() {
    /* Отпечаток сборки: без него невозможно отличить «фикс не сработал» от
     * «запустился старый бинарь». Печатается в старте окна. */
    /* В сборке Nix каталога .git нет (cleanSource), поэтому git-хеш получить
     * нельзя — «unknown». Флейк передаёт хеш переменной окружения. */
    let from_env = std::env::var("VF_BUILD_COMMIT").ok().filter(|s| !s.trim().is_empty());
    let git = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir("../..")
        .output();
    let commit = match (from_env, git) {
        (Some(v), _) => v,
        (None, Ok(o)) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "unknown".to_string(),
    };
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir("../..")
        .output()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false);
    println!("cargo:rustc-env=VF_BUILD_COMMIT={commit}{}", if dirty { "-dirty" } else { "" });
    println!("cargo:rerun-if-changed=../../.git/HEAD");

    /* МЕТАДАННЫЕ СБОРКИ ДЛЯ СНИМКА СЦЕНЫ (не для баннера).
     *
     * Снимок живёт дольше бинаря: его отдают, пересылают и открывают через
     * месяц другой сборкой. Поэтому в файл едет то, ЧЕМ ОН СНЯТ: полный хеш,
     * ПОЛНАЯ тема коммита (по ней ищут сборку, если хеш перечерри-пикали),
     * флаг грязного дерева, ветка и версия крейта.
     *
     * Значения берутся ЗДЕСЬ (на сборке), а не в рантайме: в песочнице Nix
     * .git нет, и рантайм-опрос вернул бы «unknown» даже для чистой сборки.
     * Переменные окружения — вход для флейка и для сборок без git. */
    let root = Path::new("../..");
    let git_out = |args: &[&str]| -> Option<String> {
        let o = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .ok()?;
        if !o.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
        (!s.is_empty()).then_some(s)
    };
    let env_or = |key: &str| std::env::var(key).ok().filter(|s| !s.trim().is_empty());
    /* Одна строка: значения уезжают в `cargo:rustc-env=`, перевод строки его
     * ломает, а тема коммита обязана остаться полной. */
    let one_line = |s: String| s.replace(['\n', '\r'], " ");
    let full = env_or("VF_BUILD_COMMIT_FULL")
        .or_else(|| git_out(&["rev-parse", "HEAD"]))
        .or_else(|| env_or("VF_BUILD_COMMIT"))
        .unwrap_or_else(|| "unknown".to_string());
    let subject = env_or("VF_BUILD_SUBJECT")
        .or_else(|| git_out(&["log", "-1", "--format=%s"]))
        .unwrap_or_else(|| "unknown".to_string());
    let dirty_flag = match env_or("VF_BUILD_DIRTY") {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        None => git_out(&["status", "--porcelain"]).is_some_and(|s| !s.is_empty()),
    };
    let branch = env_or("VF_BUILD_BRANCH")
        .or_else(|| git_out(&["rev-parse", "--abbrev-ref", "HEAD"]))
        .unwrap_or_else(|| "(detached)".to_string());
    let branch = match branch.as_str() {
        "HEAD" => "(detached)".to_string(),
        _ => branch,
    };
    println!("cargo:rustc-env=VF_GIT_COMMIT={}", one_line(full));
    println!("cargo:rustc-env=VF_GIT_SUBJECT={}", one_line(subject));
    println!(
        "cargo:rustc-env=VF_GIT_DIRTY={}",
        if dirty_flag { "1" } else { "0" }
    );
    println!("cargo:rustc-env=VF_GIT_BRANCH={}", one_line(branch));
    println!(
        "cargo:rustc-env=VF_CRATE_VERSION={}",
        std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "unknown".into())
    );
    /* Коммит и «грязность» меняются, когда двигается HEAD, ветка или индекс.
     * В worktree `.git` — файл-указатель, поэтому берём настоящий git-dir. */
    let gitdir = git_out(&["rev-parse", "--absolute-git-dir"])
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join(".git"));
    for p in [gitdir.join("HEAD"), gitdir.join("index")] {
        println!("cargo:rerun-if-changed={}", p.display());
    }
    if let Some(r) = git_out(&["rev-parse", "--git-path", "refs/heads"]) {
        let p = root.join(r);
        println!("cargo:rerun-if-changed={}", p.display());
    }
    println!("cargo:rerun-if-env-changed=VF_BUILD_COMMIT_FULL");
    println!("cargo:rerun-if-env-changed=VF_BUILD_SUBJECT");
    println!("cargo:rerun-if-env-changed=VF_BUILD_DIRTY");
    println!("cargo:rerun-if-env-changed=VF_BUILD_BRANCH");

    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let src = Path::new("../../c/voxelforge_core.c");
    let obj = format!("{out}/voxelforge_core.o");
    let lib = format!("{out}/libvoxelforge_core.a");

    let run = |cmd: &str, args: &[&str]| {
        let st = Command::new(cmd)
            .args(args)
            .status()
            .unwrap_or_else(|e| panic!("{cmd} не запустился: {e} (он есть в dev shell)"));
        assert!(st.success(), "{cmd} завершился с ошибкой");
    };

    run(
        "gcc",
        &[
            "-O2",
            "-std=c11",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-c",
            "-o",
            &obj,
            src.to_str().unwrap(),
        ],
    );
    // Живое окно (SDL3) собирается только с фичей `live`: без неё тестам
    // SDL и не нужен.
    let mut objs = vec![obj.clone()];
    if std::env::var("CARGO_FEATURE_LIVE").is_ok() {
        let view_src = Path::new("../../c/voxelforge_view.c");
        let view_obj = format!("{out}/voxelforge_view.o");
        let cflags = Command::new("pkg-config")
            .args(["--cflags", "sdl3"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        let mut args: Vec<String> = vec![
            "-O2".into(),
            "-std=c11".into(),
            "-fPIC".into(),
            "-Wall".into(),
            "-c".into(),
            "-o".into(),
            view_obj.clone(),
            view_src.to_str().unwrap().into(),
        ];
        for f in cflags.split_whitespace() {
            args.push(f.to_string());
        }
        let st = Command::new("gcc").args(&args).status().expect("gcc");
        assert!(st.success(), "voxelforge_view.c не собрался");
        objs.push(view_obj);
        println!("cargo:rustc-link-lib=dylib=SDL3");
        println!("cargo:rerun-if-changed=../../c/voxelforge_view.c");
        println!("cargo:rerun-if-changed=../../c/voxelforge_view.h");
    }
    let mut ar_args: Vec<String> = vec!["rcs".into(), lib.clone()];
    ar_args.extend(objs.iter().cloned());
    let st = Command::new("ar").args(&ar_args).status().expect("ar");
    assert!(st.success(), "ar");

    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=voxelforge_core");
    println!("cargo:rustc-link-lib=dylib=vulkan");
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-changed=../../c/voxelforge_core.h");
}
