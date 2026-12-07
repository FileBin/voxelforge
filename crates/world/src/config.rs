//! Числа, которые владелец крутит БЕЗ пересборки: два файла `ключ = значение`.
//!
//! Файлы лежат в репозитории, в каталоге `config/`, — это дефолт для всех.
//!
//! - `config/physics.conf` — свойства мира: гравитация, трение, жёсткость удара,
//!   порог раскола, подшаги/итерации, порог сна. Не зависит от того, ЧТО мы
//!   в мир ставим.
//! - `config/scene.conf` — что и как ставится в мир: снаряд (масса/радиус/скорость),
//!   пул снарядов, границы мира, стартовая плита, разброс случайных выстрелов.
//!
//! Файлы ищутся НЕЗАВИСИМО, каждый в своём порядке:
//!   1. `$VF_PHYSICS_CONF` / `$VF_SCENE_CONF` (путь целиком);
//!   2. `./physics.conf` / `./scene.conf` (личный оверрайд рядом с запуском);
//!   3. `$XDG_CONFIG_HOME/voxelforge/physics.conf` (или `~/.config/voxelforge/…`).
//!
//! Нет файла — встроенные значения, БЕЗ ошибки: движок работает как раньше.
//!
//! Формат — без serde (в крейте нет зависимостей): `ключ = значение`, `#` до
//! конца строки — комментарий. Неизвестный ключ — предупреждение в stderr, но
//! мир продолжает считаться; кривое значение — предупреждение и встроенный
//! дефолт для этого ключа. Опечатка в имени файла не должна ронять физику.
//!
//! ЧЕГО ЗДЕСЬ НЕТ И НЕ БУДЕТ: ёмкости буферов (`MAX_BODIES_CAP`,
//! `MAX_POOL_TETS`, `MAX_PAIRS`, `MAX_EVENTS`, `MAX_CHANGES`, `SDF_STRIDE`).
//! Это РАСКЛАДКА памяти: их смена ломает буферы, снимки и шейдеры, поэтому
//! они остаются константами в `sim.rs` и `live.rs`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Встроенные дефолты — ОДНИ на весь крейт. `live::DENSITY` и прочие
/// публичные константы ссылаются сюда, чтобы «дефолт в файле» и «дефолт в
/// коде» не разъехались.
pub const DEFAULT_DENSITY: f64 = 420.0;
pub const DEFAULT_MIN_TETS: usize = 20;
pub const DEFAULT_MAX_BULLETS: usize = 12;
pub const DEFAULT_SUBSTEPS: u32 = 2;
pub const DEFAULT_ITERATIONS: u32 = 50;
/// Срок жизни снаряда, такты (8 с при 20 Гц).
pub const DEFAULT_BULLET_TTL_TICKS: u64 = 160;

/// Физика мира. Значения по умолчанию — ровно те, с которыми мир жил до
/// появления файла: без конфига поведение не меняется ни на бит.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Physics {
    /// кг/м³. Масса любого тела = плотность × объём его тетов.
    pub density: f64,
    /// м/с².
    pub gravity: f32,
    /// Доля избытка глубины, снимаемая за ТАКТ (депенетрация).
    pub beta: f32,
    /// м/с × шаг: предел позиционной коррекции. В контакте больше не читается,
    /// но едет в параметрах такта и в снимке — менять только осознанно.
    pub max_push: f32,
    /// м: насколько «на подходе» считается пара (маржа контакта).
    pub margin: f32,
    /// Сухое трение в контакте, 0…1.
    pub friction: f32,
    /// Угловое демпфирование, 1/с. ОДНО на все формы (см. `Params::default`).
    pub ang_damp: f32,
    /// Упругость тел, 0…0.9 (0 — неупругий удар).
    pub restitution: f32,
    /// Упругость статики (пол/стены), 0…0.9.
    pub rest_static: f32,
    /// Дж: минимальная энергия удара, которая колет тело.
    pub fracture_energy: f32,
    /// Тетов: часть меньше этого числа не рождается.
    pub min_tets: usize,
    /// Подшагов на такт (цена такта ≈ подшаги × итерации).
    pub substeps: u32,
    /// Итераций солвера на подшаг.
    pub iterations: u32,
    /// м/с: масштаб порога сна (смещение за окно покоя).
    pub sleep_speed: f32,
    /// с: окно покоя, после которого тело засыпает.
    pub sleep_time: f32,
    /// Дебаггер кадров: тактов истории в кольце трейса (`trace_ticks`).
    pub trace_ticks: usize,
    /// Пар на такт в записи трейса; 0 — без лимита.
    pub trace_max_pairs: usize,
    /// Контактов на такт в записи трейса; 0 — без лимита.
    pub trace_max_contacts: usize,
    /// ПРОТОТИП «ЦЕНТР + МОМЕНТ»: пятно контакта пары свёрнуто в ОДНУ связь
    /// в центре `c` с суммарным импульсом `J` и моментом от разброса `τ`
    /// (`solve_contacts.comp`, бит 1024 `pc.hi.w`). `false` — прежний путь
    /// по точкам, бит в бит. `manifold = points|center`, env `VF_MANIFOLD`.
    pub manifold_center: bool,
}

impl Default for Physics {
    fn default() -> Self {
        Self {
            density: DEFAULT_DENSITY,
            gravity: 9.81,
            beta: 0.2,
            max_push: 0.55,
            margin: 5e-4,
            /* 0.45 — трение ЖИВОЙ сцены (в `Params::default` 0.7 — базовое
             * число солвера для проб и эталона; мир всегда переопределял его
             * на 0.45 в `scene_plate`). Файл описывает мир, поэтому здесь 0.45:
             * иначе первый же запуск без конфига поменял бы физику. */
            friction: 0.45,
            ang_damp: 1.5,
            restitution: 0.0,
            rest_static: 0.0,
            fracture_energy: 150.0,
            min_tets: DEFAULT_MIN_TETS,
            substeps: DEFAULT_SUBSTEPS,
            iterations: DEFAULT_ITERATIONS,
            sleep_speed: 0.05,
            sleep_time: 0.5,
            trace_ticks: 8,
            trace_max_pairs: 0,
            trace_max_contacts: 0,
            manifold_center: true,
        }
    }
}

/// Что и как ставится в мир.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scene {
    /// кг: масса снаряда.
    pub bullet_mass: f64,
    /// м: радиус шара-снаряда.
    pub bullet_radius: f64,
    /// м/с: скорость выстрела по умолчанию (кнопка/--shots).
    pub bullet_speed: f64,
    /// Сколько снарядов живёт одновременно.
    pub max_bullets: usize,
    /// м: минимум ящика мира.
    pub world_lo: [f32; 3],
    /// м: максимум ящика мира.
    pub world_hi: [f32; 3],
    /// м: шаг сетки широкой фазы (ячейка мира).
    pub cell: f32,
    /// м: ребро стартовой плиты-куба.
    pub plate_size: f64,
    /// м: центр плиты; `y = auto` — поставить на пол по её же тетам.
    pub plate_pos: [f64; 3],
    /// м/с: нижняя граница скорости случайных выстрелов (VF_RANDOM_SHOTS).
    pub random_speed_min: f64,
    /// м/с: верхняя граница скорости случайных выстрелов.
    pub random_speed_max: f64,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            bullet_mass: 8.0,
            bullet_radius: 0.14,
            bullet_speed: 26.0,
            max_bullets: DEFAULT_MAX_BULLETS,
            world_lo: [-8.0, 0.0, -8.0],
            world_hi: [8.0, 10.0, 8.0],
            cell: 0.30,
            plate_size: 1.12,
            // y = NaN — «поставить на пол» (высота считается по тетам плиты).
            plate_pos: [0.0, f64::NAN, 0.0],
            random_speed_min: 16.0,
            random_speed_max: 36.0,
        }
    }
}

/// Итог загрузки обоих файлов.
pub struct Config {
    pub physics: Physics,
    pub scene: Scene,
}

static CFG: OnceLock<Config> = OnceLock::new();

/// Загрузить (один раз на процесс) и напечатать две строки `[config] …`.
/// Вызывается в начале `main` — до создания устройства и окна.
pub fn load() -> &'static Config {
    let c = CFG.get_or_init(build);
    announce(c);
    c
}

/// Печать источника — ОДИН раз на процесс (повторные `load`/`get` молчат).
fn announce(c: &Config) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let lines = (c.physics_path_str(), c.scene_path_str());
    let _ = c;
    ONCE.call_once(|| {
        eprintln!("[config] physics: {}", lines.0);
        eprintln!("[config] scene: {}", lines.1);
    });
}

/// Действующие значения. Первый вызов грузит файлы; строки `[config] …`
/// печатает ТОЛЬКО `load()` (в начале `main`), а не каждое обращение.
pub fn get() -> &'static Config {
    CFG.get_or_init(build)
}

/// Удобные сокращения — их и читает физика.
pub fn physics() -> &'static Physics {
    &get().physics
}

pub fn scene() -> &'static Scene {
    &get().scene
}

/// `--print-config` в аргументах? Пробы зовут эту проверку первым делом.
pub fn print_config_requested() -> bool {
    std::env::args().any(|a| a == "--print-config")
}

/// `"путь (ключей N)"` или `"встроенные значения"` для physics.
pub fn physics_source() -> &'static str {
    get().physics_path_str()
}

/// То же для scene.
pub fn scene_source() -> &'static str {
    get().scene_path_str()
}

impl Config {
    fn physics_path_str(&self) -> &'static str {
        let _ = self;
        PHYS_LINE.get().map(|s| s.as_str()).unwrap_or("встроенные значения")
    }
    fn scene_path_str(&self) -> &'static str {
        let _ = self;
        SCENE_LINE.get().map(|s| s.as_str()).unwrap_or("встроенные значения")
    }
}

static PHYS_LINE: OnceLock<String> = OnceLock::new();
static SCENE_LINE: OnceLock<String> = OnceLock::new();

fn build() -> Config {
    let mut physics = Physics::default();
    let mut scene = Scene::default();

    let (physics_path, physics_keys) = match find("VF_PHYSICS_CONF", "physics.conf") {
        Some(p) => apply_physics(&p, &mut physics),
        None => (None, 0),
    };
    let (scene_path, scene_keys) = match find("VF_SCENE_CONF", "scene.conf") {
        Some(p) => apply_scene(&p, &mut scene),
        None => (None, 0),
    };
    /* переменные окружения перекрывают файл: так юзер меняет одно число,
     * не трогая репозиторный дефолт */
    let env_keys = apply_env(&mut physics, &mut scene);

    let phys_line = match (&physics_path, physics_keys) {
        (Some(p), n) => format!("{} (ключей {n})", p.display()),
        (None, _) => "встроенные значения".to_string(),
    } + &if env_keys > 0 { format!(" + {env_keys} из окружения") } else { String::new() };
    let scene_line = match (&scene_path, scene_keys) {
        (Some(p), n) => format!("{} (ключей {n})", p.display()),
        (None, _) => "встроенные значения".to_string(),
    };
    // OnceLock::set в неудаче (кто-то уже поставил) не беда: строки те же.
    let _ = PHYS_LINE.set(phys_line);
    let _ = SCENE_LINE.set(scene_line);

    Config { physics, scene }
}

/// Файл ищется в порядке: `$env`, `./имя`, XDG.
fn find(env: &str, name: &str) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(env) {
        let p = PathBuf::from(v);
        if p.as_os_str().is_empty() {
            // Пустая переменная — «не задано», а не «читать корень».
        } else if p.is_file() {
            return Some(p);
        } else {
            eprintln!(
                "[config] {env}={} — файла нет, ищу {name} по обычным местам",
                p.display()
            );
        }
    }
    let local = PathBuf::from(name);
    if local.is_file() {
        return Some(local);
    }
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
    if let Some(base) = base {
        let p = base.join("voxelforge").join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    /* ДЕФОЛТЫ РЕПОЗИТОРИЯ. Раппер `nix run .#live` подставляет сюда файл из
     * сборки (он лежит в замыкании), поэтому «как у всех» работает и без
     * локальных файлов — а `./имя` и XDG выше по-прежнему главнее. */
    let stem = name.trim_end_matches(".conf").to_ascii_uppercase();
    let key = format!("VF_{stem}_CONF_DEFAULT");
    if let Some(v) = std::env::var_os(&key) {
        let p = PathBuf::from(v);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Число из окружения: `VF_<КЛЮЧ>` (регистр ключа в верхнем).
fn env_num<T: std::str::FromStr>(key: &str) -> Option<T> {
    let name = format!("VF_{}", key.to_ascii_uppercase());
    std::env::var(name).ok()?.trim().parse::<T>().ok()
}

/// Перекрытие файла переменными окружения: побеждает всё, кроме `--load` снимка.
fn apply_env(physics: &mut Physics, scene: &mut Scene) -> usize {
    let mut n = 0usize;
    macro_rules! pf {
        ($key:literal, $field:ident, $ty:ty) => {
            if let Some(v) = env_num::<$ty>($key) {
                physics.$field = v;
                n += 1;
            }
        };
    }
    pf!("density", density, f64);
    pf!("gravity", gravity, f32);
    pf!("beta", beta, f32);
    pf!("max_push", max_push, f32);
    pf!("margin", margin, f32);
    pf!("friction", friction, f32);
    pf!("ang_damp", ang_damp, f32);
    pf!("restitution", restitution, f32);
    pf!("rest_static", rest_static, f32);
    pf!("fracture_energy", fracture_energy, f32);
    pf!("min_tets", min_tets, usize);
    pf!("substeps", substeps, u32);
    pf!("iterations", iterations, u32);
    pf!("sleep_speed", sleep_speed, f32);
    pf!("sleep_time", sleep_time, f32);
    /* Строковый флаг: `VF_MANIFOLD=center|points` перекрывает файл. */
    if let Ok(v) = std::env::var("VF_MANIFOLD")
        && let Some(x) = manifold_flag(&v) {
            physics.manifold_center = x;
            n += 1;
        }
    macro_rules! sf {
        ($key:literal, $field:ident, $ty:ty) => {
            if let Some(v) = env_num::<$ty>($key) {
                scene.$field = v;
                n += 1;
            }
        };
    }
    sf!("bullet_mass", bullet_mass, f64);
    sf!("bullet_radius", bullet_radius, f64);
    sf!("bullet_speed", bullet_speed, f64);
    sf!("max_bullets", max_bullets, usize);
    sf!("cell", cell, f32);
    sf!("plate_size", plate_size, f64);
    sf!("random_speed_min", random_speed_min, f64);
    sf!("random_speed_max", random_speed_max, f64);
    n
}

/// Разбор `ключ = значение # комментарий`. Возвращает пары в порядке файла.
fn parse_file(path: &PathBuf) -> Option<Vec<(String, String, usize)>> {
    let Ok(text) = std::fs::read_to_string(path) else {
        eprintln!("[config] {}: не прочитать — беру встроенные для этого файла", path.display());
        return None;
    };
    let mut out = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            eprintln!(
                "[config] {}:{}: нет '=' в строке «{}» — строка пропущена",
                path.display(),
                ln + 1,
                raw.trim()
            );
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        if key.is_empty() {
            continue;
        }
        out.push((key, v.trim().to_string(), ln + 1));
    }
    Some(out)
}

/// Строка → число; ошибка печатается с именем файла и строкой.
fn num<T: std::str::FromStr>(path: &Path, ln: usize, key: &str, v: &str) -> Option<T> {
    match v.trim().parse::<T>() {
        Ok(x) => Some(x),
        Err(_) => {
            eprintln!(
                "[config] {}:{ln}: {key} = «{v}» — не число, беру встроенный дефолт",
                path.display()
            );
            None
        }
    }
}

fn vec3(path: &Path, ln: usize, key: &str, v: &str) -> Option<[f64; 3]> {
    let parts: Vec<&str> = v.split(',').map(|s| s.trim()).collect();
    if parts.len() != 3 {
        eprintln!(
            "[config] {}:{ln}: {key} = «{v}» — нужно три числа через запятую",
            path.display()
        );
        return None;
    }
    let mut out = [0.0f64; 3];
    for (i, p) in parts.iter().enumerate() {
        /* `auto` допустим только для Y плиты: высоту считает сцена по тетам. */
        if i == 1 && p.eq_ignore_ascii_case("auto") {
            out[i] = f64::NAN;
            continue;
        }
        match p.parse::<f64>() {
            Ok(x) => out[i] = x,
            Err(_) => {
                eprintln!(
                    "[config] {}:{ln}: {key}[{i}] = «{p}» — не число/не auto",
                    path.display()
                );
                return None;
            }
        }
    }
    Some(out)
}

/// `manifold = points|center` → `bool` (center = true). Неизвестное — None.
fn manifold_flag(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "center" | "centre" => Some(true),
        "points" | "point" => Some(false),
        _ => None,
    }
}

fn apply_physics(path: &PathBuf, p: &mut Physics) -> (Option<PathBuf>, usize) {
    let Some(lines) = parse_file(path) else {
        return (None, 0);
    };
    let def = Physics::default();
    let mut n = 0usize;
    for (key, v, ln) in lines {
        let ok = match key.as_str() {
            "density" => num::<f64>(path, ln, &key, &v).map(|x| p.density = x).is_some(),
            "gravity" => num::<f32>(path, ln, &key, &v).map(|x| p.gravity = x).is_some(),
            "beta" => num::<f32>(path, ln, &key, &v).map(|x| p.beta = x).is_some(),
            "max_push" => num::<f32>(path, ln, &key, &v).map(|x| p.max_push = x).is_some(),
            "margin" => num::<f32>(path, ln, &key, &v).map(|x| p.margin = x).is_some(),
            "friction" => num::<f32>(path, ln, &key, &v).map(|x| p.friction = x).is_some(),
            "ang_damp" => num::<f32>(path, ln, &key, &v).map(|x| p.ang_damp = x).is_some(),
            "restitution" => num::<f32>(path, ln, &key, &v)
                .map(|x| p.restitution = x.clamp(0.0, 0.9))
                .is_some(),
            "rest_static" => num::<f32>(path, ln, &key, &v)
                .map(|x| p.rest_static = x.clamp(0.0, 0.9))
                .is_some(),
            "fracture_energy" => num::<f32>(path, ln, &key, &v)
                .map(|x| p.fracture_energy = x)
                .is_some(),
            "min_tets" => num::<usize>(path, ln, &key, &v)
                .map(|x| p.min_tets = x.max(1))
                .is_some(),
            "substeps" => num::<u32>(path, ln, &key, &v)
                .map(|x| p.substeps = x.clamp(1, 64))
                .is_some(),
            "iterations" => num::<u32>(path, ln, &key, &v)
                .map(|x| p.iterations = x.clamp(1, 512))
                .is_some(),
            "sleep_speed" => num::<f32>(path, ln, &key, &v)
                .map(|x| p.sleep_speed = x.max(0.0))
                .is_some(),
            "sleep_time" => num::<f32>(path, ln, &key, &v)
                .map(|x| p.sleep_time = x.max(0.0))
                .is_some(),
            "trace_ticks" => num::<usize>(path, ln, &key, &v)
                .map(|x| p.trace_ticks = x.max(1))
                .is_some(),
            "trace_max_pairs" => num::<usize>(path, ln, &key, &v)
                .map(|x| p.trace_max_pairs = x)
                .is_some(),
            "trace_max_contacts" => num::<usize>(path, ln, &key, &v)
                .map(|x| p.trace_max_contacts = x)
                .is_some(),
            "manifold" => match manifold_flag(&v) {
                Some(x) => {
                    p.manifold_center = x;
                    true
                }
                None => {
                    eprintln!(
                        "[config] {}:{ln}: manifold = «{v}» — нужно points|center, беру встроенный дефолт",
                        path.display()
                    );
                    false
                }
            },
            _ => {
                eprintln!(
                    "[config] {}:{ln}: неизвестный ключ «{key}» — пропущен (physics)",
                    path.display()
                );
                false
            }
        };
        if ok {
            n += 1;
        }
    }
    if p.substeps == 0 {
        p.substeps = def.substeps;
    }
    /* Отрицательный порог сна — не «сразу спать», а дефолт: иначе мир
     * засыпает на первом такте и это выглядит как «физика встала». */
    if p.sleep_time.is_nan() || p.sleep_time <= 0.0 {
        p.sleep_time = def.sleep_time;
    }
    (Some(path.clone()), n)
}

fn apply_scene(path: &PathBuf, s: &mut Scene) -> (Option<PathBuf>, usize) {
    let Some(lines) = parse_file(path) else {
        return (None, 0);
    };
    let mut n = 0usize;
    for (key, v, ln) in lines {
        let ok = match key.as_str() {
            "bullet_mass" => num::<f64>(path, ln, &key, &v)
                .map(|x| s.bullet_mass = x.max(1e-6))
                .is_some(),
            "bullet_radius" => num::<f64>(path, ln, &key, &v)
                .map(|x| s.bullet_radius = x.max(1e-6))
                .is_some(),
            "bullet_speed" => num::<f64>(path, ln, &key, &v)
                .map(|x| s.bullet_speed = x)
                .is_some(),
            "max_bullets" => num::<usize>(path, ln, &key, &v)
                .map(|x| s.max_bullets = x.max(1))
                .is_some(),
            "world_lo" => vec3(path, ln, &key, &v)
                .map(|x| s.world_lo = [x[0] as f32, x[1] as f32, x[2] as f32])
                .is_some(),
            "world_hi" => vec3(path, ln, &key, &v)
                .map(|x| s.world_hi = [x[0] as f32, x[1] as f32, x[2] as f32])
                .is_some(),
            "cell" => num::<f32>(path, ln, &key, &v)
                .map(|x| s.cell = x.max(1e-3))
                .is_some(),
            "plate_size" => num::<f64>(path, ln, &key, &v)
                .map(|x| s.plate_size = x.max(0.14))
                .is_some(),
            "plate_pos" => vec3(path, ln, &key, &v).map(|x| s.plate_pos = x).is_some(),
            "random_speed_min" => num::<f64>(path, ln, &key, &v)
                .map(|x| s.random_speed_min = x)
                .is_some(),
            "random_speed_max" => num::<f64>(path, ln, &key, &v)
                .map(|x| s.random_speed_max = x)
                .is_some(),
            _ => {
                eprintln!(
                    "[config] {}:{ln}: неизвестный ключ «{key}» — пропущен (scene)",
                    path.display()
                );
                false
            }
        };
        if ok {
            n += 1;
        }
    }
    if s.random_speed_max < s.random_speed_min {
        s.random_speed_max = s.random_speed_min;
    }
    (Some(path.clone()), n)
}

/// Печать всех действующих значений с единицами и путями файлов.
/// `--print-config` в бинарях зовёт это и выходит с кодом 0.
pub fn print_all() {
    let c = get();
    let p = c.physics;
    let s = c.scene;
    println!("[config] physics: {}", c.physics_path_str());
    let ph = [
        ("density", fnum(p.density), "кг/м³", "плотность: масса = плотность × объём"),
        ("gravity", fnum(p.gravity as f64), "м/с²", "гравитация"),
        ("beta", fnum(p.beta as f64), "—", "доля избытка глубины за такт"),
        ("max_push", fnum(p.max_push as f64), "м/с·шаг", "предел позиционной коррекции"),
        ("margin", fnum(p.margin as f64), "м", "маржа контакта"),
        ("friction", fnum(p.friction as f64), "—", "сухое трение 0…1"),
        ("ang_damp", fnum(p.ang_damp as f64), "1/с", "угловое демпфирование"),
        ("restitution", fnum(p.restitution as f64), "—", "упругость тел 0…0.9"),
        ("rest_static", fnum(p.rest_static as f64), "—", "упругость статики 0…0.9"),
        ("fracture_energy", fnum(p.fracture_energy as f64), "Дж", "порог раскола"),
        ("min_tets", p.min_tets.to_string(), "тетов", "минимальная часть"),
        ("substeps", p.substeps.to_string(), "шт", "подшагов на такт"),
        ("iterations", p.iterations.to_string(), "шт", "итераций солвера на подшаг"),
        ("sleep_speed", fnum(p.sleep_speed as f64), "м/с", "масштаб порога сна"),
        ("sleep_time", fnum(p.sleep_time as f64), "с", "окно покоя"),
        (
            "manifold",
            if p.manifold_center { "center" } else { "points" }.to_string(),
            "—",
            "пятно пары: одна связь «центр+момент» или точки (прототип)",
        ),
    ];
    for (k, v, u, d) in ph {
        println!("  {k:<16} = {v:<10} {u:<8} # {d}");
    }
    println!("[config] scene: {}", c.scene_path_str());
    let sc: [(&str, String, &str, &str); 11] = [
        ("bullet_mass", fnum(s.bullet_mass), "кг", "масса снаряда"),
        ("bullet_radius", fnum(s.bullet_radius), "м", "радиус шара-снаряда"),
        ("bullet_speed", fnum(s.bullet_speed), "м/с", "скорость выстрела"),
        ("max_bullets", s.max_bullets.to_string(), "шт", "снарядов одновременно"),
        ("world_lo", fmt3(s.world_lo), "м", "минимум ящика мира"),
        ("world_hi", fmt3(s.world_hi), "м", "максимум ящика мира"),
        ("cell", fnum(s.cell as f64), "м", "ячейка широкой фазы"),
        ("plate_size", fnum(s.plate_size), "м", "ребро стартовой плиты"),
        ("plate_pos", fmt3f(s.plate_pos), "м", "центр плиты (y=auto — на пол)"),
        ("random_speed_min", fnum(s.random_speed_min), "м/с", "низ случайных выстрелов"),
        ("random_speed_max", fnum(s.random_speed_max), "м/с", "верх случайных выстрелов"),
    ];
    for (k, v, u, d) in sc {
        println!("  {k:<16} = {v:<10} {u:<8} # {d}");
    }
    println!(
        "  # ёмкости буферов (MAX_BODIES_CAP, MAX_POOL_TETS, MAX_PAIRS, MAX_EVENTS, MAX_CHANGES, SDF_STRIDE) — не в конфиге: это раскладка памяти"
    );
}

/// Число без хвоста плавающей точки: 9.81, 0.0005, 26 — а не 9.8100004196167.
fn fnum(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let mut s = format!("{v:.6}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

fn fmt3(v: [f32; 3]) -> String {
    format!("{},{},{}", fnum(v[0] as f64), fnum(v[1] as f64), fnum(v[2] as f64))
}

fn fmt3f(v: [f64; 3]) -> String {
    let y = if v[1].is_nan() {
        "auto".to_string()
    } else {
        fnum(v[1])
    };
    format!("{},{},{}", fnum(v[0]), y, fnum(v[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Без файлов действуют ровно прежние числа: это и есть «поведение не
    /// меняется». Проверяем ключевые, а не все — остальные видны в print.
    #[test]
    fn defaults_are_the_old_hardcoded_numbers() {
        let p = Physics::default();
        assert_eq!(p.density, 420.0);
        assert_eq!(p.gravity, 9.81);
        assert_eq!(p.beta, 0.2);
        assert_eq!(p.margin, 5e-4);
        assert_eq!(p.friction, 0.45);
        assert_eq!(p.ang_damp, 1.5);
        assert_eq!(p.restitution, 0.0);
        assert_eq!(p.fracture_energy, 150.0);
        assert_eq!(p.min_tets, 20);
        assert_eq!((p.substeps, p.iterations), (2, 50));
        assert_eq!((p.sleep_speed, p.sleep_time), (0.05, 0.5));

        let s = Scene::default();
        assert_eq!((s.bullet_mass, s.bullet_radius, s.bullet_speed), (8.0, 0.14, 26.0));
        assert_eq!(s.max_bullets, 12);
        assert_eq!(s.world_lo, [-8.0, 0.0, -8.0]);
        assert_eq!(s.world_hi, [8.0, 10.0, 8.0]);
        assert_eq!(s.cell, 0.30);
        assert_eq!(s.plate_size, 1.12);
        assert!(s.plate_pos[1].is_nan(), "y плиты по умолчанию auto");
        assert_eq!((s.random_speed_min, s.random_speed_max), (16.0, 36.0));
    }

    #[test]
    fn manifold_flag_parses_both_and_default_is_center() {
        /* Дефолт — center (решение владельца): свёртка доказана числами.
         * Режим в тесте ставим ЯВНО, чтобы тест не зависел от дефолта. */
        assert!(Physics::default().manifold_center, "по умолчанию — center");
        assert_eq!(manifold_flag("points"), Some(false));
        assert_eq!(manifold_flag(" CENTER "), Some(true));
        assert_eq!(manifold_flag("bogus"), None);
        let dir = std::env::temp_dir().join(format!("vf-conf-man-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("physics.conf");
        std::fs::write(&f, "manifold = points\n").unwrap();
        let mut p = Physics::default();
        let (_, n) = apply_physics(&f, &mut p);
        assert!(!p.manifold_center, "файл points перекрывает дефолт");
        assert_eq!(n, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parser_reads_numbers_vectors_and_comments() {
        let dir = std::env::temp_dir().join(format!("vf-conf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("physics.conf");
        std::fs::write(
            &f,
            "# комментарий\n density = 840   # вдвое плотнее\nsubsteps = 4\nкакой_то_ключ = 1\nfriction = abc\n",
        )
        .unwrap();
        let mut p = Physics::default();
        let (_, n) = apply_physics(&f, &mut p);
        assert_eq!(p.density, 840.0);
        assert_eq!(p.substeps, 4);
        assert_eq!(p.friction, 0.45, "кривое значение — встроенный дефолт");
        assert_eq!(n, 2, "считаются только применённые ключи");

        let s = dir.join("scene.conf");
        std::fs::write(&s, "plate_pos = 1.5, auto, -2\nworld_hi = 4, 3, 4\n").unwrap();
        let mut sc = Scene::default();
        apply_scene(&s, &mut sc);
        assert_eq!(sc.plate_pos[0], 1.5);
        assert!(sc.plate_pos[1].is_nan());
        assert_eq!(sc.world_hi, [4.0, 3.0, 4.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
