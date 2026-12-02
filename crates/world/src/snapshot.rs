//! СНИМОК СЦЕНЫ: текстовый JSON со всем, что нужно, чтобы поднять тот же мир.
//!
//! Зачем: пользователь видит глюк в живом окне, жмёт F5 — и отдаёт файл. Мир,
//! поднятый из этого файла, обязан продолжиться с того же такта: те же тела,
//! позы, скорости, ω, массы, теты, запечённые поля, счётчики и состояние сна.
//!
//! Здесь — только ДАННЫЕ и их JSON-представление (без GPU и без `Live`):
//! снятие/установку делает `live.rs` (у него доступ к телам и устройству).
//! Парсер и писатель свои, потому что у крейта нет зависимостей: serde сюда
//! тянуть ради одного формата — лишняя сотня крейтов в `nix build`.
//!
//! Формат описан в `docs/scene-snapshot.md`.

use std::collections::BTreeMap;

/// Версия снимка (модели файла). Целое, растёт на ЛЮБОЕ изменение модели или
/// полей: новое поле тела, новый вид, смена смысла поля, смена единиц. Простое
/// переименование в коде — не изменение: файл остаётся читаемым.
///
/// Почему так строго: снимок живёт дольше бинаря. Файл, снятый другой моделью,
/// нельзя «дочитать на глаз» — его надо отвергнуть с числами, а не превратить в
/// мир с нулями в новых полях.
/// Версия 3: статика — ОБЫЧНОЕ ТЕЛО в буфере тел (нулевые обратные масса и
/// момент, поле из примитивов), а не отдельный список контактов. Снимок версии
/// 2 читается: его блок `static` конвертируется в статик-тело (см. `from_json`).
pub const VERSION: u32 = 3;
/// Версии, которые ещё ЧИТАЮТСЯ (с конвертацией). В файл всегда пишется
/// `VERSION`; список нужен только на чтение.
pub const READABLE_VERSIONS: [u32; 2] = [2, 3];
/// Метка формата: отличает наш JSON от любого другого.
pub const MAGIC: &str = "voxelforge-scene-snapshot";

/// ЧЕМ СНЯТ СНИМОК. Заполняется на СБОРКЕ (`build.rs` через `cargo:rustc-env`),
/// а не в рантайме: в песочнице Nix каталога `.git` нет, и опрос в рантайме
/// вернул бы «unknown» даже для чистой сборки. Смысл полей — чтобы по файлу
/// можно было найти сборку: сначала по `commit`, а если его перечерри-пикали —
/// по полной `subject` (`git log --all --grep`).
#[derive(Clone, Debug, Default)]
pub struct BuildInfo {
    /// `git rev-parse HEAD` на момент сборки (полный хеш).
    pub commit: String,
    /// Первая строка коммита, ЦЕЛИКОМ (не обрезана: по ней ищут).
    pub subject: String,
    /// Были ли незакоммиченные правки (`git status --porcelain` непуст).
    pub dirty: bool,
    /// Ветка или `(detached)`.
    pub branch: String,
    /// Версия крейта из Cargo.toml (называется `crate_version`, чтобы не
    /// путаться с версией снимка `version`).
    pub crate_version: String,
}

impl BuildInfo {
    pub fn unknown() -> Self {
        Self {
            commit: "unknown".into(),
            subject: "unknown".into(),
            dirty: false,
            branch: "unknown".into(),
            crate_version: "unknown".into(),
        }
    }

    /// Метка для консоли: `87a532f «тема» (dirty, sprint-2, crate 0.0.0)`.
    pub fn label(&self) -> String {
        let short: String = self.commit.chars().take(9).collect();
        format!(
            "{} «{}» ({}, {}, crate {})",
            short,
            self.subject,
            if self.dirty { "dirty" } else { "clean" },
            self.branch,
            self.crate_version
        )
    }

    fn from_json(v: &Json) -> Self {
        Self {
            commit: v.str_of("commit").unwrap_or_else(|_| "unknown".into()),
            subject: v.str_of("subject").unwrap_or_else(|_| "unknown".into()),
            dirty: v.get("dirty").and_then(|d| d.bool_opt()).unwrap_or(false),
            branch: v.str_of("branch").unwrap_or_else(|_| "unknown".into()),
            crate_version: v.str_of("crate_version").unwrap_or_else(|_| "unknown".into()),
        }
    }
}

/// Сборка ЭТОГО бинаря — значения вкомпилированы `build.rs`.
pub fn build_info() -> BuildInfo {
    BuildInfo {
        commit: option_env!("VF_GIT_COMMIT").unwrap_or("unknown").to_string(),
        subject: option_env!("VF_GIT_SUBJECT").unwrap_or("unknown").to_string(),
        dirty: option_env!("VF_GIT_DIRTY") == Some("1"),
        branch: option_env!("VF_GIT_BRANCH").unwrap_or("unknown").to_string(),
        crate_version: option_env!("VF_CRATE_VERSION").unwrap_or("unknown").to_string(),
    }
}

/// Одно тело в снимке.
#[derive(Clone, Debug)]
pub struct BodyRec {
    /// Слот в буфере тел. Порядок слотов — часть состояния: от него зависит
    /// порядок пар и порядок атомарных сложений в солвере.
    pub slot: usize,
    pub id: u64,
    /// 0 — цель, 1 — осколок, 2 — снаряд (как в окне: `Kind`).
    pub kind: u8,
    pub born: u64,
    pub crack_after: u64,
    pub pos: [f64; 3],
    /// Кватернион `[w, x, y, z]`.
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    /// Угловая скорость, рад/с.
    pub omega: [f64; 3],
    pub mass: f64,
    pub radius: f32,
    pub origin: [f32; 3],
    pub level_cap: u8,
    pub parts_done: bool,
    /// Восстановление удара (`LiveBody::rest`): 0 — полностью неупругий,
    /// 1 — полный отскок. Появилось вместе с явным клампом нормальной скорости.
    pub rest: f32,
    /// Обратные главные моменты в системе тела (как в `GpuBody::inv_i_body`).
    pub inv_i: [f32; 4],
    /// Состояние сна с устройства: таймер покоя, флаг и якорь.
    pub sleep: SleepRec,
    /// Запечённое поле (у осколков его считает устройство, и восстановить его
    /// из тетов один в один нельзя — поэтому везём байты).
    pub sdf: Option<FieldRec>,
    pub tets: Vec<TetRec>,
}

#[derive(Clone, Copy, Debug)]
pub struct SleepRec {
    /// Таймер покоя (`misc.x`).
    pub timer: f32,
    /// Флаг сна (`misc.y`).
    pub asleep: bool,
    /// Позиция на прошлом снимке сна (`anchor.xyz`).
    pub anchor: [f32; 3],
}

/// Тетраэдр: уровень и четыре узла в координатах решётки своего уровня.
#[derive(Clone, Copy, Debug)]
pub struct TetRec {
    pub level: u8,
    pub v: [crate::tet::Node; 4],
}

/// Запечённое поле в метрах по узлам (порядок `((z*ny)+y)*nx+x`).
#[derive(Clone, Debug)]
pub struct FieldRec {
    pub lo: [i32; 3],
    pub dims: [usize; 3],
    pub step: f32,
    pub val: Vec<f32>,
}

/// Параметры мира (`sim::Params`) — без них другой `cell`/`friction` даст
/// другой мир на том же наборе тел.
#[derive(Clone, Copy, Debug)]
pub struct ParamsRec {
    pub gravity: f32,
    pub beta: f32,
    pub max_push: f32,
    pub margin: f32,
    pub friction: f32,
    pub ang_damp: f32,
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub cell: f32,
    /// Восстановление удара для пар тел (0 — неупругий) и для статики.
    pub restitution: f32,
    pub rest_static: f32,
}

/// Примитив статической геометрии.
#[derive(Clone, Copy, Debug)]
pub enum PrimRec {
    /// `f(p) = dot(p, n) − offset`, `n` — единичная нормаль из тела в мир.
    Plane { n: [f32; 3], offset: f32 },
    Box {
        center: [f32; 3],
        half: [f32; 3],
        quat: [f32; 4],
    },
}

/// Статическое тело: примитивы, объединённые по минимуму.
#[derive(Clone, Debug)]
pub struct StaticBodyRec {
    pub prims: Vec<PrimRec>,
}

/// Диагностические счётчики мира. Восстанавливаются, чтобы `cracks` не сбивал
/// ГПСЧ раскола (сид = база ⊕ `cracks`), а F3 не показывал нули после загрузки.
#[derive(Clone, Copy, Debug, Default)]
pub struct CountersRec {
    pub shots: usize,
    pub shards_made: usize,
    pub created: usize,
    pub refused: usize,
    pub despawn_bounds: usize,
    pub despawn_ttl: usize,
    pub despawn_sleep: usize,
    pub despawn_evicted: usize,
    pub despawn_manual: usize,
    pub despawn_invalid: usize,
}

/// Весь снимок.
#[derive(Clone, Debug)]
pub struct Scene {
    /// Чем снят файл (сборка), см. `BuildInfo`.
    pub build: BuildInfo,
    pub tick: u64,
    pub frames: u64,
    /// Порог энергии раскола (`sim::FRACTURE_ENERGY`).
    pub crack_energy: f32,
    /// База ГПСЧ раскола; поток = база ⊕ `cracks`.
    pub rng_seed: u64,
    pub cracks: usize,
    /// Сколько слотов было в `bodies` (мертвые слоты тоже — они держат индексы).
    pub slots: usize,
    pub next_id: u64,
    /// Шаг такта, с: 20 Гц ⇒ 0.05.
    pub dt: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub params: ParamsRec,
    pub statics: Vec<StaticBodyRec>,
    pub bodies: Vec<BodyRec>,
    /// Свободные слоты в порядке LIFO — тем же, что до снимка.
    pub free_list: Vec<usize>,
    /// Живые снаряды в порядке выстрела (по `id`): от порядка зависит, кого
    /// вытеснит следующий выстрел.
    pub bullets: Vec<u64>,
    pub counters: CountersRec,
}

impl Scene {
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(4096 + self.bodies.len() * 512);
        s.push_str("{\n");
        let _ = writeln!(s, "  \"magic\": \"{MAGIC}\",");
        let _ = writeln!(s, "  \"version\": {VERSION},");
        let b = &self.build;
        let _ = writeln!(
            s,
            "  \"build\": {{\"commit\": {}, \"subject\": {}, \"dirty\": {}, \"branch\": {}, \"crate_version\": {}}},",
            json_str(&b.commit),
            json_str(&b.subject),
            b.dirty,
            json_str(&b.branch),
            json_str(&b.crate_version)
        );
        let _ = writeln!(s, "  \"tick\": {},", self.tick);
        let _ = writeln!(s, "  \"frames\": {},", self.frames);
        let _ = writeln!(s, "  \"crack_energy\": {},", num(self.crack_energy as f64));
        let _ = writeln!(s, "  \"rng_seed\": {},", self.rng_seed);
        let _ = writeln!(s, "  \"cracks\": {},", self.cracks);
        let _ = writeln!(s, "  \"slots\": {},", self.slots);
        let _ = writeln!(s, "  \"next_id\": {},", self.next_id);
        let _ = writeln!(s, "  \"dt\": {},", num(self.dt as f64));
        let _ = writeln!(s, "  \"substeps\": {},", self.substeps);
        let _ = writeln!(s, "  \"iterations\": {},", self.iterations);
        s.push_str("  \"world\": {");
        let p = &self.params;
        let _ = write!(
            s,
            "\"lo\": {}, \"hi\": {}, \"cell\": {}, \"friction\": {}, \
             \"max_push\": {}, \"margin\": {}, \"beta\": {}, \"gravity\": {}, \
             \"ang_damp\": {}, \"rest_static\": {}, \"restitution\": {}",
            arr(&p.lo),
            arr(&p.hi),
            num(p.cell as f64),
            num(p.friction as f64),
            num(p.max_push as f64),
            num(p.margin as f64),
            num(p.beta as f64),
            num(p.gravity as f64),
            num(p.ang_damp as f64),
            num(p.rest_static as f64),
            num(p.restitution as f64),
        );
        s.push_str("},\n");

        s.push_str("  \"static\": [");
        for (i, b) in self.statics.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("\n    {\"prims\": [");
            for (k, prim) in b.prims.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                match prim {
                    PrimRec::Plane { n, offset } => {
                        let _ = write!(
                            s,
                            "{{\"type\": \"plane\", \"n\": {}, \"offset\": {}}}",
                            arr(n),
                            num(*offset as f64)
                        );
                    }
                    PrimRec::Box {
                        center,
                        half,
                        quat,
                    } => {
                        let _ = write!(
                            s,
                            "{{\"type\": \"box\", \"center\": {}, \"half\": {}, \"quat\": {}}}",
                            arr(center),
                            arr(half),
                            arr(quat)
                        );
                    }
                }
            }
            s.push_str("]}");
        }
        s.push_str("\n  ],\n");

        s.push_str("  \"counters\": {");
        let c = &self.counters;
        let _ = write!(
            s,
            "\"shots\": {}, \"shards_made\": {}, \"created\": {}, \"refused\": {}, \
             \"despawn_bounds\": {}, \"despawn_ttl\": {}, \"despawn_sleep\": {}, \
             \"despawn_evicted\": {}, \"despawn_manual\": {}, \"despawn_invalid\": {}",
            c.shots,
            c.shards_made,
            c.created,
            c.refused,
            c.despawn_bounds,
            c.despawn_ttl,
            c.despawn_sleep,
            c.despawn_evicted,
            c.despawn_manual,
            c.despawn_invalid
        );
        s.push_str("},\n");
        let _ = write!(
            s,
            "  \"free_list\": {},\n  \"bullets\": {},\n",
            int_arr(&self.free_list.iter().map(|&v| v as i64).collect::<Vec<_>>()),
            int_arr(&self.bullets.iter().map(|&v| v as i64).collect::<Vec<_>>())
        );
        s.push_str("  \"bodies\": [");
        for (i, b) in self.bodies.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            body_json(&mut s, b);
        }
        s.push_str("\n  ]\n}\n");
        s
    }

    pub fn from_json(text: &str) -> Result<Scene, String> {
        let v = Json::parse(text)?;
        let magic = v.str_of("magic")?;
        if magic != MAGIC {
            return Err(format!(
                "это не снимок voxelforge: поле magic = \"{magic}\", ожидалось \"{MAGIC}\""
            ));
        }
        /* ВЕРСИЯ И СБОРКА — ПЕРВЫМИ, до разбора модели. Файл другой версии
         * может не иметь наших полей вовсе, и тогда обычный разбор упал бы на
         * «нет поля» — а человеку нужно увидеть два числа и сборку, чтобы
         * понять, какой бинарь искать. */
        let build = match v.get("build") {
            Some(b) => BuildInfo::from_json(b),
            None => BuildInfo::unknown(),
        };
        let ver = v.u64_of("version")?;
        if !READABLE_VERSIONS.contains(&(ver as u32)) {
            return Err(format!(
                "версия снимка {ver} не поддерживается этим бинарём (версия {VERSION}); \
                 файл снят сборкой {}. Снимите снимок этой сборкой или запустите ту, \
                 которой он снят",
                build.label()
            ));
        }
        if ver as u32 == 2 {
            /* КОНВЕРТАЦИЯ ВЕРСИИ 2 (решение): блок `static` версии 2 — это
             * ТОЛЬКО геометрия (список примитивов), и в версии 3 он становится
             * статик-телом в общем буфере. Разбор блока не изменился, поэтому
             * файл читается как есть; разница — в собранном мире, и о ней надо
             * сказать вслух, а не тихо. */
            eprintln!(
                "[снимок] версия 2: блок `static` читается как статик-тело \
                 (нулевые обратные масса/момент, поле из примитивов); файл \
                 перезапишется версией {VERSION}"
            );
        }
        let w = v.get("world").ok_or("нет поля world")?;
        let params = ParamsRec {
            gravity: w.f32_of("gravity")?,
            beta: w.f32_of("beta")?,
            max_push: w.f32_of("max_push")?,
            margin: w.f32_of("margin")?,
            friction: w.f32_of("friction")?,
            ang_damp: w.f32_of("ang_damp")?,
            lo: w.f32x3_of("lo")?,
            hi: w.f32x3_of("hi")?,
            cell: w.f32_of("cell")?,
            restitution: w.f32_of("restitution")?,
            rest_static: w.f32_of("rest_static")?,
        };
        let mut statics = Vec::new();
        if let Some(arr) = v.get("static") {
            for sb in arr.as_arr()? {
                let mut prims = Vec::new();
                for p in sb.get("prims").ok_or("статика: нет prims")?.as_arr()? {
                    match p.str_of("type")?.as_str() {
                        "plane" => prims.push(PrimRec::Plane {
                            n: p.f32x3_of("n")?,
                            offset: p.f32_of("offset")?,
                        }),
                        "box" => prims.push(PrimRec::Box {
                            center: p.f32x3_of("center")?,
                            half: p.f32x3_of("half")?,
                            quat: p.f32x4_of("quat")?,
                        }),
                        other => return Err(format!("статика: неизвестный примитив \"{other}\"")),
                    }
                }
                statics.push(StaticBodyRec { prims });
            }
        }
        let counters = match v.get("counters") {
            Some(c) => CountersRec {
                shots: c.usize_of("shots").unwrap_or(0),
                shards_made: c.usize_of("shards_made").unwrap_or(0),
                created: c.usize_of("created").unwrap_or(0),
                refused: c.usize_of("refused").unwrap_or(0),
                despawn_bounds: c.usize_of("despawn_bounds").unwrap_or(0),
                despawn_ttl: c.usize_of("despawn_ttl").unwrap_or(0),
                despawn_sleep: c.usize_of("despawn_sleep").unwrap_or(0),
                despawn_evicted: c.usize_of("despawn_evicted").unwrap_or(0),
                despawn_manual: c.usize_of("despawn_manual").unwrap_or(0),
                despawn_invalid: c.usize_of("despawn_invalid").unwrap_or(0),
            },
            None => CountersRec::default(),
        };
        let free_list = match v.get("free_list") {
            Some(a) => a.usize_arr()?,
            None => Vec::new(),
        };
        let bullets = match v.get("bullets") {
            Some(a) => a.u64_arr()?,
            None => Vec::new(),
        };
        let mut bodies = Vec::new();
        for b in v.get("bodies").ok_or("нет поля bodies")?.as_arr()? {
            bodies.push(body_from_json(b)?);
        }
        let scene = Scene {
            build,
            tick: v.u64_of("tick")?,
            frames: v.u64_of("frames")?,
            crack_energy: v.f32_of("crack_energy")?,
            rng_seed: v.u64_of("rng_seed")?,
            cracks: v.usize_of("cracks")?,
            slots: v.usize_of("slots")?,
            next_id: v.u64_of("next_id")?,
            dt: v.f32_of("dt")?,
            substeps: v.u32_of("substeps")?,
            iterations: v.u32_of("iterations")?,
            params,
            statics,
            bodies,
            free_list,
            bullets,
            counters,
        };
        if scene.slots > crate::sim::MAX_BODIES_CAP {
            return Err(format!(
                "снимок: слотов {} больше потолка {}",
                scene.slots,
                crate::sim::MAX_BODIES_CAP
            ));
        }
        if let Some(b) = scene.bodies.iter().find(|b| b.slot >= scene.slots) {
            return Err(format!(
                "снимок: тело id={} в слоте {} вне slots={}",
                b.id, b.slot, scene.slots
            ));
        }
        if scene.crack_energy <= 0.0 || !scene.crack_energy.is_finite() {
            return Err("снимок: crack_energy должна быть > 0".into());
        }
        Ok(scene)
    }
}

impl Scene {
    /// Предупреждение при загрузке снимка, снятого ДРУГОЙ СБОРКОЙ.
    ///
    /// Версия снимка та же (иначе `from_json` уже отказал), но другой коммит:
    /// мир грузим — файл читаем моделью той же версии, — однако человек
    /// обязан видеть, что сборки разные. Две строки: своя сборка и сборка
    /// файла, с темой коммита (по ней ищут, если хеш перечерри-пикали).
    ///
    /// Сборка без git («unknown») не сравнивается: предупреждение «unknown
    /// против чего-то» — шум, а не информация.
    pub fn load_warning(&self) -> Option<String> {
        let own = build_info();
        if own.commit == "unknown" || self.build.commit == "unknown" {
            return None;
        }
        if self.build.commit == own.commit {
            return None;
        }
        Some(format!(
            "[load] ВНИМАНИЕ: снимок снят другой сборкой · своя: {}\n[load]   файл: {}",
            own.label(),
            self.build.label()
        ))
    }
}

/// Строка в JSON-кавычках с экранированием (тема коммита и имя ветки — текст,
/// а не числа: кавычки и обратные слэши в них ломали бы файл).
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn body_json(s: &mut String, b: &BodyRec) {
    let kind = match b.kind {
        0 => "target",
        1 => "shard",
        2 => "bullet",
        _ => "unknown",
    };
    let _ = write!(
        s,
        "\n    {{\"slot\": {}, \"id\": {}, \"kind\": \"{kind}\", \"born\": {}, \
         \"crack_after\": {},\n     \"pos\": {}, \"quat\": {}, \"vel\": {}, \"omega\": {},\n     \
         \"mass\": {}, \"radius\": {}, \"origin\": {}, \"level_cap\": {}, \
         \"parts_done\": {}, \"rest\": {}, \n     \"inv_i\": {},",
        b.slot,
        b.id,
        b.born,
        b.crack_after,
        arr(&b.pos),
        arr(&b.quat),
        arr(&b.vel),
        arr(&b.omega),
        num(b.mass),
        num(b.radius as f64),
        arr(&b.origin),
        b.level_cap,
        b.parts_done,
        num(b.rest as f64),
        arr(&b.inv_i),
    );
    let _ = write!(
        s,
        "\n     \"sleep\": {{\"timer\": {}, \"asleep\": {}, \"anchor\": {}}},",
        num(b.sleep.timer as f64),
        b.sleep.asleep,
        arr(&b.sleep.anchor)
    );
    if let Some(f) = &b.sdf {
        let _ = write!(
            s,
            "\n     \"sdf\": {{\"lo\": {}, \"dims\": {}, \"step\": {}, \"val_b64\": \"{}\"}},",
            arr(&f.lo),
            int_arr(&f.dims.iter().map(|&v| v as i64).collect::<Vec<_>>()),
            num(f.step as f64),
            b64_encode(&f.val.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        );
    }
    s.push_str("\n     \"tets\": [");
    for (i, t) in b.tets.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(
            s,
            "[{}, [{}, {}, {}], [{}, {}, {}], [{}, {}, {}], [{}, {}, {}]]",
            t.level,
            t.v[0].0, t.v[0].1, t.v[0].2,
            t.v[1].0, t.v[1].1, t.v[1].2,
            t.v[2].0, t.v[2].1, t.v[2].2,
            t.v[3].0, t.v[3].1, t.v[3].2
        );
    }
    s.push_str("]}");
}

fn body_from_json(b: &Json) -> Result<BodyRec, String> {
    let where_ = || format!("тело id={}", b.u64_of("id").unwrap_or(0));
    let kind = match b.get("kind").and_then(|k| k.as_str_opt()) {
        Some("target") => 0u8,
        Some("shard") => 1,
        Some("bullet") => 2,
        Some(other) => return Err(format!("{}: неизвестный kind \"{other}\"", where_())),
        None => return Err(format!("{}: нет kind", where_())),
    };
    let sleep = b.get("sleep").ok_or(format!("{}: нет sleep", where_()))?;
    let mut tets = Vec::new();
    for t in b.get("tets").ok_or(format!("{}: нет tets", where_()))?.as_arr()? {
        let a = t.as_arr()?;
        if a.len() != 5 {
            return Err(format!("{}: тет должен быть [level, 4×[x,y,z]]", where_()));
        }
        let level = a[0].as_u8_num()?;
        let mut v = [(0i32, 0i32, 0i32); 4];
        for k in 0..4 {
            let n = a[k + 1].as_arr()?;
            if n.len() != 3 {
                return Err(format!("{}: узел тета — три числа", where_()));
            }
            v[k] = (n[0].as_i32()?, n[1].as_i32()?, n[2].as_i32()?);
        }
        tets.push(TetRec { level, v });
    }
    let sdf = match b.get("sdf") {
        None => None,
        Some(f) => {
            let lo = f.i32x3_of("lo")?;
            let dims = f.usize_arr_of("dims")?;
            if dims.len() != 3 || dims.iter().any(|&d| d == 0) {
                return Err(format!("{}: sdf.dims должен быть три положительных числа", where_()));
            }
            let n = dims[0] * dims[1] * dims[2];
            let raw = b64_decode(&f.str_of("val_b64")?)
                .map_err(|e| format!("{}: sdf.val_b64: {e}", where_()))?;
            if raw.len() != n * 4 {
                return Err(format!(
                    "{}: sdf.val_b64 — {} байт, а по dims нужно {}",
                    where_(),
                    raw.len(),
                    n * 4
                ));
            }
            let val = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Some(FieldRec {
                lo,
                dims: [dims[0], dims[1], dims[2]],
                step: f.f32_of("step")?,
                val,
            })
        }
    };
    Ok(BodyRec {
        slot: b.usize_of("slot")?,
        id: b.u64_of("id")?,
        kind,
        born: b.u64_of("born")?,
        crack_after: b.u64_of("crack_after")?,
        pos: b.f64x3_of("pos")?,
        quat: b.f64x4_of("quat")?,
        vel: b.f64x3_of("vel")?,
        omega: b.f64x3_of("omega")?,
        mass: b.f64_of("mass")?,
        radius: b.f32_of("radius")?,
        origin: b.f32x3_of("origin")?,
        level_cap: b.get("level_cap").ok_or(format!("{}: нет level_cap", where_()))?.as_u8_num()?,
        parts_done: b.get("parts_done").and_then(|v| v.bool_opt()).unwrap_or(false),
        rest: b.f32_of("rest")?,
        inv_i: b.f32x4_of("inv_i")?,
        sleep: SleepRec {
            timer: sleep.f32_of("timer")?,
            asleep: sleep.get("asleep").and_then(|v| v.bool_opt()).unwrap_or(false),
            anchor: sleep.f32x3_of("anchor")?,
        },
        sdf,
        tets,
    })
}

/// Число в JSON: целые — без точки, дробные — кратчайшей записью, которая
/// читается обратно в те же биты (`f32`/`f64` Display в Rust это гарантирует;
/// для f32 печатаем через f64 — он тоже round-trip для уже округлённого f32).
fn num(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 9.0e15 {
        format!("{:.1}", v)
    } else if v.is_finite() {
        format!("{v:?}")
    } else {
        // NaN/inf в JSON нет: такое состояние — уже ошибка мира, и запись
        // «null» честнее, чем невалидный JSON. Читатель это отвергнет.
        "null".into()
    }
}

fn arr<T: Num>(v: &[T]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&x.json());
    }
    s.push(']');
    s
}

fn int_arr(v: &[i64]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

trait Num {
    fn json(&self) -> String;
}
impl Num for f32 {
    fn json(&self) -> String {
        num(*self as f64)
    }
}
impl Num for f64 {
    fn json(&self) -> String {
        num(*self)
    }
}
impl Num for i32 {
    fn json(&self) -> String {
        self.to_string()
    }
}
impl Num for usize {
    fn json(&self) -> String {
        self.to_string()
    }
}

// ------------------------------------------------------------------ JSON

/// Минимальный JSON: объект — `BTreeMap` (порядок ключей не важен), числа
/// дробные и целые разделены, чтобы `u64` не терял точность в `f64`.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    pub fn parse(s: &str) -> Result<Json, String> {
        let mut p = Parser {
            b: s.as_bytes(),
            i: 0,
        };
        let v = p.value().map_err(|e| format!("не JSON: {e}"))?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!("не JSON: лишние данные с байта {}", p.i));
        }
        Ok(v)
    }

    pub fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(k),
            _ => None,
        }
    }
    fn as_arr(&self) -> Result<&[Json], String> {
        match self {
            Json::Arr(a) => Ok(a),
            _ => Err("ожидался массив".into()),
        }
    }
    fn as_str_opt(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn bool_opt(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn str_of(&self, k: &str) -> Result<String, String> {
        match self.get(k) {
            Some(Json::Str(s)) => Ok(s.clone()),
            Some(_) => Err(format!("поле {k}: ожидалась строка")),
            None => Err(format!("нет поля {k}")),
        }
    }
    fn u64_of(&self, k: &str) -> Result<u64, String> {
        let v = self.get(k).ok_or_else(|| format!("нет поля {k}"))?;
        v.as_u64().map_err(|e| format!("поле {k}: {e}"))
    }
    fn usize_of(&self, k: &str) -> Result<usize, String> {
        let v = self.get(k).ok_or_else(|| format!("нет поля {k}"))?;
        let n = v.as_u64().map_err(|e| format!("поле {k}: {e}"))?;
        usize::try_from(n).map_err(|_| format!("поле {k}: {n} не влезает в usize"))
    }
    fn u32_of(&self, k: &str) -> Result<u32, String> {
        let n = self.u64_of(k)?;
        u32::try_from(n).map_err(|_| format!("поле {k}: {n} больше u32"))
    }
    fn f64_of(&self, k: &str) -> Result<f64, String> {
        let v = self.get(k).ok_or_else(|| format!("нет поля {k}"))?;
        v.as_f64().map_err(|e| format!("поле {k}: {e}"))
    }
    fn f32_of(&self, k: &str) -> Result<f32, String> {
        let x = self.f64_of(k)?;
        if !x.is_finite() || x.abs() > f32::MAX as f64 {
            return Err(format!("поле {k}: {x} не представимо во f32"));
        }
        Ok(x as f32)
    }
    fn f32x3_of(&self, k: &str) -> Result<[f32; 3], String> {
        let a = self.get(k).ok_or_else(|| format!("нет поля {k}"))?.as_arr()?;
        if a.len() != 3 {
            return Err(format!("поле {k}: нужно три числа"));
        }
        Ok([a[0].as_f32()?, a[1].as_f32()?, a[2].as_f32()?])
    }
    fn f32x4_of(&self, k: &str) -> Result<[f32; 4], String> {
        let a = self.get(k).ok_or_else(|| format!("нет поля {k}"))?.as_arr()?;
        if a.len() != 4 {
            return Err(format!("поле {k}: нужно четыре числа"));
        }
        Ok([a[0].as_f32()?, a[1].as_f32()?, a[2].as_f32()?, a[3].as_f32()?])
    }
    fn f64x3_of(&self, k: &str) -> Result<[f64; 3], String> {
        let a = self.get(k).ok_or_else(|| format!("нет поля {k}"))?.as_arr()?;
        if a.len() != 3 {
            return Err(format!("поле {k}: нужно три числа"));
        }
        Ok([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
    }
    fn f64x4_of(&self, k: &str) -> Result<[f64; 4], String> {
        let a = self.get(k).ok_or_else(|| format!("нет поля {k}"))?.as_arr()?;
        if a.len() != 4 {
            return Err(format!("поле {k}: нужно четыре числа"));
        }
        Ok([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?, a[3].as_f64()?])
    }
    fn i32x3_of(&self, k: &str) -> Result<[i32; 3], String> {
        let a = self.get(k).ok_or_else(|| format!("нет поля {k}"))?.as_arr()?;
        if a.len() != 3 {
            return Err(format!("поле {k}: нужно три целых"));
        }
        Ok([a[0].as_i32()?, a[1].as_i32()?, a[2].as_i32()?])
    }
    fn usize_arr(&self) -> Result<Vec<usize>, String> {
        self.as_arr()?.iter().map(|v| v.as_u64().map(|n| n as usize)).collect()
    }
    fn usize_arr_of(&self, k: &str) -> Result<Vec<usize>, String> {
        self.get(k).ok_or_else(|| format!("нет поля {k}"))?.usize_arr()
    }
    fn u64_arr(&self) -> Result<Vec<u64>, String> {
        self.as_arr()?.iter().map(|v| v.as_u64()).collect()
    }
    fn as_u64(&self) -> Result<u64, String> {
        match self {
            Json::Int(i) if *i >= 0 => Ok(*i as u64),
            Json::Num(x) if *x >= 0.0 && x.fract() == 0.0 && *x < 9.0e15 => Ok(*x as u64),
            _ => Err("ожидалось неотрицательное целое".into()),
        }
    }
    fn as_u8_num(&self) -> Result<u8, String> {
        let n = self.as_u64()?;
        u8::try_from(n).map_err(|_| format!("{n} больше u8"))
    }
    fn as_i32(&self) -> Result<i32, String> {
        match self {
            Json::Int(i) => i32::try_from(*i).map_err(|_| format!("{i} не влезает в i32")),
            _ => Err("ожидалось целое".into()),
        }
    }
    fn as_f64(&self) -> Result<f64, String> {
        match self {
            Json::Num(x) => Ok(*x),
            Json::Int(i) => Ok(*i as f64),
            _ => Err("ожидалось число".into()),
        }
    }
    fn as_f32(&self) -> Result<f32, String> {
        let x = self.as_f64()?;
        if !x.is_finite() || x.abs() > f32::MAX as f64 {
            return Err(format!("{x} не представимо во f32"));
        }
        Ok(x as f32)
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.i < self.b.len() && self.b[self.i] == c {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("ожидался '{}' на байте {}", c as char, self.i))
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        let Some(&c) = self.b.get(self.i) else {
            return Err("неожиданный конец".into());
        };
        match c {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => self.lit("true", Json::Bool(true)),
            b'f' => self.lit("false", Json::Bool(false)),
            b'n' => self.lit("null", Json::Null),
            b'-' | b'0'..=b'9' => self.number(),
            _ => Err(format!("неожиданный символ '{}' на байте {}", c as char, self.i)),
        }
    }
    fn lit(&mut self, word: &str, v: Json) -> Result<Json, String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(format!("ожидалось {word} на байте {}", self.i))
        }
    }
    fn object(&mut self) -> Result<Json, String> {
        self.eat(b'{')?;
        let mut m = BTreeMap::new();
        self.ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(Json::Obj(m));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.eat(b':')?;
            let v = self.value()?;
            m.insert(k, v);
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(format!("ожидалась ',' или '}}' на байте {}", self.i)),
            }
        }
        Ok(Json::Obj(m))
    }
    fn array(&mut self) -> Result<Json, String> {
        self.eat(b'[')?;
        let mut a = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(Json::Arr(a));
        }
        loop {
            a.push(self.value()?);
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(format!("ожидалась ',' или ']' на байте {}", self.i)),
            }
        }
        Ok(Json::Arr(a))
    }
    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let mut s = String::new();
        loop {
            let Some(&c) = self.b.get(self.i) else {
                return Err("строка не закрыта".into());
            };
            self.i += 1;
            match c {
                b'"' => return Ok(s),
                b'\\' => {
                    let Some(&e) = self.b.get(self.i) else {
                        return Err("экранирование обрезано".into());
                    };
                    self.i += 1;
                    match e {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\u{8}'),
                        b'f' => s.push('\u{c}'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            let h = self.b.get(self.i..self.i + 4).ok_or("\\u обрезан")?;
                            let hex = std::str::from_utf8(h).map_err(|_| "\\u не UTF-8")?;
                            let cp = u32::from_str_radix(hex, 16).map_err(|_| "\\u не hex")?;
                            self.i += 4;
                            s.push(char::from_u32(cp).unwrap_or('?'));
                        }
                        _ => return Err(format!("неизвестное экранирование '\\{}'", e as char)),
                    }
                }
                _ if c < 0x20 => return Err("управляющий символ в строке".into()),
                _ => {
                    // UTF-8: копируем как есть, проверка — в str::from_utf8 в конце.
                    let start = self.i - 1;
                    let mut end = self.i;
                    while end < self.b.len() && (self.b[end] & 0xC0) == 0x80 {
                        end += 1;
                    }
                    let piece = std::str::from_utf8(&self.b[start..end])
                        .map_err(|_| format!("не UTF-8 на байте {start}"))?;
                    s.push_str(piece);
                    self.i = end;
                }
            }
        }
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let mut is_float = false;
        if self.b.get(self.i) == Some(&b'.') {
            is_float = true;
            self.i += 1;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if matches!(self.b.get(self.i), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let txt = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "число не UTF-8")?;
        if txt.is_empty() || txt == "-" {
            return Err(format!("пустое число на байте {start}"));
        }
        if !is_float {
            if let Ok(i) = txt.parse::<i64>() {
                return Ok(Json::Int(i));
            }
        }
        let x: f64 = txt.parse().map_err(|_| format!("плохое число \"{txt}\""))?;
        if !x.is_finite() {
            return Err(format!("число {txt} не конечно"));
        }
        Ok(Json::Num(x))
    }
}

// ------------------------------------------------------------------ base64

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        s.push(B64[(n >> 18) as usize & 63] as char);
        s.push(B64[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    s
}

pub fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let byte = |c: u8| -> Result<u32, String> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a') as u32 + 26),
            b'0'..=b'9' => Ok((c - b'0') as u32 + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("недопустимый символ base64 '{}'", c as char)),
        }
    };
    let bytes = s.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err("длина не кратна 4".into());
    }
    for q in bytes.chunks(4) {
        let pad = q.iter().filter(|&&c| c == b'=').count();
        if pad > 2 {
            return Err("больше двух '=' в конце".into());
        }
        let mut n: u32 = 0;
        for (k, &c) in q.iter().enumerate() {
            let v = if c == b'=' {
                if k < 4 - pad {
                    return Err("'=' в середине".into());
                }
                0
            } else {
                byte(c)?
            };
            n = (n << 6) | v;
        }
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ пути

/// Каталог снимков: `VF_SNAPSHOT_DIR` → `$XDG_DATA_HOME/voxelforge/snapshots`
/// → `~/.local/share/voxelforge/snapshots`. Один и тот же у снимка по F5 и по
/// `VF_SNAPSHOT_AT`: пользователю не нужно помнить два места.
pub fn snapshot_dir() -> std::path::PathBuf {
    if let Ok(d) = std::env::var("VF_SNAPSHOT_DIR") {
        if !d.is_empty() {
            return std::path::PathBuf::from(d);
        }
    }
    let base = match std::env::var("XDG_DATA_HOME") {
        Ok(d) if !d.is_empty() => std::path::PathBuf::from(d),
        _ => match std::env::var("HOME") {
            Ok(h) if !h.is_empty() => std::path::PathBuf::from(h).join(".local/share"),
            _ => std::path::PathBuf::from("."),
        },
    };
    base.join("voxelforge").join("snapshots")
}

/// Имя файла: `scene-<YYYYmmdd-HHMMSS>-t<tick>.vfsnap`. Время МЕСТНОЕ (так его
/// проще сопоставить с тем, что человек помнит: «это было в 14:07»).
pub fn snapshot_path(dir: &std::path::Path, tick: u64) -> std::path::PathBuf {
    dir.join(format!("scene-{}-t{tick}.vfsnap", local_stamp()))
}

/// `YYYYmmdd-HHMMSS` по местному времени. `localtime_r` из libc: без него
/// пришлось бы тянуть крейт времени ради одной строки. UTC-фолбэк — если
/// libc вернул NULL (не должно случаться, но имя файла не повод падать).
pub fn local_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: i64,
        tm_zone: *const std::ffi::c_char,
    }
    unsafe extern "C" {
        fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    }
    let mut tm: Tm = unsafe { std::mem::zeroed() };
    let ok = unsafe { !localtime_r(&secs, &mut tm).is_null() };
    if ok {
        return format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        );
    }
    /* UTC: дни от эпохи → дата (алгоритм Хиннанта, без таблиц). */
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        sod / 3600,
        (sod / 60) % 60,
        sod % 60
    )
}

use std::fmt::Write as _;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Scene {
        Scene {
            build: build_info(),
            tick: 30,
            frames: 30,
            crack_energy: 150.0,
            rng_seed: 0xB17E_5EED,
            cracks: 2,
            slots: 4,
            next_id: 517,
            dt: 0.05,
            substeps: 2,
            iterations: 50,
            params: ParamsRec {
                gravity: 9.81,
                beta: 0.2,
                max_push: 0.55,
                margin: 5e-4,
                friction: 0.45,
                ang_damp: 1.5,
                lo: [-8.0, 0.0, -8.0],
                hi: [8.0, 10.0, 8.0],
                cell: 0.3,
                restitution: 0.0,
                rest_static: 0.0,
            },
            statics: vec![StaticBodyRec {
                prims: vec![
                    PrimRec::Plane { n: [0.0, 1.0, 0.0], offset: 0.0 },
                    PrimRec::Box {
                        center: [1.5, 2.0, -0.5],
                        half: [0.25, 0.5, 0.75],
                        quat: [1.0, 0.0, 0.0, 0.0],
                    },
                ],
            }],
            bodies: vec![BodyRec {
                slot: 0,
                id: 1,
                kind: 0,
                born: 0,
                crack_after: 0,
                pos: [0.0, 0.599, -0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [1.0 / 3.0, -2.5e-3, 0.0],
                omega: [0.125, -1.0 / 7.0, 3.0],
                mass: 53.760_002,
                radius: 0.5,
                origin: [-1.0, 0.0, -1.0],
                level_cap: 1,
                parts_done: false,
                rest: 0.0,
                inv_i: [0.1, 0.2, 0.300_000_03, 0.2],
                sleep: SleepRec { timer: 0.75, asleep: true, anchor: [0.0, 0.6, 0.0] },
                sdf: Some(FieldRec {
                    lo: [-3, -3, -3],
                    dims: [8, 8, 8],
                    step: 0.0175,
                    val: (0..512).map(|i| (i as f32) * 0.5 - 128.0).collect(),
                }),
                tets: vec![
                    TetRec { level: 0, v: [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)] },
                    TetRec { level: 1, v: [(-4, 2, 0), (2, 0, 0), (0, 2, 0), (0, 0, 6)] },
                ],
            }],
            free_list: vec![3, 1],
            bullets: vec![517],
            counters: CountersRec { shots: 1, shards_made: 0, created: 3, ..Default::default() },
        }
    }

    /// JSON туда-обратно: все поля обязаны выжить, включая биты f32 в поле.
    #[test]
    fn scene_json_round_trip_is_exact() {
        let a = sample();
        let text = a.to_json();
        let b = Scene::from_json(&text).unwrap_or_else(|e| panic!("разбор: {e}\n{text}"));
        assert_eq!(a.tick, b.tick);
        assert_eq!(a.build.commit, b.build.commit);
        assert_eq!(a.build.subject, b.build.subject);
        assert_eq!(a.build.dirty, b.build.dirty);
        assert_eq!(a.build.branch, b.build.branch);
        assert_eq!(a.build.crate_version, b.build.crate_version);
        assert_eq!(a.rng_seed, b.rng_seed);
        assert_eq!(a.cracks, b.cracks);
        assert_eq!(a.slots, b.slots);
        assert_eq!(a.next_id, b.next_id);
        assert_eq!(a.free_list, b.free_list);
        assert_eq!(a.bullets, b.bullets);
        assert_eq!(a.counters.created, b.counters.created);
        assert_eq!(a.params.cell.to_bits(), b.params.cell.to_bits());
        assert_eq!(a.statics.len(), b.statics.len());
        let (x, y) = (&a.bodies[0], &b.bodies[0]);
        assert_eq!(x.id, y.id);
        assert_eq!(x.pos, y.pos, "позиция обязана вернуться бит в бит");
        assert_eq!(x.quat, y.quat);
        assert_eq!(x.vel, y.vel);
        assert_eq!(x.omega, y.omega);
        assert_eq!(x.mass, y.mass, "масса — бит в бит");
        assert_eq!(x.radius.to_bits(), y.radius.to_bits());
        assert_eq!(x.origin, y.origin);
        assert_eq!(x.level_cap, y.level_cap);
        assert_eq!(x.parts_done, y.parts_done);
        assert_eq!(x.sleep.asleep, y.sleep.asleep);
        assert_eq!(x.sleep.timer.to_bits(), y.sleep.timer.to_bits());
        assert_eq!(x.sleep.anchor, y.sleep.anchor);
        assert_eq!(x.inv_i, y.inv_i);
        assert_eq!(x.tets.len(), y.tets.len());
        for (p, q) in x.tets.iter().zip(&y.tets) {
            assert_eq!(p.level, q.level);
            assert_eq!(p.v, q.v);
        }
        let (fx, fy) = (x.sdf.as_ref().unwrap(), y.sdf.as_ref().unwrap());
        assert_eq!(fx.lo, fy.lo);
        assert_eq!(fx.step.to_bits(), fy.step.to_bits());
        assert_eq!(
            fx.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            fy.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "поле SDF — байт в байт"
        );
    }

    /// Чужой файл (не наш JSON) отвергается понятной ошибкой, а не паникой.
    #[test]
    fn rejects_foreign_json() {
        let e = Scene::from_json("{\"magic\": \"другое\"}").unwrap_err();
        assert!(e.contains("не снимок voxelforge"), "{e}");

        let e = Scene::from_json("not json at all").unwrap_err();
        assert!(e.contains("не JSON"), "{e}");

        let e = Scene::from_json("").unwrap_err();
        assert!(e.contains("не JSON"), "{e}");
    }

    /// ВЕРСИЯ СНИМКА: и +1, и −1 отвергаются, и в тексте ошибки — ОБА числа и
    /// сборка из файла (чтобы сразу было видно, какой бинарь искать).
    #[test]
    fn rejects_version_off_by_one_with_build_info() {
        let text = sample().to_json();
        /* Версия 2 ЧИТАЕТСЯ (конвертация блока `static` в статик-тело), поэтому
         * «на единицу назад» здесь — уже 1, а не 2. */
        for bad in [VERSION + 1, VERSION - 2] {
            let t = text.replace(
                &format!("\"version\": {VERSION},"),
                &format!("\"version\": {bad},"),
            );
            assert_ne!(t, text, "подмена версии не сработала");
            let e = Scene::from_json(&t).unwrap_err();
            assert!(e.contains(&format!("версия снимка {bad}")), "{e}");
            assert!(e.contains(&format!("версия {VERSION}")), "нет своей версии: {e}");
            /* Сборка из файла: в ошибке она короткой меткой (9 символов),
             * этого хватает, чтобы найти коммит. */
            let own = build_info();
            let short: String = own.commit.chars().take(9).collect();
            assert!(!short.is_empty());
            assert!(e.contains(&short), "в ошибке нет commit из файла ({short}): {e}");
            assert!(e.contains(&own.subject), "в ошибке нет темы коммита: {e}");
            assert!(e.contains("сборкой"), "в ошибке нет блока сборки: {e}");
        }
    }

    /// Тот же `version`, другой `commit` — ГРУЗИМ, но предупреждаем двумя
    /// строками: своя сборка и сборка файла, с темой коммита.
    #[test]
    fn warns_on_other_commit_same_version() {
        let mut a = sample();
        /* Сборка «из будущего»: версия та же, коммит другой. */
        a.build = BuildInfo {
            commit: "0123456789abcdef0123456789abcdef01234567".into(),
            subject: "feat(phys): поле rest в теле".into(),
            dirty: false,
            branch: "rest-field".into(),
            crate_version: "0.0.0".into(),
        };
        let back = Scene::from_json(&a.to_json()).expect("та же версия — грузим");
        let w = back.load_warning().expect("другой коммит обязан дать предупреждение");
        assert!(w.contains("ВНИМАНИЕ"), "{w}");
        assert_eq!(w.lines().count(), 2, "предупреждение — ровно две строки: {w}");
        assert!(w.contains("012345678"), "нет коммита файла: {w}");
        assert!(w.contains("поле rest в теле"), "нет темы коммита файла: {w}");
        assert!(w.contains("rest-field"), "нет ветки файла: {w}");
        /* Своя сборка в предупреждении тоже есть (иначе не с чем сравнить). */
        let own = build_info();
        if own.commit != "unknown" {
            assert!(w.contains(own.commit.get(..9).unwrap_or("")), "нет своей сборки: {w}");
        }
        /* Свой же коммит — предупреждения нет. */
        let mut b = sample();
        b.build = own;
        let back = Scene::from_json(&b.to_json()).unwrap();
        assert!(back.load_warning().is_none(), "своя сборка не должна предупреждать");
    }

    /// Обрезанный файл — та же история: ошибка с местом, без паники.
    #[test]
    fn rejects_truncated_json() {
        let text = sample().to_json();
        let cut = &text[..text.len() / 2];
        let e = Scene::from_json(cut).unwrap_err();
        assert!(e.contains("не JSON"), "{e}");
    }

    #[test]
    fn base64_round_trip() {
        for n in 0..40usize {
            let data: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            let enc = b64_encode(&data);
            assert_eq!(b64_decode(&enc).unwrap(), data, "n={n}");
        }
        assert!(b64_decode("A===").is_err());
        assert!(b64_decode("AB").is_err());
        assert!(b64_decode("!!!!").is_err());
    }

    /// Нечисло в позе — не валидный JSON: читатель обязан отказать, а не
    /// тихо превратить в 0 (иначе «снимок битый» станет «мир другой»).
    #[test]
    fn nan_is_not_written_as_number() {
        assert_eq!(num(f64::NAN), "null");
        assert_eq!(num(f64::INFINITY), "null");
    }
}
