//! Physics-frame debugger: the trace ring and stepping control.
//!
//! Spec — `docs/plan-physics-debugger.md`. Main rules of the module:
//! * ring data is written ONLY while the debugger is on — a debugger that
//!   is off costs the tick not a single device read;
//! * a tick is NEVER recomputed when stepping back (the engine is
//!   non-deterministic): a back step shows exactly the number recorded in
//!   the ring;
//! * the real and the debug run walk the same stage list
//!   (`sim::stage_infos`); this module only holds the ring, stage snapshots
//!   and flags.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// One body's pose inside a tick record. `slot` is the slot number (same as
/// the index into the body list); `id` is the stable identifier taken from
/// the CPU mirror at record time (the label layer).
#[derive(Clone, Copy, Default)]
pub struct DbgPose {
    pub slot: u32,
    pub id: u64,
    pub pos: [f32; 3],
    pub quat: [f32; 4],
    pub vel: [f32; 3],
    pub ang: [f32; 3],
    /// Sleep and NaN — as the tick sees them (layer 10 and the dim/red draw).
    pub sleep: bool,
    pub nan: bool,
    pub alive: bool,
    /// Extent in body space (layer 1: OBB).
    pub box_c: [f32; 3],
    pub box_h: [f32; 3],
}

/// ПОЧЕМУ ПАРА ОКАЗАЛАСЬ В ТРАССЕ, НЕ ПРОЙДЯ ТЕСТ ПЛОСКОСТЯМИ: геометрия на
/// ТОМ ЖЕ такте (центры тел, опоры частей вдоль линии центров, зазор).
///
/// `reason` — причина пропуска теста: 0 — записи нет, 1 — у тела нет
/// разложения (часть «вся»), 2 — у части 0 вершин многогранника. `gap` =
/// `sup_a + sup_b − dist`: положительный — оболочки пересеклись, отрицательный
/// — МЕЖДУ НИМИ ЗАЗОР (тогда пара могла появиться только по сфере).
#[derive(Clone, Copy, Default)]
pub struct PairWhy {
    pub a: u64,
    pub b: u64,
    pub reason: u8,
    /// Чем проверялась пара: 0 — `plane_ok`, 1 — `sphere`, 2 — `whole`,
    /// 3 — `no_verts` (см. `PairWhy::class`).
    pub class: u8,
    pub dist: f32,
    pub sup_a: f32,
    pub sup_b: f32,
    pub gap: f32,
    pub parts_a: u32,
    pub parts_b: u32,
    /// Пара есть в списке такта (`t.pairs`).
    pub shell: bool,
    /// Пара оставила SDF-контакт в этом такте.
    pub contact: bool,
    /// Глубина контакта (максимальная по паре), м; 0 — контакта нет.
    pub depth: f32,
    /// Тест плоскостями ВЫКЛЮЧЕН в этом прогоне — пара принята сферой бокса,
    /// и никакая геометрия вершин на это не влияет.
    pub planes_off: bool,
}

impl PairWhy {
    /// Слово причины — то, что печатается вместо догадки.
    pub fn class_name(&self) -> &'static str {
        if self.planes_off {
            return "sphere(ОПОРА ВЫКЛ)";
        }
        match self.class {
            0 => "plane_ok",
            1 => "sphere",
            2 => "whole",
            3 => "no_verts",
            _ => "?",
        }
    }
}

/// A contact inside a tick record (flat list; `a` — the body owning the list).
#[derive(Clone, Copy, Default)]
pub struct DbgContact {
    pub a: u32,
    pub other: i32,
    pub n: [f32; 3],
    pub pen: f32,
    pub p: [f32; 3],
}

/// A tick record in the trace ring.
#[derive(Clone, Default)]
pub struct TraceTick {
    pub tick: u64,
    pub tick_ms: f32,
    pub substeps: u32,
    pub iterations: u32,
    /// Номер ПУБЛИКАЦИИ, в банк которой лёг этот такт (`GpuSim::tick_bank.0`).
    /// По нему кадр находит пару «прошлый такт → этот» в ТОМ ЖЕ банке: метка
    /// публикации растёт ровно на 1, а номер такта — нет (CCD и спавн
    /// добавляют свои submit'ы). Без этой связи оверлей показывал свой такт,
    /// а меш — соседний, и объекты «дёргались».
    pub pub_label: u64,
    pub poses: Vec<DbgPose>,
    /// Pairs of the LAST substep (spec: the pair list lives one substep).
    pub pairs: Vec<[u32; 2]>,
    /// Pairs without nodes (the field misses the body grid) — HUD of layer 3.
    pub pairs_empty: u32,
    /// Pairs dropped by buffer size / outside the dispatch coverage (HUD of layer 2).
    pub pairs_dropped: u32,
    /// ИСХОД ПАР ЭТОГО ТАКТА (счётчики устройства за такт, по подшагам):
    /// сколько прошло оболочку (`pairs_shell`), сколько из них дало SDF-контакт
    /// (`pairs_contact`), сколько осталось без контакта (`pairs_empty` — доля
    /// «пустых»), и сколько пар вообще не проверялось тестом плоскостями:
    /// `pairs_support_skip` (шли сферой), из них `pairs_sphere_ok` попали в
    /// список пар, `pairs_parts_none` — пары тел без разложения,
    /// `pairs_verts_none` — пары частей без вершин многогранника.
    pub pairs_shell: u32,
    pub pairs_contact: u32,
    /// Пара прошла оболочку, SDF-контакта нет — «пустые» (не путать с
    /// `pairs_empty`: тот — пары без узлов, срезанные широкой фазой).
    pub pairs_nocontact: u32,
    pub pairs_support_skip: u32,
    pub pairs_sphere_ok: u32,
    pub pairs_parts_none: u32,
    pub pairs_verts_none: u32,
    /// ПАРА, ЧЕЙ СЛОТ ПЕРЕИСПОЛЬЗОВАН В ЭТОМ ТАКТЕ (раскол): пара записана до
    /// подмены тела в слоте, а рисуется уже новым телом — «сосед» в трассе
    /// тогда другое тело. Ноль — расхождений нет.
    pub pairs_stale: u32,
    /// ТЕСТ ПЛОСКОСТЯМИ ВКЛЮЧЁН на этом такте (`VF_PLANES=1`). Выключенный —
    /// значит КАЖДАЯ пара принята сферой бокса, и «почему далёкая пара» имеет
    /// один ответ: теста не было.
    pub planes_on: bool,
    /// Одна конкретная пара без теста плоскостями на этом такте (id обоих тел,
    /// причина и зазор) — то, что печатает `VF_PAIR_WHY`-диагностика.
    pub pairs_why: Option<PairWhy>,
    /// Brute-force blocks visited and skipped by the minimum map (HUD of layer 4).
    pub blocks_visited: u32,
    pub blocks_skipped: u32,
    pub contacts: Vec<DbgContact>,
    /// Solver impulses per contact slot: (dv of body A, dv of body B).
    pub impulses: Vec<[[f32; 3]; 2]>,
    /// Per-body depenetration shift for the tick (layer 7).
    pub dep: Vec<[f32; 4]>,
    /// CCD events (raw event-ring records, 12 floats each).
    pub ccd: Vec<[f32; 12]>,
    /// Stage snapshots of this tick (stage stepping with left/right arrows).
    pub stages: Vec<StageSnap>,
}

/// What was read back after one stage while stepping through stages.
#[derive(Clone, Default)]
pub struct StageSnap {
    pub stage: usize,
    pub name: &'static str,
    pub substep: u32,
    pub layer: u32,
    pub ms: f32,
    /// Body AABBs after `body_aabb` (layer 2: broad-phase occupied volumes).
    pub aabb: Vec<([f32; 3], [f32; 3])>,
    /// Body poses at snapshot time (the layer 6-9 arrows are drawn from them).
    pub poses: Vec<DbgPose>,
    /// Pairs after the pair stage (layer 3) and the counter.
    pub pairs: Vec<[u32; 2]>,
    pub contacts: Vec<DbgContact>,
    /// Impulses after a solver iteration (layer 6).
    pub impulses: Vec<[[f32; 3]; 2]>,
    /// Depenetration shift after `depenetrate` (layer 7).
    pub dep: Vec<[f32; 4]>,
    /// CCD events after the stage (layer 8), 12 floats as in the tick ring.
    pub ccd: Vec<[f32; 12]>,
    /// Histogram counters (layers 2/4): the same layout as
    /// `read_sdf_dbg_counters`.
    pub counters: [u32; 6],
    pub n_pairs: u32,
    pub n_contacts: u32,
}

/// Control flags. EVERYTHING here is host-level observation/command: the
/// physics tick never reads a single one of them. `paused` and `step` are
/// consumed by the tick HOST loop (not by the physics), `view_*`/`layer_set`
/// by the frame. Atomics — a debugger that is off costs the frame one load.
#[derive(Default)]
pub struct DbgCtl {
    pub on: AtomicBool,
    /// World is paused. Set/cleared by the tick host loop; while set the host
    /// simply does not call `step()`. Physics does not know this flag.
    pub paused: AtomicBool,
    /// One tick forward request (`^`): the host performs EXACTLY one `step()`
    /// and stays paused. Consumed by the tick host loop / direct frame path.
    pub step_req: AtomicBool,
    /// Which ring tick the frame shows: 0 — the last recorded one,
    /// -1 .. -(trace_ticks-1) — back through the ring (down arrow).
    pub view_back: AtomicI32,
    /// Layer set (Tab): 0 — all, 1 — pairs only, 2 — contacts only,
    /// 3 — statics/geometry only.
    pub layer_set: AtomicU32,
    /// Stage of the displayed tick's record selected by the frame (left/right
    /// arrows); -1 — the whole recorded tick.
    pub view_stage: AtomicI64,
}

impl DbgCtl {
    pub fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }
    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }
    pub fn set_paused(&self, on: bool) {
        self.paused.store(on, Ordering::Release);
    }
    /// The frame asks for one tick forward (`^`).
    pub fn request_step(&self) {
        self.step_req.store(true, Ordering::Release);
    }
    /// Take the pending step request (true at most once per request).
    pub fn take_step(&self) -> bool {
        self.step_req.swap(false, Ordering::AcqRel)
    }
    pub fn view_back(&self) -> i32 {
        self.view_back.load(Ordering::Relaxed)
    }
    pub fn layer_set(&self) -> u32 {
        self.layer_set.load(Ordering::Relaxed)
    }
    pub fn view_stage(&self) -> i64 {
        self.view_stage.load(Ordering::Relaxed)
    }
}

/// A part of a convex decomposition, as the POLYHEDRON debug layer (12) needs
/// it: the polytope vertices/edges and the tangency points the 42 support
/// planes were built from.
///
/// Everything is in the body's FIELD NODE units, absolute node indices — the
/// same units as `part_planes` on the device. The frame converts to metres
/// with the body pose (`pos`, `quat`) and the constant `shift`/`step` below:
/// `world = rot(quat, shift + v·step) + pos` (the shader's `part_world`).
#[derive(Clone, Default)]
pub struct DbgPart {
    /// Vertices of `n_i·x ≤ d_i` (the host already computes them when baking
    /// `part_planes`; here they are just carried over for drawing).
    pub verts: Vec<[f32; 3]>,
    /// Unique edges, indices into `verts` (built once per bake).
    pub edges: Vec<[u32; 2]>,
    /// Support planes `n·x ≤ d` in absolute field nodes (48 = 42 directions +
    /// 6 box planes). The PICK uses them (`pick_body_parts`): a click must hit
    /// the polytope the layer draws, not the OBB. Copying them costs 768 B per
    /// part; the store is capped at 4096 parts, so this stays a few MB.
    pub planes: Vec<[f32; 4]>,
    /// Points where the 42 rays left the isosurface — where the unshifted
    /// support planes touch the surface. The gap between these crosses and
    /// the drawn (shifted) polytope face is the polyhedron-vs-surface error.
    /// Each point is CLAMPED INTO the polytope (`part_planes::clamp_into`), so
    /// it cannot hang outside a neighbour plane; `touch_out` counts residuals.
    pub touch: Vec<[f32; 3]>,
    /// Крестов касания, оставшихся СНАРУЖИ оболочки после склейки по всем 48
    /// плоскостям. Обязано быть 0 — это число HUD печатает как «кресты вне
    /// оболочки». Считается по тем же плоскостям, что нарисованы.
    pub touch_out: usize,
    /// Polytope volume, m³ (computed at bake from the shifted planes).
    pub vol_m3: f32,
    /// Радиус описанной сферы части в УЗЛАХ (`ptab[0].w`) — то, чем физика
    /// заменяет опору, когда вершин нет. В метры переводится шагом тела.
    pub rad: f32,
    /// Центроид занятых узлов части в узлах поля — от него считается опора
    /// (`part_support`: `max u·(v − c)`), поэтому диагностика пары берёт его
    /// же, а не центр габарита.
    pub centroid: [f32; 3],
    /// Volume by SDF nodes (occupied node count × step³), m³.
    pub sdf_m3: f32,
    /// `max|Δ|` of the surface outside the unshifted polytope, metres.
    pub dev_m: f32,
    /// Number of FINITE support planes (48 = 42 directions + 6 box planes,
    /// minus the degenerate `d = 1e30`).
    pub planes_n: u16,
    /// Vertices the vertex pass threw away as SPIKES (outside the part's bbox by
    /// more than a node). Counted by the SAME `polytope_verts` that builds the
    /// physics support vertices, so the number cannot disagree with physics.
    pub spikes: usize,
}

/// One body's parts (layer 12). Keyed by the stable body `id`: the frame finds
/// it from the selected pose, the pose itself supplies the up-to-date transform.
#[derive(Clone, Default)]
pub struct DbgPartBody {
    pub id: u64,
    pub step: f32,
    pub shift: [f32; 3],
    pub parts: Vec<DbgPart>,
}

/// Shared debugger state: the tick ring + control. The tick thread is the
/// single writer, the frame is the reader.
pub struct DbgShared {
    pub ctl: DbgCtl,
    /// Ring of recorded ticks (the head is evicted by `trace_ticks`). Every
    /// recorded tick carries its own stage snapshots — viewing a stage is a
    /// pure read of the record, there is no "play up to stage".
    pub ring: Mutex<VecDeque<TraceTick>>,
    pub trace_ticks: usize,
    pub trace_max_pairs: usize,
    pub trace_max_contacts: usize,
    /// Part polytopes per body (layer 12). Written by the tick thread when the
    /// debugger is on (at bake and on F7); the frame reads it under the lock.
    /// Bodies exist without this (bake happened before the debugger) — the
    /// layer then simply has nothing to draw for them.
    pub parts: Mutex<Vec<DbgPartBody>>,
    /// РАСКОЛ: родитель → его осколки (по id), только пока дебаггер включён.
    ///
    /// Зачем. Выбор в дебаггере — это id тела. Раскол id родителя УБИРАЕТ
    /// (слот занимает первый осколок, остальным даются новые id), поэтому
    /// наведённый на плиту выбор после раскола указывал в пустоту: `sel 1`
    /// в логе оставался, а все слои молча пустели (у слоя 12 — `planes 0`
    /// сразу после строки `planes: … рёбер 120`, это читалось как «слой не
    /// публикуется»). Здесь записано, КТО продолжил тело: `resolve_sel`
    /// переводит выбор на живых потомков, и слой показывает то, что реально
    /// осталось от выбранной плиты.
    pub splits: Mutex<Vec<(u64, Vec<u64>)>>,
}

impl DbgShared {
    pub fn new(trace_ticks: usize, max_pairs: usize, max_contacts: usize) -> Arc<DbgShared> {
        let depth = if trace_ticks == 0 { 1 } else { trace_ticks };
        Arc::new(DbgShared {
            ctl: DbgCtl::default(),
            ring: Mutex::new(VecDeque::with_capacity(depth)),
            trace_ticks: depth,
            trace_max_pairs: max_pairs,
            trace_max_contacts: max_contacts,
            parts: Mutex::new(Vec::new()),
            splits: Mutex::new(Vec::new()),
        })
    }

    /// Publish (or replace) one body's parts. The tick thread is the writer.
    pub fn set_parts(&self, body: DbgPartBody) {
        let mut p = self.parts.lock().unwrap();
        if let Some(slot) = p.iter_mut().find(|b| b.id == body.id) {
            *slot = body;
            return;
        }
        /* Потолок — не про радиус сцены, а про вес: ~1.2 КБ на кусок × 4096
         * кусков ≈ 5 МБ. Дальше не копим (слой рисует то, что успело лечь),
         * иначе долгая сессия превратила бы отладку в утечку памяти. */
        if p.iter().map(|b| b.parts.len()).sum::<usize>() + body.parts.len() > 4096 {
            return;
        }
        p.push(body);
    }

    /// Drop everything (debugger off) — the store has no life of its own.
    pub fn clear_parts(&self) {
        self.parts.lock().unwrap().clear();
        self.splits.lock().unwrap().clear();
    }

    /// ВСЕ опубликованные части: нужны клику (луч против многогранника идёт
    /// по любым телам под курсором, не только по выбранным). Копия — только
    /// на клик, не в кадре.
    pub fn all_parts(&self) -> Vec<DbgPartBody> {
        self.parts.lock().unwrap().clone()
    }

    /// Parts of just the SELECTED bodies: the layer never draws unselected
    /// ones, so the frame does not pay for copying the whole store.
    pub fn parts_for(&self, sel: &[u64]) -> Vec<DbgPartBody> {
        if sel.is_empty() {
            return Vec::new();
        }
        let p = self.parts.lock().unwrap();
        p.iter().filter(|b| sel.contains(&b.id)).cloned().collect()
    }

    /// Записать, что тело `parent` раскололось на `children` (ids, порядок
    /// осколков). Пишет такт, читает кадр; ключ — id, поэтому повторная запись
    /// того же родителя заменяет прежнюю (слотов меньше, чем раскладок — часть
    /// могла не родиться, и старый список был бы ложью).
    pub fn note_split(&self, parent: u64, children: &[u64]) {
        if children.is_empty() {
            return;
        }
        let mut s = self.splits.lock().unwrap();
        if let Some(e) = s.iter_mut().find(|e| e.0 == parent) {
            e.1 = children.to_vec();
            return;
        }
        /* Потолок — про вес, а не про радиус: ~64 Б на запись, 4096 записей
         * это 256 КБ. Дальше не копим: долгая сессия — не утечка. */
        if s.len() >= 4096 {
            s.remove(0);
        }
        s.push((parent, children.to_vec()));
    }

    /// Живые id, на которые в действительности указывает выбор.
    ///
    /// Выбор — это id тела, а раскол id родителя убирает. Идём по журналу
    /// расколов: id, которого нет в `alive`, заменяется своими осколками —
    /// и так до 8 расколов вглубь (глубже тело уже пыль). Порядок сохраняется,
    /// дубликаты схлопываются.
    ///
    /// Если потомков нет вовсе (тело исчезло не от раскола — вышло за границы,
    /// исчерпало TTL), id остаётся КАК ЕСТЬ: слои его не нарисуют, а HUD
    /// честно скажет `not in record`. Подменять его чужим телом нельзя.
    pub fn resolve_sel(&self, sel: &[u64], alive: &[u64]) -> Vec<u64> {
        if sel.is_empty() {
            return Vec::new();
        }
        let splits = self.splits.lock().unwrap();
        if splits.is_empty() || sel.iter().all(|id| alive.contains(id)) {
            return sel.to_vec();
        }
        let mut out: Vec<u64> = Vec::with_capacity(sel.len());
        let mut seen: Vec<u64> = Vec::new();
        for &id in sel {
            resolve_one(id, 0, false, alive, &splits, &mut seen, &mut out);
        }
        out
    }

    /// То же, но «живые» берутся из поз кадра: тело, которое слой нарисовать
    /// не может (мёртвое, NaN, нечисловая поза), для выбора равно исчезшему.
    pub fn resolve_sel_poses(&self, sel: &[u64], poses: &[DbgPose]) -> Vec<u64> {
        if sel.is_empty() {
            return Vec::new();
        }
        let alive: Vec<u64> = poses
            .iter()
            .filter(|p| p.alive && !p.nan && p.pos.iter().all(|v| v.is_finite()))
            .map(|p| p.id)
            .collect();
        self.resolve_sel(sel, &alive)
    }

    /// Record a tick: the oldest one is evicted by the `trace_ticks` ring.
    pub fn push(&self, t: TraceTick) {
        let mut r = self.ring.lock().unwrap();
        while r.len() >= self.trace_ticks {
            r.pop_front();
        }
        r.push_back(t);
    }

    /// The record at an offset back from the last (`back` = 0..trace_ticks-1).
    pub fn get_back(&self, back: usize) -> Option<TraceTick> {
        let r = self.ring.lock().unwrap();
        if r.is_empty() {
            return None;
        }
        let idx = r.len().checked_sub(back + 1)?;
        Some(r[idx].clone())
    }

    pub fn last(&self) -> Option<TraceTick> {
        self.ring.lock().unwrap().back().cloned()
    }

    /// Соседи набора по ПОСЛЕДНЕЙ записи: id тел по парам ∪ контактам, кроме
    /// самих выбранных. Такт целиком НЕ копируется — читается под замком
    /// кольца; нужен синему тинту мешей кадра (`dbg_view::neighbors_by_id`).
    pub fn neighbors(&self, sel: &[u64]) -> Vec<u64> {
        if sel.is_empty() {
            return Vec::new();
        }
        let r = self.ring.lock().unwrap();
        r.back()
            .map(|t| crate::dbg_view::neighbors_by_id(t, sel))
            .unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.ring.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Пара тактов, которую КАДР сейчас рисует: `(prev, cur)`.
    ///
    /// `cur` — такт N, `prev` — такт N−1. Оба взяты так, что кадр
    /// интерполирует между ДВУМЯ ПОЛНЫМИ тактами одного банка: в двух
    /// очередях — по метке публикации (`pub_label`, она растёт на 1 на
    /// публикацию), в одной — по порядку кольца (там банка нет, кадр читает
    /// буфер физики).
    ///
    /// Зачем: пока оверлей рисовал последний записанный такт как есть, а меш —
    /// пару из банка, между кадрами они стояли в РАЗНЫХ тактах, и объекты
    /// «дёргались вперёд-назад». Теперь оба конца пары — записи кольца, и
    /// поза оверлея считается тем же `interp::pose_between`.
    pub fn pair_for_frame(&self, pub_label: u64) -> Option<(TraceTick, TraceTick)> {
        let r = self.ring.lock().unwrap();
        if r.len() < 2 {
            return None;
        }
        let cur = if pub_label != 0 {
            // Метка публикации такта N; предыдущая публикация — N−1.
            // Ищем метку `pub_label`; нет её (кольцо коротко / метка
            // вытеснена) — падаем на порядок кольца.
            r.iter().position(|t| t.pub_label == pub_label)
                .or_else(|| r.iter().position(|t| t.pub_label == pub_label.saturating_sub(1)))
        } else {
            None
        };
        let i = cur.unwrap_or(r.len() - 1);
        let i = i.max(1);
        Some((r[i - 1].clone(), r[i].clone()))
    }
}

/// Один id: жив — оставить; нет — спуститься в осколки (см. `resolve_sel`).
///
/// `from_split` отличает «пользователь выбрал тело, которого уже нет» (id
/// остаётся — HUD честно скажет `not in record`) от «осколок выбранного тела
/// умер» (его в наборе больше нет: осколки — часть выбора, а не сам выбор).
fn resolve_one(
    id: u64,
    depth: u32,
    from_split: bool,
    alive: &[u64],
    splits: &[(u64, Vec<u64>)],
    seen: &mut Vec<u64>,
    out: &mut Vec<u64>,
) {
    if seen.contains(&id) {
        return;
    }
    seen.push(id);
    if alive.contains(&id) || depth >= 8 {
        out.push(id);
        return;
    }
    match splits.iter().find(|e| e.0 == id) {
        Some((_, kids)) if !kids.is_empty() => {
            for &k in kids {
                resolve_one(k, depth + 1, true, alive, splits, seen, out);
            }
        }
        // Осколок исчез, и своих осколков у него нет: он выбыл из выбора.
        // Выбранное пользователем тело без раскола — оставляем как есть.
        _ if from_split => {}
        _ => out.push(id),
    }
}

/// Хостовый ритм такта: накопитель, пауза и «ровно один шаг».
///
/// Это ЧИСТО хостовая логика — такт физики её не видит. Поэтому её можно
/// проверить числами без GPU: пауза не копит время, после снятия нет догона,
/// каждое нажатие `^` даёт ровно один такт.
pub struct TickPacer {
    pub tick: f32,
    pub acc: f32,
    pub paused: bool,
    step: bool,
}

impl TickPacer {
    pub fn new(tick: f32) -> Self {
        /* Первый такт — сразу: иначе старт «пустой», пока не пройдёт период. */
        Self { tick, acc: tick, paused: false, step: false }
    }
    /// Вход/выход из паузы ОБНУЛЯЕТ накопитель: время, простоявшее в паузе,
    /// не становится долгом, который потом «догоняется» пачкой тактов.
    pub fn set_paused(&mut self, on: bool) {
        if on != self.paused {
            self.paused = on;
            self.acc = 0.0;
            self.step = false;
        }
    }
    pub fn request_step(&mut self) {
        self.step = true;
    }
    /// Прошло `dt` секунд. В паузе накопитель не растёт вовсе.
    pub fn advance(&mut self, dt: f32) {
        if !self.paused {
            self.acc += dt;
        }
    }
    /// Пора ли запускать ещё один такт (на паузе — только по `^`).
    pub fn due(&self) -> bool {
        if self.paused {
            self.step
        } else {
            self.acc >= self.tick
        }
    }
    /// Такт запущен: списать время или израсходовать `^`.
    pub fn consumed(&mut self) {
        if self.paused {
            self.step = false;
            self.acc = 0.0;
        } else {
            self.acc -= self.tick;
        }
    }
    /// Конец оборота: в паузе долг нулевой, иначе — не больше периода.
    pub fn settle(&mut self) {
        if self.paused {
            self.acc = 0.0;
        } else {
            self.acc = self.acc.min(self.tick);
        }
    }
}

/// Разложение записи пары на слота: шейдеры пишут `uvec2` как
/// `(slot << PART_BITS) | номер части` (`shaders/common.glsl`, `part_pack`).
/// Это же число читает отладка — без сдвига «слотом» становится упакованное
/// значение, и поза не находится ни у одной пары (кроме редких совпадений).
pub const PART_BITS: u32 = 7;

/// `PART_WHOLE` из того же `part_pack`: «разложения на части нет».
pub const PART_WHOLE: u32 = 64;

/// Слот тела из записи пары (`part_slot_of` в `common.glsl`).
pub fn pair_slot_of(packed: u32) -> u32 {
    packed >> PART_BITS
}

/// Stable color of a pair — hash of the id pair (spec: "its own color").
/// Identical on the frame and on the record: one call, one definition.
pub fn pair_color(a: u32, b: u32) -> [f32; 3] {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let mut h = (lo as u64) << 32 | hi as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 29;
    let r = (h & 0xff) as f32 / 255.0;
    let g = ((h >> 8) & 0xff) as f32 / 255.0;
    let b2 = ((h >> 16) & 0xff) as f32 / 255.0;
    // Never sink into black and never stay pastel: normalize by luminance.
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b2;
    let k = if lum < 1e-3 { 1.0 } else { (0.85 / lum).min(1.6) };
    [(r * k).min(1.0), (g * k).min(1.0), (b2 * k).min(1.0)]
}

/// Layer allowed under the current set (Tab). 0 — "all".
pub fn layer_allowed(layer_set: u32, layer: u32) -> bool {
    // 100+N (VF_DBG_LAYER=N): ровно один слой N — чтобы снять послойный
    // счётчик линий (`[dbg] draw N lines`) без раскладки Tab.
    if layer_set >= 100 {
        return layer_set - 100 == layer;
    }
    match layer_set {
        0 => true,
        1 => layer == 3 || layer == 4, // pairs only
        // contacts: ЦМ и отвес (11) входят ОБЯЗАТЕЛЬНО — в этом наборе ищут
        // именно «где ЦМ относительно пятна опоры», и маркер без контактов
        // (или контакты без маркера) ответить на вопрос не могут.
        2 => layer == 5 || layer == 6 || layer == 7 || layer == 8 || layer == 11,
        3 => layer == 1 || layer == 2 || layer == 10, // "statics"/geometry
        4 => layer == 11, // центр масс и отвес
        // Многогранники частей (12): только они. Слой рисует лишь ВЫБРАННЫЕ
        // тела, поэтому пустой набор = пустой кадр — это и есть «только
        // planes», а не «покажи всё».
        5 => layer == 12,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(n: u64) -> TraceTick {
        TraceTick {
            tick: n,
            ..Default::default()
        }
    }

    #[test]
    fn ring_holds_exactly_trace_ticks_and_back_step_is_recorded_numbers() {
        let d = DbgShared::new(8, 0, 0);
        for i in 1..=20 {
            d.push(tick(i));
        }
        // The ring holds exactly 8 ticks: a back step of 8 = the freshest record.
        assert_eq!(d.len(), 8);
        assert_eq!(d.get_back(0).unwrap().tick, 20);
        assert_eq!(d.get_back(7).unwrap().tick, 13);
        // Beyond the ring — empty, not "out of bounds".
        assert!(d.get_back(8).is_none());
        // A back step shows EXACTLY the recorded numbers: no recomputation.
        let t = d.get_back(3).unwrap();
        assert_eq!(t.tick, 17);
    }

    #[test]
    fn pair_color_is_stable_and_order_independent() {
        let a = pair_color(7, 42);
        let b = pair_color(42, 7);
        assert_eq!(a, b);
        assert_ne!(pair_color(7, 42), pair_color(7, 43));
        assert!(a.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn pair_slots_are_unpacked_with_the_shader_bit_width() {
        // Пара пишется как part_pack(slot, part) = (slot << PART_BITS) | part:
        // без сдвига поза не находится, и слой 3 рисует один бокс на всё.
        for slot in [0u32, 1, 2, 17, 255, 1023] {
            assert_eq!(pair_slot_of(slot << PART_BITS | PART_WHOLE), slot);
        }
        assert_ne!(pair_slot_of(1u32 << PART_BITS | PART_WHOLE), 193);
        // Константа обязана совпадать с шейдером: иначе debugger молча
        // начнёт читать не те слоты (тест ловит рассинхрон, не рендер).
        let common = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/common.glsl");
        if let Ok(src) = std::fs::read_to_string(&common) {
            let bits = src
                .lines()
                .find(|l| l.trim_start().starts_with("const uint PART_BITS"))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').trim_end_matches('u').parse::<u32>().ok())
                .expect("PART_BITS в common.glsl не разобран");
            let whole = src
                .lines()
                .find(|l| l.trim_start().starts_with("const uint PART_WHOLE"))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').trim_end_matches('u').parse::<u32>().ok())
                .expect("PART_WHOLE в common.glsl не разобран");
            assert_eq!(bits, PART_BITS, "PART_BITS Rust ≠ GLSL");
            assert_eq!(whole, PART_WHOLE, "PART_WHOLE Rust ≠ GLSL");
        }
    }

    #[test]
    fn frame_pair_is_two_consecutive_publications_of_one_bank() {
        let d = DbgShared::new(8, 0, 0);
        for i in 1..=5u64 {
            let mut t = tick(i);
            t.pub_label = i + 10; // публикации идут +1, номер такта тоже
            d.push(t);
        }
        // Кадр ждёт метку публикации 13 → это такт 3, пара (2,3).
        let (prev, cur) = d.pair_for_frame(13).unwrap();
        assert_eq!((prev.tick, cur.tick), (2, 3));
        // Метки нет (одна очередь: pub_label == 0) — последние два такта кольца.
        let (p2, c2) = d.pair_for_frame(0).unwrap();
        assert_eq!((p2.tick, c2.tick), (4, 5));
        // Одна запись — пары нет: интерполировать не между чем.
        let single = DbgShared::new(8, 0, 0);
        single.push(tick(1));
        assert!(single.pair_for_frame(0).is_none());
        // Метка вытеснена кольцом — не паникуем, берём свежие два такта.
        let (p3, c3) = d.pair_for_frame(999).unwrap();
        assert_eq!((p3.tick, c3.tick), (4, 5));
    }

    #[test]
    fn layer_gate_covers_all_layers() {
        for l in 1..=11 {
            assert!(layer_allowed(0, l), "набор «всё» обязан включать слой {l}");
        }
        // Not a single layer gets lost under any set: every one shows somewhere.
        for l in 1..=11 {
            assert!((0..=4).any(|s| layer_allowed(s, l)), "layer {l} lost");
        }
        // Контакты (набор 2) ОБЯЗАНЫ нести ЦМ и отвес: в этом наборе их и
        // ищут. Слои 1–4 при этом в набор не протекают.
        assert!(layer_allowed(2, 11), "набор контактов без слоя 11");
        for l in [1u32, 2, 3, 4, 9, 10] {
            assert!(!layer_allowed(2, l), "слой {l} протёк в набор «контакты»");
        }
        for s in [1u32, 3] {
            assert!(!layer_allowed(s, 11), "set {s} не должен включать слой 11");
        }
        assert!(layer_allowed(4, 11));
        for l in 1..=10 {
            assert!(!layer_allowed(4, l), "слой {l} протёк в набор «центр масс»");
        }
    }

    /// Пауза 2 секунды: накопитель не растёт, после снятия — НОЛЬ догоняющих
    /// тактов. Числа: за 2 с при 20 Гц «набежало бы» 40 тактов, получаем 0,
    /// а первый такт после снятия — ровно один, по периоду.
    #[test]
    fn a_two_second_pause_catches_up_with_zero_ticks() {
        let mut p = TickPacer::new(0.05);
        assert!(p.due());
        p.consumed(); // первый такт сразу
        p.set_paused(true);
        let mut ticks = 0;
        for _ in 0..240 {
            p.advance(1.0 / 120.0); // 2 с по кадрам
            if p.due() {
                ticks += 1;
                p.consumed();
            }
            p.settle();
        }
        assert_eq!(ticks, 0, "пауза выдала {ticks} тактов вместо 0");
        assert_eq!(p.acc, 0.0);
        p.set_paused(false);
        // Сразу после снятия — ни одного такта: долга нет.
        assert!(!p.due(), "после паузы мир догнал {} тактов", p.acc / p.tick);
        // Период прошёл — ровно один, без пачки.
        p.advance(0.05);
        assert!(p.due());
        p.consumed();
        assert!(!p.due(), "после одного такта второй взялся из ниоткуда");
    }

    /// `^` пять раз — ровно пять тактов, между нажатиями мир стоит.
    #[test]
    fn five_step_presses_are_exactly_five_ticks() {
        let mut p = TickPacer::new(0.05);
        p.set_paused(true);
        let mut ticks = 0;
        for _ in 0..5 {
            p.request_step();
            let mut per_press = 0;
            while p.due() {
                ticks += 1;
                per_press += 1;
                p.consumed();
                if per_press > 1 {
                    break;
                }
            }
            assert_eq!(per_press, 1, "одно нажатие ^ дало {per_press} тактов");
            p.advance(1.0); // между нажатиями прошла «секунда»
            p.settle();
            assert!(!p.due(), "мир поехал сам между нажатиями");
        }
        assert_eq!(ticks, 5);
    }

    /* ── Выбор после раскола: id родителя исчезает, выбор идёт в осколки ── */

    #[test]
    fn resolve_sel_keeps_a_living_body_as_is() {
        let d = DbgShared::new(8, 0, 0);
        d.note_split(1, &[514, 515, 516, 517]);
        // Родитель жив — осколки не подставляются (иначе выбор «размножится»).
        assert_eq!(d.resolve_sel(&[1], &[1, 514, 515]), vec![1]);
        // Выбор пуст — пуст и результат (набор «planes only» без выбора пуст).
        assert!(d.resolve_sel(&[], &[1, 514]).is_empty());
    }

    #[test]
    fn resolve_sel_follows_a_fractured_body_to_its_pieces() {
        let d = DbgShared::new(8, 0, 0);
        d.note_split(1, &[514, 515, 516, 517]);
        // Плиты 1 больше нет (раскол) — выбор обязан стать её осколками.
        assert_eq!(
            d.resolve_sel(&[1], &[514, 515, 516, 517]),
            vec![514, 515, 516, 517]
        );
        // Раскол второго порядка: 515 раскололся на 600/601 — идём насквозь.
        d.note_split(515, &[600, 601]);
        assert_eq!(
            d.resolve_sel(&[1], &[514, 516, 517, 600, 601]),
            vec![514, 600, 601, 516, 517]
        );
        // Мёртвый потомок без своих детей пропадает, живые едут дальше.
        assert_eq!(
            d.resolve_sel(&[1], &[516, 517, 600, 601]),
            vec![600, 601, 516, 517]
        );
    }

    #[test]
    fn resolve_sel_leaves_an_id_that_did_not_fracture_alone() {
        let d = DbgShared::new(8, 0, 0);
        d.note_split(1, &[514, 515]);
        // Тело исчезло не от раскола (границы/TTL): чужое тело не подставляем,
        // слой нарисует пусто, HUD честно скажет `not in record`.
        assert_eq!(d.resolve_sel(&[9], &[514, 515]), vec![9]);
        // Повторный раскол того же родителя заменяет список, а не копит.
        d.note_split(1, &[700, 701, 702]);
        assert_eq!(d.resolve_sel(&[1], &[700, 701, 702]), vec![700, 701, 702]);
    }

    #[test]
    fn resolve_sel_poses_skips_nan_and_dead_poses() {
        let d = DbgShared::new(8, 0, 0);
        d.note_split(1, &[514, 515]);
        let dead = DbgPose { slot: 0, id: 1, alive: false, ..Default::default() };
        let nan = DbgPose { slot: 1, id: 514, nan: true, alive: true, ..Default::default() };
        let live = DbgPose {
            slot: 2,
            id: 515,
            alive: true,
            pos: [0.0, 0.0, 0.0],
            ..Default::default()
        };
        // Мёртвая поза родителя и NaN-осколок — не «живые»: выбор уходит на 515.
        assert_eq!(d.resolve_sel_poses(&[1], &[dead, nan, live]), vec![515]);
    }
}
