//! Почему ЖИВОЙ и ВИДИМЫЙ осколок не участвует в контактах.
//!
//! Вопрос владельца (RX 6600, RADV): после раскола плиты часть осколков видна
//! на экране, но другие тела проходят сквозь них — «для солвера их нет».
//!
//! Проба считает по каждому осколку на каждом такте, ЧИСЛАМИ С УСТРОЙСТВА:
//!
//!   поле      — есть ли дескриптор SDF в слоте (`dims > 0`);
//!   части     — сколько частей опубликовало разложение (`part_cnt`) и лежат ли
//!               они ВНУТРИ габарита своего поля (строка чужого поля — признак
//!               устаревшей таблицы частей);
//!   пары      — сколько пар широкого прохода ссылаются на слот (`sdf_pairs`);
//!   контакты  — сколько контактов в списке тела (`sdf_contact`);
//!   виден     — число индексов в indirect-команде слота;
//!
//! и сверяет с ПОСТРОЧНЫМ CPU-ОРАКУЛОМ широкого прохода (`sdf_pairs_parts.comp`):
//! те же позы (НА НАЧАЛО такта — `prev_*`), тот же габарит поля/частей в мире,
//! та же маржа (3 шага узла + относительный путь за такт). Если по оракулу пара
//! ОБЯЗАНА найтись, а её нет — это и есть выпавший из физики осколок.
//!
//! Сон выключается: уснувшая пара контактов не ищет ЗАКОННО, и без этого проба
//! мерила бы сон как пропажу.
//!
//! Запуск (нужен SPIR-V):
//!   VF_SHADERS=$(nix build .#spirv --print-out-paths --no-link) \
//!     cargo run --release -p voxelforge-refsim --example probe_shard_physics
//! Переменные: VF_SPLITS (24), VF_TICKS (3), VF_VERBOSE=1, VF_TRACE=1.

use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::{find_shaders, GpuBody};

#[derive(Default, Clone, Copy)]
struct Count {
    shards: usize,
    visible: usize,
    no_field: usize,
    no_parts: usize,
    no_pairs: usize,
    no_contacts: usize,
    missed: usize,
    missed_sphere: usize,
    dropped_real: usize,
    must_pair: usize,
    parts_outside: usize,
}

/// Один такт + ЭМУЛЯЦИЯ КАДРА: марчинг живёт в кадровой очереди (после eb9dcb5),
/// и без этого прогона «виден ли» всегда ноль.
fn tick(w: &mut Live) {
    w.step(1.0 / 20.0, 2, 2);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        let sync = w.mesh_sync();
        let _g = sync.lock.lock().unwrap();
        w.gpu.run_mesh_pass_sync(steps);
    }
    /* Такт отправляется БЕЗ ожидания (это и есть его смысл). Проба читает
     * счётчики с устройства, поэтому обязана дождаться — иначе читает
     * обнулённые хостом значения и «находит» пропажу пар, которой нет. */
    w.gpu.wait_idle();
}

fn quat_rot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let u = [x, y, z];
    let t = [
        2.0 * (u[1] * v[2] - u[2] * v[1]),
        2.0 * (u[2] * v[0] - u[0] * v[2]),
        2.0 * (u[0] * v[1] - u[1] * v[0]),
    ];
    [
        v[0] + w * t[0] + (u[1] * t[2] - u[2] * t[1]),
        v[1] + w * t[1] + (u[2] * t[0] - u[0] * t[2]),
        v[2] + w * t[2] + (u[0] * t[1] - u[1] * t[0]),
    ]
}

/// Обратный поворот кватерниона (q и -q — один поворот, знак не важен).
fn inv_quat(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

type Desc = ([i32; 4], [i32; 4], [f32; 4], [f32; 4]);
type PartRow = ([f32; 3], [f32; 3], [f32; 3], f32, f32);
type Box = ([f32; 3], [f32; 3]);

/// Часть в мире для оракула: бокс, центроид в узлах, радиус описанной сферы.
struct WPart {
    bx: Box,
    ctr: [f32; 3],
    rad_m: f32,
}

/// Габарит ЧАСТИ в мире — построчный порт `part_world()` из
/// `sdf_pairs_parts.comp`: 8 углов узлового бокса через позу тела и `shift`.
fn part_world_box(d: &Desc, pos: [f32; 3], quat: [f32; 4], lo: [f32; 3], hi: [f32; 3]) -> Box {
    let step = d.2[0];
    let shift = [d.3[0], d.3[1], d.3[2]];
    let mut wlo = [f32::MAX; 3];
    let mut whi = [f32::MIN; 3];
    for c in 0..8 {
        let n = [
            if c & 1 != 0 { hi[0] } else { lo[0] },
            if c & 2 != 0 { hi[1] } else { lo[1] },
            if c & 4 != 0 { hi[2] } else { lo[2] },
        ];
        let p = quat_rot(
            quat,
            [
                shift[0] + n[0] * step,
                shift[1] + n[1] * step,
                shift[2] + n[2] * step,
            ],
        );
        for k in 0..3 {
            wlo[k] = wlo[k].min(p[k] + pos[k]);
            whi[k] = whi[k].max(p[k] + pos[k]);
        }
    }
    (wlo, whi)
}

/// Части тела в УЗЛАХ поля: `(lo, hi, центроид, радиус описанной сферы)`. У слота
/// без разложения — одна «вся» часть, то есть габарит поля (ровно как
/// `part_of(PART_WHOLE)`), с центром и радиусом габарита.
fn part_nodes(d: &Desc, rows: &[PartRow], pcnt: u32) -> Vec<([f32; 3], [f32; 3], [f32; 3], f32)> {
    if pcnt == 0 || rows.is_empty() {
        let lo = [d.0[0] as f32, d.0[1] as f32, d.0[2] as f32];
        let hi = [
            lo[0] + (d.0[3] - 1) as f32,
            lo[1] + (d.1[0] - 1) as f32,
            lo[2] + (d.1[1] - 1) as f32,
        ];
        let ctr = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let rad = 0.5 * ((hi[0] - lo[0] + 1.0).powi(2)
            + (hi[1] - lo[1] + 1.0).powi(2)
            + (hi[2] - lo[2] + 1.0).powi(2))
        .sqrt();
        return vec![(lo, hi, ctr, rad)];
    }
    rows.iter()
        .take(pcnt.min(64) as usize)
        .map(|r| (r.0, r.1, r.2, r.3))
        .collect()
}

/// Части в мире: бокс, центр бокса и радиус описанной сферы (в метрах) —
/// как `part_world()`. Центр сферы — ЦЕНТР БОКСА (правка шейдера): с
/// центроидом сфера не накрывала бокс и отсев терял настоящие контакты.
fn world_parts(
    d: &Desc,
    pos: [f32; 3],
    quat: [f32; 4],
    nodes: &[([f32; 3], [f32; 3], [f32; 3], f32)],
) -> Vec<WPart> {
    let step = d.2[0];
    nodes
        .iter()
        .map(|(lo, hi, _centroid, rad)| {
            let cbox = [
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ];
            let p = quat_rot(
                quat,
                [
                    d.3[0] + cbox[0] * step,
                    d.3[1] + cbox[1] * step,
                    d.3[2] + cbox[2] * step,
                ],
            );
            WPart {
                bx: part_world_box(d, pos, quat, *lo, *hi),
                ctr: [p[0] + pos[0], p[1] + pos[1], p[2] + pos[2]],
                rad_m: rad * step,
            }
        })
        .collect()
}

fn overlap(a: Box, b: Box, pad: f32) -> bool {
    (0..3).all(|k| a.0[k] - pad <= b.1[k] && b.0[k] - pad <= a.1[k])
}

/// Что проба знает о теле на этот такт (позы — НА НАЧАЛО такта).
struct Pre {
    slot: usize,
    pos: [f32; 3],
    quat: [f32; 4],
    vel: [f32; 3],
    has_field: bool,
    parts: Vec<([f32; 3], [f32; 3], [f32; 3], f32)>,
    world_parts: Vec<WPart>,
    aabb: Box,
    step: f32,
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let splits: usize = std::env::var("VF_SPLITS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let ticks_between: usize =
        std::env::var("VF_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let verbose = std::env::var("VF_VERBOSE").is_ok();
    let trace = std::env::var("VF_TRACE").is_ok();
    let field_oracle = std::env::var("VF_FIELD").is_ok();
    let mut dumped = false;
    let dt = 1.0f32 / 20.0;
    /* Широкий проход живёт в push как `pc.prm0.x`, то есть h = dt / ПОДШАГИ, а не
     * dt: с двумя подшагами оба запаса вдвое меньше. Оракул, взявший dt, находит
     * пары, которых шейдер законно не строит (расхождение 2 см и меньше). */
    let h = dt / 2.0;

    let mut w = Live::new(&sh);
    w.set_sleep(false);
    let (g, t, _pg, _pt, split) = w.gpu.queues();
    println!(
        "устройство: {} · очередей кадр {g} / такт {t} · split (две очереди) {}",
        w.gpu.name, split
    );
    println!("контакты: SDF-поля · по частям · тактов между расколами {ticks_between}");

    tick(&mut w);
    let mut total = Count::default();
    let mut examples: Vec<String> = Vec::new();

    for round in 0..splits {
        let target = w
            .bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.alive && b.kind != Kind::Bullet)
            .max_by(|a, b| a.1.tets.len().cmp(&b.1.tets.len()).then(a.0.cmp(&b.0)))
            .map(|(s, _)| s);
        let Some(slot) = target else { break };
        let p = w.bodies[slot].pos;
        let n_new = 3 + (round % 4);
        let off = [0.05 + 0.02 * (round % 3) as f64, 0.0, 0.04 * ((round % 2) as f64 - 0.5)];
        w.split(
            slot,
            [(p[0] + off[0]) as f32, (p[1] + off[1]) as f32, (p[2] + off[2]) as f32],
            1500.0,
            n_new,
        );
        for _ in 0..ticks_between {
            tick(&mut w);
            if trace {
                let pc = w.gpu.read_sdf_paircnt();
                let pairs = w.gpu.read_sdf_pairs().len();
                println!(
                    "    такт: живых {} · gpu n {} · пар {pairs} · счётчик {pc:?}",
                    w.alive_count(),
                    w.gpu.n
                );
            }
        }

        /* --- снимок состояния с устройства ---------------------------------- */
        let cap = w.gpu.capacity();
        let descs = w.gpu.read_sdf_descs(cap);
        let parts = w.gpu.read_parts(cap);
        let pairs = w.gpu.read_sdf_pairs();
        let pcnt = w.gpu.read_sdf_paircnt();
        let idx = w.gpu.mesh_index_counts_dbg(0);
        let contacts = w.gpu.read_contacts();
        /* Состояние читаем из БУФЕРА ФИЗИКИ (`bodies[0]`), а не из банка кадра:
         * опубликованный банк по построению на такт позади (кадр интерполирует),
         * и оракул по нему сравнивал бы пары одного такта с позами другого. */
        let mut live_now: Vec<GpuBody> = Vec::new();
        for s in 0..w.gpu.n {
            live_now.push(w.gpu.read_body(s).unwrap_or_default());
        }
        let bank = &live_now;

        let live: Vec<usize> = (0..w.bodies.len())
            .filter(|&s| w.bodies[s].alive && w.bodies[s].kind != Kind::Bullet)
            .collect();

        /* Кто с кем в паре по СЧЁТЧИКУ УСТРОЙСТВА. */
        let mut dev_pair = vec![vec![0usize; cap]; cap];
        let mut per_slot_pairs = vec![0usize; cap];
        for pr in &pairs {
            let a = (pr[0] >> 7) as usize;
            let b = (pr[1] >> 7) as usize;
            if a < cap && b < cap {
                dev_pair[a][b] += 1;
                dev_pair[b][a] += 1;
                per_slot_pairs[a] += 1;
                per_slot_pairs[b] += 1;
            }
        }

        /* Пред-расчёт по каждому живому телу — теми же позами, что у шейдера. */
        let mut pre: Vec<Pre> = Vec::with_capacity(live.len());
        for &s in &live {
            let d = descs.get(s).copied().unwrap_or_default();
            let has_field = d.0[3] > 0 && d.1[0] > 0 && d.1[1] > 0;
            let (np, rows_p) = parts.get(s).cloned().unwrap_or((0, Vec::new()));
            let g = bank.get(s);
            let (pos, quat) = match g {
                Some(g) => (
                    [g.prev_pos_r[0], g.prev_pos_r[1], g.prev_pos_r[2]],
                    [g.prev_quat[0], g.prev_quat[1], g.prev_quat[2], g.prev_quat[3]],
                ),
                None => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
            };
            let vel = g.map(|g| [g.vel_m[0], g.vel_m[1], g.vel_m[2]]).unwrap_or([0.0; 3]);
            let pb = part_nodes(&d, &rows_p, if has_field { np } else { 0 });
            let world_parts = world_parts(&d, pos, quat, &pb);
            let mut aabb = ([f32::MAX; 3], [f32::MIN; 3]);
            for b in &world_parts {
                for k in 0..3 {
                    aabb.0[k] = aabb.0[k].min(b.bx.0[k]);
                    aabb.1[k] = aabb.1[k].max(b.bx.1[k]);
                }
            }
            let infl = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt() * h;
            aabb.0 = [aabb.0[0] - infl, aabb.0[1] - infl, aabb.0[2] - infl];
            aabb.1 = [aabb.1[0] + infl, aabb.1[1] + infl, aabb.1[2] + infl];
            pre.push(Pre {
                slot: s,
                pos,
                quat,
                vel,
                has_field,
                parts: pb,
                world_parts,
                aabb,
                step: d.2[0],
            });
        }

        let mut c = Count { shards: live.len(), ..Default::default() };
        let mut rows: Vec<String> = Vec::new();
        for (i, pr) in pre.iter().enumerate() {
            let s = pr.slot;
            let b = &w.bodies[s];
            let d = descs.get(s).copied().unwrap_or_default();
            let (np, rows_p) = parts.get(s).cloned().unwrap_or((0, Vec::new()));
            let npairs = per_slot_pairs[s];
            let ncont = contacts.get(s).map(|v| v.len()).unwrap_or(0);
            let visible = idx.get(s).copied().unwrap_or(0) > 0;
            let g = bank.get(s);
            let asleep = g.map(|g| g.misc[1] > 0.5).unwrap_or(false);

            /* Части обязаны лежать ВНУТРИ габарита своего поля. */
            let mut outside = 0usize;
            if pr.has_field && np > 0 {
                let flo = [d.0[0] as f32, d.0[1] as f32, d.0[2] as f32];
                let fhi = [
                    flo[0] + (d.0[3] - 1) as f32,
                    flo[1] + (d.1[0] - 1) as f32,
                    flo[2] + (d.1[1] - 1) as f32,
                ];
                for (plo, phi, _ctr, _rad, _cnt) in &rows_p {
                    if (0..3).any(|k| plo[k] < flo[k] - 1.0 || phi[k] > fhi[k] + 1.0) {
                        outside += 1;
                    }
                }
            }

            /* Оракул: с кем пара ОБЯЗАНА найтись. Условия ровно шейдерные:
             * габариты тел (с запасом на путь) пересекаются, у обоих есть
             * поле, и какая-то пара ЧАСТЕЙ проходит по марже. */
            let mut missed_me = 0usize;
            let mut missed_sphere = 0usize;
            let mut missing_desc = String::new();
            if pr.has_field {
                for (j, o) in pre.iter().enumerate() {
                    if i == j || !o.has_field {
                        continue;
                    }
                    if !overlap(pr.aabb, o.aabb, 0.0) {
                        continue;
                    }
                    let pad = 3.0 * pr.step.min(o.step)
                        + ((pr.vel[0] - o.vel[0]).powi(2)
                            + (pr.vel[1] - o.vel[1]).powi(2)
                            + (pr.vel[2] - o.vel[2]).powi(2))
                        .sqrt()
                            * h;
                    /* Условия ровно как в `sdf_pairs_parts.comp`: (1) боксы
                     * частей с маржой; (2) описанные сферы вокруг ЦЕНТРОИДОВ. */
                    let mut box_hit = false;
                    let mut sphere_hit = false;
                    'scan: for a in &pr.world_parts {
                        for bb in &o.world_parts {
                            if !overlap(a.bx, bb.bx, pad) {
                                continue;
                            }
                            box_hit = true;
                            let dcent = ((a.ctr[0] - bb.ctr[0]).powi(2)
                                + (a.ctr[1] - bb.ctr[1]).powi(2)
                                + (a.ctr[2] - bb.ctr[2]).powi(2))
                            .sqrt();
                            let reach = a.rad_m + bb.rad_m + pad;
                            if reach <= 0.0 || dcent <= reach {
                                sphere_hit = true;
                                break 'scan;
                            }
                        }
                    }
                    if dev_pair[s][o.slot] == 0 {
                        if box_hit {
                            missed_me += 1;
                        }
                        if sphere_hit {
                            missed_sphere += 1;
                        }
                        /* Боксы частей ПЕРЕСЕКАЮТСЯ по-настоящему (без маржи), а
                         * пары нет: если это отсекла сфера вокруг ЦЕНТРОИДА —
                         * тела проходят друг сквозь друга. Считаем такую
                         * «настоящая дыра», отдельно от маржи. */
                        let mut real_pen = 0.0f32;
                        for a in &pr.world_parts {
                            for bb in &o.world_parts {
                                let mut pen = f32::MAX;
                                for k in 0..3 {
                                    let d = a.bx.1[k].min(bb.bx.1[k]) - a.bx.0[k].max(bb.bx.0[k]);
                                    pen = pen.min(d);
                                }
                                real_pen = real_pen.max(pen);
                            }
                        }
                        if real_pen > 0.0 {
                            c.dropped_real += 1;
                            if examples.len() < 60 && missing_desc.len() < 400 {
                                missing_desc.push_str(&format!(
                                    "{}:перекрытие {:.3} м{} ",
                                    o.slot,
                                    real_pen,
                                    if sphere_hit { "" } else { " (сфера режет)" }
                                ));
                            }
                            if !sphere_hit && std::env::var("VF_CASE").as_deref() == Ok("2") && !dumped {
                                dumped = true;
                                println!(
                                    "=== ПЕРЕКРЫТИЕ БЕЗ ПАРЫ: слоты {s} и {} · перекрытие {real_pen:.4} м ===",
                                    o.slot
                                );
                                println!(
                                    "  A: частей {} desc lo {:?} dims {:?}x{:?}x{:?} step {:.5} shift {:?} pos {:?}",
                                    np, d.0, d.0[3], d.1[0], d.1[1], d.2[0], d.3, pr.pos
                                );
                                println!(
                                    "  B: частей {} desc lo {:?} dims {:?}x{:?}x{:?} step {:.5} shift {:?} pos {:?}",
                                    o.parts.len(), descs[o.slot].0, descs[o.slot].0[3],
                                    descs[o.slot].1[0], descs[o.slot].1[1], descs[o.slot].2[0],
                                    descs[o.slot].3, o.pos
                                );
                                println!("  pad {pad:.4}");
                                for (k, a) in pr.world_parts.iter().enumerate() {
                                    let row = pr.parts.get(k).copied().unwrap_or_default();
                                    println!("    A{k}: бокс {:?}..{:?} ctr {:?} rad {:.4} (узлы rad {:.3})",
                                        a.bx.0, a.bx.1, a.ctr, a.rad_m, row.3);
                                }
                                for (k, a) in o.world_parts.iter().enumerate() {
                                    let row = o.parts.get(k).copied().unwrap_or_default();
                                    println!("    B{k}: бокс {:?}..{:?} ctr {:?} rad {:.4} (узлы rad {:.3})",
                                        a.bx.0, a.bx.1, a.ctr, a.rad_m, row.3);
                                }
                                std::process::exit(0);
                            }
                        }
                        if sphere_hit
                            && std::env::var("VF_CASE").as_deref() == Ok("1")
                            && !dumped
                        {
                            dumped = true;
                            println!("=== СЛУЧАЙ: слоты {s} и {} ===", o.slot);
                            println!(
                                "  A: id {} частей {} desc lo {:?} dims {:?}x{:?}x{:?} step {:.5} shift {:?} pos {:?} vel {:?}",
                                w.bodies[s].id, np, d.0, d.0[3], d.1[0], d.1[1], d.2[0], d.3, pr.pos, pr.vel
                            );
                            println!(
                                "  B: id {} частей {} desc lo {:?} dims {:?}x{:?}x{:?} step {:.5} shift {:?} pos {:?} vel {:?}",
                                w.bodies[o.slot].id, o.parts.len(), descs[o.slot].0, descs[o.slot].0[3],
                                descs[o.slot].1[0], descs[o.slot].1[1], descs[o.slot].2[0],
                                descs[o.slot].3, o.pos, o.vel
                            );
                            println!("  pad {pad:.4} · aabb A {:?} · aabb B {:?}", pr.aabb, o.aabb);
                            for (k, a) in pr.world_parts.iter().enumerate() {
                                let row = pr.parts.get(k).copied().unwrap_or_default();
                                println!(
                                    "    часть A{k}: бокс {:?} ctr {:?} rad {:.4} (в узлах rad {:.3}, ctr {:?})",
                                    a.bx, a.ctr, a.rad_m, row.3, row.2
                                );
                            }
                            for (k, a) in o.world_parts.iter().enumerate() {
                                let row = o.parts.get(k).copied().unwrap_or_default();
                                println!(
                                    "    часть B{k}: бокс {:?} ctr {:?} rad {:.4} (в узлах rad {:.3}, ctr {:?})",
                                    a.bx, a.ctr, a.rad_m, row.3, row.2
                                );
                            }
                            println!("  пары устройства с участием {s}:");
                            for (k, raw) in pairs.iter().enumerate() {
                                let a = (raw[0] >> 7) as usize;
                                let b2 = (raw[1] >> 7) as usize;
                                if a == s || b2 == s || a == o.slot || b2 == o.slot {
                                    println!(
                                        "    #{k}: ({}, часть {}) ↔ ({}, часть {})",
                                        a, raw[0] & 127, b2, raw[1] & 127
                                    );
                                }
                            }
                            println!("  всего пар {}, счётчик {pcnt:?}", pairs.len());
                            std::process::exit(0);
                        }
                        if (box_hit || sphere_hit) && missing_desc.len() < 150 {
                            missing_desc.push_str(&format!(
                                "{}(част {} / пар {}{}) ",
                                o.slot,
                                o.parts.len(),
                                per_slot_pairs[o.slot],
                                if sphere_hit {
                                    " · СФЕРА OK"
                                } else if box_hit {
                                    " · сфера режет"
                                } else {
                                    ""
                                }
                            ));
                        }
                    }
                }
            }

            /* ОРАКУЛ ПО ПОЛЯМ — критерий, который нельзя обмануть габаритами:
             * если в пересечении ЧАСТЕЙ есть узел, где ОБА поля в пределах
             * спекулятивной маржи (3 шага узла), `sdf_contact` обязан был
             * получить затравку, а значит паре быть. Здесь боксы сравниваются
             * как ОРИЕНТИРОВАННЫЕ (узел → мир → узел чужого поля), поэтому
             * диагональное пересечение габаритов за доказательство не идёт. */
            if field_oracle && pr.has_field {
                if let Some(fi) = w.bodies[s].sdf.as_ref() {
                    for o in pre.iter() {
                        if o.slot == s || !o.has_field || dev_pair[s][o.slot] > 0 {
                            continue;
                        }
                        if !overlap(pr.aabb, o.aabb, 0.0) {
                            continue;
                        }
                        let Some(fj) = w.bodies[o.slot].sdf.as_ref() else { continue };
                        let fi_ref = fi;
                        let marg = 3.0 * fi.step.min(fj.step);
                        let mut hit = false;
                        'fld: for (plo, phi, _c, _r) in pr.parts.iter() {
                            /* Прореживание: на крупной части хватает ~8³ узлов. */
                            let ext = [
                                (phi[0] - plo[0]).max(0.0),
                                (phi[1] - plo[1]).max(0.0),
                                (phi[2] - plo[2]).max(0.0),
                            ];
                            let stp = ((ext[0].max(ext[1]).max(ext[2])) as i32 / 8).max(1);
                            let mut z = plo[2];
                            while z <= phi[2] {
                                let mut y = plo[1];
                                while y <= phi[1] {
                                    let mut x = plo[0];
                                    while x <= phi[0] {
                                        if fi_ref.at([x as i32, y as i32, z as i32]) * fi_ref.step < marg {
                                            let w = quat_rot(
                                                pr.quat,
                                                [
                                                    d.3[0] + x * fi_ref.step,
                                                    d.3[1] + y * fi_ref.step,
                                                    d.3[2] + z * fi_ref.step,
                                                ],
                                            );
                                            let wp = [
                                                w[0] + pr.pos[0],
                                                w[1] + pr.pos[1],
                                                w[2] + pr.pos[2],
                                            ];
                                            let rel = [
                                                wp[0] - o.pos[0],
                                                wp[1] - o.pos[1],
                                                wp[2] - o.pos[2],
                                            ];
                                            let inv =
                                                quat_rot(inv_quat(o.quat), rel);
                                            let node = [
                                                (inv[0] - descs[o.slot].3[0]) / fj.step,
                                                (inv[1] - descs[o.slot].3[1]) / fj.step,
                                                (inv[2] - descs[o.slot].3[2]) / fj.step,
                                            ];
                                            /* Затравка считается только ВНУТРИ
                                             * пересечения частей — ровно как
                                             * сканирует `sdf_contact`. Иначе
                                             * «поле рядом» в вакууме габарита
                                             * осколка даёт ложное «обязана
                                             * быть пара». */
                                            let inside_o = o.parts.iter().any(|(plo, phi, _a, _b)| {
                                                (0..3).all(|k| node[k] >= plo[k] - 1.0 && node[k] <= phi[k] + 1.0)
                                            });
                                            if !inside_o {
                                                continue;
                                            }
                                            if fj.sample(node) * fj.step < marg {
                                                hit = true;
                                                break 'fld;
                                            }
                                        }
                                        x += stp as f32;
                                    }
                                    y += stp as f32;
                                }
                                z += stp as f32;
                            }
                        }
                        if hit {
                            c.must_pair += 1;
                            if examples.len() < 60 && missing_desc.len() < 400 {
                                missing_desc.push_str(&format!("{}:ПОЛЕ ЗОВЁТ ", o.slot));
                            }
                        }
                    }
                }
            }
            if !pr.has_field {
                c.no_field += 1;
            }
            if np == 0 {
                c.no_parts += 1;
            }
            if npairs == 0 {
                c.no_pairs += 1;
            }
            if ncont == 0 {
                c.no_contacts += 1;
            }
            if missed_me > 0 {
                c.missed += missed_me;
            }
            if missed_sphere > 0 {
                c.missed_sphere += missed_sphere;
            }
            if missed_me > 0 {
                if examples.len() < 40 {
                    examples.push(format!(
                        "  раскол {:2}: слот {:3} id {:4} · виден {} · спит {} · поле {} · частей {} · \
                         пар {} · контактов {} · ОБЯЗАНЫ быть пары с {}: {missing_desc}· parts_done {}",
                        round,
                        s,
                        b.id,
                        if visible { "да" } else { "НЕТ" },
                        if asleep { "да" } else { "нет" },
                        if pr.has_field { "есть" } else { "НЕТ" },
                        np,
                        npairs,
                        ncont,
                        missed_me,
                        b.parts_done
                    ));
                }
            }
            if outside > 0 {
                c.parts_outside += 1;
            }
            if visible {
                c.visible += 1;
            }
            if verbose {
                let a = pr.aabb;
                rows.push(format!(
                    "    слот {s:3} id {:4} · виден {:<3} · спит {:<3} · поле {:<3} частей {:2} \
                     (вне поля {}) · пар {npairs} · контактов {ncont} · пропущено {missed_me} · \
                     частей в мире {} · aabb [{:.2} {:.2} {:.2}]..[{:.2} {:.2} {:.2}]",
                    b.id,
                    if visible { "да" } else { "НЕТ" },
                    if asleep { "да" } else { "нет" },
                    if pr.has_field { "есть" } else { "НЕТ" },
                    np,
                    outside,
                    pr.world_parts.len(),
                    a.0[0],
                    a.0[1],
                    a.0[2],
                    a.1[0],
                    a.1[1],
                    a.1[2]
                ));
            }
        }
        if verbose {
            println!(
                "--- раскол {round}: живых {} · пар на устройстве {} (дроп б/п {} / {})",
                c.shards,
                pairs.len(),
                pcnt[1],
                pcnt[2]
            );
            for r in &rows {
                println!("{r}");
            }
        }
        println!(
            "раскол {:2}: живых {:3} · видно {:3} · без поля {:2} · без частей {:2} · \
             без пар {:3} · ПРОПУЩЕНО пар {:2} (сфера тоже пускала {:2}) · \
             ДЫР: боксы пересекаются без пары {:2} · ПОЛЕ ЗОВЁТ, а пары нет {:2} · \
             без контактов {:3} · части вне поля {:2} · пар {:4}",
            round,
            c.shards,
            c.visible,
            c.no_field,
            c.no_parts,
            c.no_pairs,
            c.missed,
            c.missed_sphere,
            c.dropped_real,
            c.must_pair,
            c.no_contacts,
            c.parts_outside,
            pairs.len()
        );
        total.shards += c.shards;
        total.visible += c.visible;
        total.no_field += c.no_field;
        total.no_parts += c.no_parts;
        total.no_pairs += c.no_pairs;
        total.no_contacts += c.no_contacts;
        total.missed += c.missed;
        total.missed_sphere += c.missed_sphere;
        total.dropped_real += c.dropped_real;
        total.must_pair += c.must_pair;
        total.parts_outside += c.parts_outside;
    }

    println!();
    if !examples.is_empty() {
        println!("ВЫПАЛИ ИЗ КОНТАКТОВ (оракул говорит «пара обязана быть», пар нет):");
        for e in &examples {
            println!("{e}");
        }
        println!();
    }
    println!(
        "ИТОГО за {splits} расколов: осколков-тактов {} · видно {} · без поля {} · без частей {} · \
         без пар {} · ПРОПУЩЕНО пар {} (сфера тоже пускала {}) · ДЫР (боксы пересекаются без пары) {} · \
         ПОЛЕ ЗОВЁТ, а пары нет {} · без контактов {} · частей вне поля {}",
        total.shards,
        total.visible,
        total.no_field,
        total.no_parts,
        total.no_pairs,
        total.missed,
        total.missed_sphere,
        total.dropped_real,
        total.must_pair,
        total.no_contacts,
        total.parts_outside
    );
}
