// ЧИСЛА ПО ПРОЛЁТАМ: шар в ТОНКИЙ/КРУПНЫЙ осколок и в плиту на 5/20/60/120/240 м/с.
//
// Вопрос, на который отвечает проба: «шар проходит сквозь осколок» — это
// (а) CCD не включается/не находит касание, (б) контакт создаётся, но
// импульс нулевой, (в) пары/контакта нет вообще (путь контактов).
//
// Отличие от probe_ccd_small: цель ставится в мировое начало, шар пускается
// ПРЯМО В ЦЕНТР ЗАНЯТОЙ ОБЛАСТИ осколка (а не в центр габарита поля — у скола
// поле покрывает пустоту родителя, и центр бокса может быть вне материала),
// и всё пишется с шагом 1/160 с, то есть ПО-ПОДШАГОВО.
//
//   VF_SPEEDS=5,20,60,120,240   список скоростей
//   VF_MODE=bullet|body|both    снаряд из пула или обычное тело той же формы
//   VF_TRACE=1                  печать каждого шага (1/160 с)
//   VF_DT=live                  1/20 с и 8 подшагов (как в живом мире) вместо
//                               1/160 с по одному
//
// Печатается на каждый шаг: x относительно цели, расстояние до её габарита,
// значение ПОЛЯ цели в центре шара (<0 — шар ВНУТРИ), был ли контакт с целью,
// глубина, Δv цели, события CCD.
use voxelforge_world::ccd::{quat_inv_rot, quat_rot};
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

const BALL_R: f32 = 0.14;

fn dbg() -> bool {
    std::env::var("VF_PAIRDBG").is_ok()
}

fn env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

/// Занятая область поля тела в мире: центр, полуразмеры, толщина по осям в узлах.
struct Solid {
    c: [f32; 3],
    h: [f32; 3],
    /// Толщина занятых узлов по каждой оси, в узлах (минимум — «толщина» скола).
    thick: [usize; 3],
    min_thick: usize,
    step: f32,
    dims: [usize; 3],
    nodes: usize,
    neg: usize,
    /// Центр габарита поля в мире (у скола он может быть вне материала).
    box_c: [f32; 3],
    box_h: [f32; 3],
    /// Точка ПРИЦЕЛИВАНИЯ — центр самой населённой колонки узлов вдоль x.
    /// Центр габарита занятых узлов у невыпуклого скола лежит в пустоте, и шар,
    /// пущенный туда, честно пролетает МИМО материала: это не туннелирование.
    aim: [f32; 3],
    /// Значение поля в точке прицеливания (обязано быть < 0 — она внутри).
    aim_f: f32,
    /// Границы материала вдоль x в этой колонке (мир).
    x_lo: f32,
    x_hi: f32,
}

fn solid(b: &LiveBody) -> Option<Solid> {
    let f = b.sdf.as_ref()?;
    let (nx, ny, nz) = (f.dims[0], f.dims[1], f.dims[2]);
    let q = [b.quat[0] as f32, b.quat[1] as f32, b.quat[2] as f32, b.quat[3] as f32];
    let pos = [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32];
    let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
    let (mut clo, mut chi) = ([f32::MAX; 3], [f32::MIN; 3]);
    let mut neg = 0usize;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if f.val[(z * ny + y) * nx + x] < 0.0 {
                    neg += 1;
                    let n = [f.lo[0] + x as i32, f.lo[1] + y as i32, f.lo[2] + z as i32];
                    for k in 0..3 {
                        lo[k] = lo[k].min(n[k]);
                        hi[k] = hi[k].max(n[k]);
                    }
                    let local = [
                        b.sdf_shift[0] + n[0] as f32 * f.step,
                        b.sdf_shift[1] + n[1] as f32 * f.step,
                        b.sdf_shift[2] + n[2] as f32 * f.step,
                    ];
                    let wp = quat_rot(q, local);
                    for k in 0..3 {
                        clo[k] = clo[k].min(wp[k]);
                        chi[k] = chi[k].max(wp[k]);
                    }
                }
            }
        }
    }
    if lo[0] > hi[0] {
        return None;
    }
    /* Колонка вдоль x с наибольшим числом занятых узлов — по ней и целимся:
     * центр габарита у невыпуклого скола бывает в пустоте. */
    use std::collections::HashMap;
    let mut col: HashMap<(i32, i32), (usize, f32, f32)> = HashMap::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if f.val[(z * ny + y) * nx + x] >= 0.0 {
                    continue;
                }
                let lx = b.sdf_shift[0] + (f.lo[0] + x as i32) as f32 * f.step;
                let lw = quat_rot(q, [lx, 0.0, 0.0]);
                let e = col.entry(((f.lo[1] + y as i32), (f.lo[2] + z as i32))).or_insert((0, f32::MAX, f32::MIN));
                e.0 += 1;
                e.1 = e.1.min(lw[0]);
                e.2 = e.2.max(lw[0]);
            }
        }
    }
    let mut best_col = ((0, 0), (0usize, 0.0f32, 0.0f32));
    for (k, v) in &col {
        if v.0 > best_col.1 .0 {
            best_col = (*k, *v);
        }
    }
    let ((cy, cz), (_, cmin, cmax)) = best_col;
    let aim = [
        0.5 * (cmin + cmax) + pos[0],
        b.sdf_shift[1] + cy as f32 * f.step + pos[1],
        b.sdf_shift[2] + cz as f32 * f.step + pos[2],
    ];
    let aim_f = field_at(b, aim).unwrap_or(f32::NAN);
    let mut c = [0.0f32; 3];
    let mut h = [0.0f32; 3];
    let mut thick = [0usize; 3];
    for k in 0..3 {
        c[k] = 0.5 * (clo[k] + chi[k]) + pos[k];
        h[k] = 0.5 * (chi[k] - clo[k]);
        thick[k] = (hi[k] - lo[k] + 1) as usize;
    }
    /* Габарит БЛОКА поля (для сверки: куда целились и где материал). */
    let bh = [
        (nx as f32 - 1.0) * f.step * 0.5,
        (ny as f32 - 1.0) * f.step * 0.5,
        (nz as f32 - 1.0) * f.step * 0.5,
    ];
    let bl = [
        b.sdf_shift[0] + (nx as f32 - 1.0) * f.step * 0.5,
        b.sdf_shift[1] + (ny as f32 - 1.0) * f.step * 0.5,
        b.sdf_shift[2] + (nz as f32 - 1.0) * f.step * 0.5,
    ];
    let bw = quat_rot(q, bl);
    Some(Solid {
        c,
        h,
        thick,
        min_thick: *thick.iter().min().unwrap(),
        step: f.step,
        dims: [nx, ny, nz],
        nodes: nx * ny * nz,
        neg,
        box_c: [bw[0] + pos[0], bw[1] + pos[1], bw[2] + pos[2]],
        box_h: bh,
        aim,
        aim_f,
        x_lo: cmin + pos[0],
        x_hi: cmax + pos[0],
    })
}

/// Значение поля цели (метры) в мировой точке; None — точка вне блока поля.
fn field_at(b: &LiveBody, w: [f32; 3]) -> Option<f32> {
    let f = b.sdf.as_ref()?;
    let q = [b.quat[0] as f32, b.quat[1] as f32, b.quat[2] as f32, b.quat[3] as f32];
    let p = quat_inv_rot(
        q,
        [w[0] - b.pos[0] as f32, w[1] - b.pos[1] as f32, w[2] - b.pos[2] as f32],
    );
    let n = [
        (p[0] - b.sdf_shift[0]) / f.step,
        (p[1] - b.sdf_shift[1]) / f.step,
        (p[2] - b.sdf_shift[2]) / f.step,
    ];
    for k in 0..3 {
        let lo = f.lo[k] as f32;
        let hi = (f.lo[k] + f.dims[k] as i32 - 1) as f32;
        if n[k] < lo || n[k] > hi {
            return None;
        }
    }
    Some(f.sample_m(n))
}

fn dist_box(p: [f32; 3], c: [f32; 3], h: [f32; 3]) -> f32 {
    let mut d = [0.0f32; 3];
    let mut any = false;
    for k in 0..3 {
        let v = (p[k] - c[k]).abs() - h[k];
        if v > 0.0 {
            d[k] = v;
            any = true;
        }
    }
    if any {
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    } else {
        0.0
    }
}

fn place(w: &mut Live, i: usize, pos: [f32; 3], vel: [f32; 3]) {
    w.bodies[i].pos = [pos[0] as f64, pos[1] as f64, pos[2] as f64];
    w.bodies[i].vel = [vel[0] as f64, vel[1] as f64, vel[2] as f64];
    w.bodies[i].quat = [1.0, 0.0, 0.0, 0.0];
    let m = &mut w.mirror[i];
    m.pos_r = [pos[0], pos[1], pos[2], m.pos_r[3]];
    m.prev_pos_r = [pos[0], pos[1], pos[2], m.prev_pos_r[3]];
    m.vel_m = [vel[0], vel[1], vel[2], m.vel_m[3]];
    m.quat = [1.0, 0.0, 0.0, 0.0];
    m.prev_quat = [1.0, 0.0, 0.0, 0.0];
    m.misc[1] = 0.0;
    m.anchor = [pos[0], pos[1], pos[2], 0.0];
    w.gpu.write_slots(&[(i, *m)]);
}

fn sync_mirror(w: &mut Live) {
    let snap = w.gpu.read_bodies();
    for (i, g) in snap.iter().enumerate() {
        if i < w.mirror.len() {
            w.mirror[i] = *g;
        }
    }
}

/// Плита дроблениями до третьего поколения (те же пути, что в живой игре).
fn build_shards(w: &mut Live) -> Vec<usize> {
    sync_mirror(w);
    let p = w.bodies[0].pos;
    w.split(0, [p[0] as f32 + 0.2, p[1] as f32 + 0.3, p[2] as f32], 9000.0, 6);
    sync_mirror(w);
    for _ in 0..3 {
        let mut big: Vec<usize> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Shard)
            .collect();
        big.sort_by_key(|&i| std::cmp::Reverse(w.bodies[i].tets.len()));
        for &bi in big.iter().take(3) {
            let p = w.bodies[bi].pos;
            w.split(bi, [p[0] as f32 + 0.05, p[1] as f32 + 0.05, p[2] as f32], 4000.0, 4);
            sync_mirror(w);
        }
    }
    (0..w.bodies.len()).filter(|&i| w.bodies[i].alive).collect()
}

struct Row {
    class: String,
    speed: f64,
    mode: String,
    outcome: String,
    hit_steps: usize,
    inside_steps: usize,
    inside_no_contact: usize,
    max_pen: f32,
    dv: f32,
    ccd: usize,
    min_gap: f32,
    x_end: f32,
    contacts_total: usize,
    pair_cnt: u32,
    pair_drop: u32,
    vx: f32,
    cracks: u32,
    split: i64,
}

#[allow(clippy::too_many_arguments)]
fn run(
    w: &mut Live,
    target: usize,
    class: &str,
    speed: f64,
    mode: &str,
    live_dt: bool,
    trace: bool,
    rows: &mut Vec<Row>,
) {
    let base = [0.0f32, 5.0, 0.0];
    place(w, target, base, [0.0; 3]);
    sync_mirror(w);
    let Some(s) = solid(&w.bodies[target]) else {
        println!("{class:20} · {speed:6.0} · поля нет вовсе");
        return;
    };
    /* Старт — в метре перед МАТЕРИАЛОМ в колонке прицеливания (не перед
       габаритом поля: у скола поле покрывает пустоту родителя). */
    let from = [s.x_lo - 1.0, s.aim[1], s.aim[2]];
    let target_v0 = w.gpu.read_bodies()[target].vel_m;
    let slot = if mode == "bullet" {
        if !w.shoot([from[0] as f64, from[1] as f64, from[2] as f64], [1.0, 0.0, 0.0], speed) {
            println!("{class:20} · {speed:6.0} · {mode}: снаряд не создан");
            return;
        }
        let slot = *w.bullets.back().unwrap();
        /* снаряд на 8 кг: та же масса, что у выстрела */
        slot
    } else {
        let tb = TetBody::ball([0.0, 0.0, 0.0], BALL_R, 0);
        let Some(slot) = w.spawn_tet(&tb, [from[0] as f64, from[1] as f64, from[2] as f64],
                                     [speed, 0.0, 0.0], Kind::Target) else {
            println!("{class:20} · {speed:6.0} · {mode}: тело не создано");
            return;
        };
        /* та же масса 8 кг, что у снаряда: иначе Δv несравнимы */
        let mut gb = w.gpu.read_bodies()[slot];
        gb.vel_m[3] = 1.0 / 8.0;
        gb.misc[2] = 1.0 / 8.0;
        w.gpu.write_slots(&[(slot, gb)]);
        w.bodies[slot].mass = 8.0;
        slot
    };
    w.gpu.wait_idle();

    /* Шаг: по подшагам (1/160) или как живой мир (1/20 и 8 подшагов). */
    let sub_env: u32 = std::env::var("VF_SUBSTEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(voxelforge_world::live::DEFAULT_SUBSTEPS);
    let hz = env_f64("VF_HZ", 20.0).max(1.0);
    let (dt, substeps) = if live_dt { (1.0 / hz as f32, sub_env.max(1)) } else { (1.0 / 160.0, 1u32) };
    let fract = std::env::var("VF_FRACT").is_ok();
    if fract {
        w.set_fracture(true);
    }
    let cracks0 = w.cracks;
    let alive0 = w.bodies.iter().filter(|b| b.alive).count();
    let travel = (s.x_hi + 1.0) - from[0] as f32;
    let nsteps = (((travel / (speed as f32 * dt)) as usize) + 6).max(8);

    let mut r = Row {
        class: class.to_string(),
        speed,
        mode: mode.to_string(),
        outcome: String::new(),
        hit_steps: 0,
        inside_steps: 0,
        inside_no_contact: 0,
        max_pen: 0.0,
        dv: 0.0,
        ccd: 0,
        min_gap: f32::MAX,
        x_end: 0.0,
        contacts_total: 0,
        pair_cnt: 0,
        pair_drop: 0,
        vx: speed as f32,
        cracks: 0,
        split: 0,
    };
    let mut first_hit: Option<usize> = None;
    for step in 0..nsteps {
        w.step(dt, substeps, 12);
        w.gpu.wait_idle();
        let snap = w.gpu.read_bodies();
        let cs = w.gpu.read_contacts();
        let ev = w.gpu.read_impact_events();
        let pc = w.gpu.read_sdf_paircnt();
        r.pair_cnt = pc[0];
        r.pair_drop = pc[1];
        if !snap[slot].pos_r[0].is_finite() {
            r.outcome = "NaN".into();
            break;
        }
        let p = [snap[slot].pos_r[0], snap[slot].pos_r[1], snap[slot].pos_r[2]];
        let gap = dist_box(p, s.c, s.h) - BALL_R;
        r.min_gap = r.min_gap.min(gap);
        let fv = field_at(&w.bodies[target], p);
        let inside = fv.map(|v| v < 0.0).unwrap_or(false);
        if inside {
            r.inside_steps += 1;
        }
        let list = cs.get(slot).cloned().unwrap_or_default();
        r.contacts_total = r.contacts_total.max(list.len());
        let mine: Vec<_> = list.iter().filter(|c| c.other == target as i32).collect();
        let pen = mine.iter().map(|c| c.pen).fold(0.0f32, f32::max);
        if !mine.is_empty() {
            r.hit_steps += 1;
            r.max_pen = r.max_pen.max(pen);
            if first_hit.is_none() {
                first_hit = Some(step);
            }
        } else if inside {
            r.inside_no_contact += 1;
        }
        /* CCD: у события CCD в ev0.w лежит доля шага (у обычного удара 0). */
        let ccd_now = ev.iter().filter(|e| e[3] > 0.0).count();
        r.ccd += ccd_now;
        let tv = snap[target].vel_m;
        r.dv = r.dv.max(
            ((tv[0] - target_v0[0]).powi(2)
                + (tv[1] - target_v0[1]).powi(2)
                + (tv[2] - target_v0[2]).powi(2))
            .sqrt(),
        );
        r.x_end = p[0] - s.aim[0];
        r.vx = snap[slot].vel_m[0];
        if dbg() && (inside || step <= 2 || !mine.is_empty()) {
            let ds = w.gpu.read_sdf_descs(64);
            for k in [slot, target] {
                if let Some(d) = ds.get(k) {
                    println!(
                        "      desc[{k}] lo={:?} dims=({},{},{}) step={:.4} shift={:?}",
                        [d.0[0], d.0[1], d.0[2]], d.0[3], d.1[0], d.1[1], d.2[0],
                        [d.3[0], d.3[1], d.3[2]]
                    );
                }
            }
            let pairs = w.gpu.read_sdf_pairs();
            let pl: Vec<String> = pairs
                .iter()
                .map(|p| format!("({},{})", p[0] & 0x3FF, p[1] & 0x3FF))
                .take(8)
                .collect();
            let pcnts = w.gpu.read_parts(64);
            println!(
                "      пар {} {:?} · частей [шар {} / цель {}]",
                pairs.len(),
                pl,
                pcnts.get(slot).map(|v| v.0).unwrap_or(0),
                pcnts.get(target).map(|v| v.0).unwrap_or(0)
            );
            println!("      событий всего {}", ev.len());
            for e in ev.iter().take(4) {
                println!(
                    "      событие: энергия {:.2} Дж · тела {} и {} · t={:.4} · нормаль {:?} · глубина {:.4}",
                    e[0], e[1], e[2], e[3], [e[4], e[5], e[6]], e[7]
                );
            }
        }
        if trace {
            println!(
                "    {step:3} t={:6.1}мс x_rel={:7.3} зазор={:7.3} f={:>8} внутри={} конт={}{} pen={:.4} Δv={:.3} ccd={} пар={} дроп={}",
                step as f32 * dt * 1e3,
                p[0] - s.aim[0],
                gap,
                fv.map(|v| format!("{v:.4}")).unwrap_or_else(|| "вне".into()),
                if inside { 1 } else { 0 },
                mine.len(),
                if mine.is_empty() { "" } else { "*" },
                pen,
                r.dv,
                ccd_now,
                pc[0],
                pc[1]
            );
        }
        /* шар ушёл за материал на полметра — дальше нечего мерить */
        if p[0] - s.x_hi > 0.5 {
            break;
        }
    }
    let alive = w.bodies[slot].alive;
    /* Раскол решается по событиям ПРОШЛОГО такта (live.rs:1228 читает кольцо в
     * начале такта), поэтому удару нужно ещё 1–3 такта, чтобы стать трещиной:
     * без этого «удар есть, трещин 0» — артефакт замера, а не физики. */
    if fract {
        for _ in 0..3 {
            w.step(dt, substeps, 12);
            w.gpu.wait_idle();
        }
    }
    /* «Столкнулся» — это НЕ только контакт в списке: CCD ставит тело в позу
     * касания без записи в список, поэтому признак удара — импульс (Δv цели или
     * потеря скорости шара) либо событие CCD. Иначе CCD-удар читается как
     * «пролетел» ровно потому, что списка контактов у него нет. */
    let touched = r.hit_steps > 0 || r.ccd > 0 || r.dv > 0.05 * speed as f32
        || (r.vx - speed as f32).abs() > 0.05 * speed as f32;
    r.outcome = if r.outcome == "NaN" {
        "NaN".into()
    } else if !alive {
        "исчез".into()
    } else if touched {
        "столкнулся".into()
    } else if r.x_end > 0.0 {
        "ПРОЛЕТЕЛ".into()
    } else {
        "не дошёл".into()
    };
    r.cracks = (w.cracks - cracks0) as u32;
    r.split = w.bodies.iter().filter(|b| b.alive).count() as i64 - alive0 as i64;
    println!(
        "{:20} · {:6.0} · {:6} · {:12} · касаний {:3} · внутри {:3} (без конт. {:3}) · pen {:.4} · Δv {:6.2} · ccd {:3} · vx {:7.2} · x {:7.3} · трещин {} тел {:+}",
        class, speed, mode, r.outcome, r.hit_steps, r.inside_steps, r.inside_no_contact,
        r.max_pen, r.dv, r.ccd, r.vx, r.x_end, r.cracks, r.split
    );
    if let Some(k) = first_hit {
        if !trace {
            let _ = k;
        }
    }
    rows.push(r);
    /* убрать шар из мира */
    if mode == "bullet" {
        w.bullets.retain(|&s| s != slot);
    }
    w.despawn_manual(slot);
}

/// Пересобрать сцену с осколками и вернуть слот цели нужного размера
/// (0 — самый мелкий по материалу, 1 — средний, 2 — самый крупный).
fn scene(w: &mut Live, ci: usize) -> Option<usize> {
    w.reset();
    w.set_fracture(false);
    w.params.gravity = 0.0;
    w.gpu.params.gravity = 0.0;
    let slots = build_shards(w);
    let mut sized: Vec<(usize, f32)> = slots
        .iter()
        .filter_map(|&i| solid(&w.bodies[i]).map(|s| (i, s.h[0].max(s.h[1]).max(s.h[2]))))
        .collect();
    sized.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    if sized.len() < 3 {
        println!("осколков мало: {}", sized.len());
        return None;
    }
    let ti = match ci {
        0 => sized[0].0,
        1 => sized[sized.len() / 2].0,
        _ => sized[sized.len() - 1].0,
    };
    for &i in &slots {
        if i != ti {
            w.despawn_manual(i);
        }
    }
    w.gpu.wait_idle();
    /* Свежий осколок защищён от раскола 30 тактов (`crack_after`, live.rs:2659):
     * без этого «прогрева» удар в только что собранный осколок энергию считает,
     * а трещины не даёт — и это легко принять за «энергия не доходит». */
    if std::env::var("VF_FRACT").is_ok() {
        for _ in 0..36 {
            w.step(1.0 / 20.0, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
            w.gpu.wait_idle();
        }
    }
    Some(ti)
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let speeds: Vec<f64> = std::env::var("VF_SPEEDS")
        .unwrap_or_else(|_| "5,20,60,120,240".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let live_dt = std::env::var("VF_DT").as_deref() == Ok("live");

    let trace = std::env::var("VF_TRACE").is_ok();
    let mode_env = std::env::var("VF_MODE").unwrap_or_else(|_| "both".into());
    let modes: Vec<&str> = match mode_env.as_str() {
        "bullet" => vec!["bullet"],
        "body" => vec!["body"],
        _ => vec!["bullet", "body"],
    };
    let _ = env_f64("VF_GAP", 1.0);

    println!(
        "режим контактов {} · шаг {} · гравитация ВЫКЛ · скорости {:?}",
        std::env::var("VF_COLLIDE").unwrap_or_else(|_| "по умолчанию".into()),
        if live_dt { "1/20 с × 8 подшагов (живой)" } else { "1/160 с по одному (подшагово)" },
        speeds
    );

    {
        /* Владелец пары в ccd.comp — тело с МЕНЬШИМ числом узлов поля
         * (ccd.comp:313, `nj < ni → continue`). Печатаем обе стороны, чтобы
         * было видно, КОМУ достаётся пара в каждом случае. */
        let bf = TetBody::ball([0.0, 0.0, 0.0], BALL_R, 0);
        let f = bf.sdf();
        println!(
            "поле шара {}×{}×{} ({} узлов) — пара достаётся телу с меньшим полем",
            f.dims[0], f.dims[1], f.dims[2], f.dims[0] * f.dims[1] * f.dims[2]
        );
    }

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.params.gravity = 0.0;
    w.gpu.params.gravity = 0.0;
    let fract = std::env::var("VF_FRACT").is_ok();
    println!("\n== шар против осколков ==");
    let mut rows: Vec<Row> = Vec::new();
    let classes = ["осколок мелкий", "осколок средний", "осколок крупный"];
    for (ci, class) in classes.iter().enumerate() {
        /* Сцена на каждый размер — СВОЯ: «спрятать» тело записью в буфер тел
         * нельзя (CPU считает его мёртвым, и первая же полная заливка таблицы
         * полей гасит его дескриптор — тогда контактов нет вообще, что легко
         * принять за баг физики). Убираем честно через `despawn_manual`.
         * С включённым расколом сцена пересобирается и на каждую скорость:
         * иначе цель после первого удара — уже ДРУГОЕ тело (её осколок). */
        let mut ti = match scene(&mut w, ci) {
            Some(v) => v,
            None => return,
        };
        let s = solid(&w.bodies[ti]).unwrap();
        println!(
            "-- {class}: слот {ti} · тетов {} · поле {}×{}×{} шаг {:.2} мм · узлов {} · внутри {} · толщина {}×{}×{} узлов ({:.3}×{:.3}×{:.3} м) · материал {:.3}×{:.3}×{:.3} м · прицел f={:.4} м, материал по x {:.3}..{:.3}",
            w.bodies[ti].tets.len(),
            s.dims[0], s.dims[1], s.dims[2], s.step * 1e3, s.nodes, s.neg,
            s.thick[0], s.thick[1], s.thick[2],
            s.thick[0] as f32 * s.step, s.thick[1] as f32 * s.step, s.thick[2] as f32 * s.step,
            2.0 * s.h[0], 2.0 * s.h[1], 2.0 * s.h[2],
            s.aim_f, s.x_lo, s.x_hi
        );
        for &speed in &speeds {
            if fract {
                ti = match scene(&mut w, ci) {
                    Some(v) => v,
                    None => return,
                };
            }
            for m in &modes {
                run(&mut w, ti, class, speed, m, live_dt, trace, &mut rows);
            }
        }
    }

    /* Плита: та же форма шара против ТОЛСТОЙ цели. */
    println!("\n== шар против ЦЕЛОЙ ПЛИТЫ (толстая цель) ==");
    w.reset();
    w.set_fracture(false);
    w.params.gravity = 0.0;
    w.gpu.params.gravity = 0.0;
    for _ in 0..3 {
        w.step(1.0 / 20.0, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
        w.gpu.wait_idle();
    }
    let s = solid(&w.bodies[0]).unwrap();
    println!(
        "\n-- плита: слот 0 · тетов {} · поле {}×{}×{} шаг {:.2} мм · узлов {} · внутри {} · толщина {}×{}×{} узлов ({:.3}×{:.3}×{:.3} м)",
        w.bodies[0].tets.len(),
        s.dims[0], s.dims[1], s.dims[2], s.step * 1e3, s.nodes, s.neg,
        s.thick[0], s.thick[1], s.thick[2],
        s.thick[0] as f32 * s.step, s.thick[1] as f32 * s.step, s.thick[2] as f32 * s.step
    );
    for &speed in &speeds {
        if fract {
            /* Плита тоже пересобирается: с расколом после первого удара это уже
             * её осколки, а не плита. */
            w.reset();
            w.set_fracture(false);
            w.params.gravity = 0.0;
            w.gpu.params.gravity = 0.0;
            for _ in 0..3 {
                w.step(1.0 / 20.0, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
                w.gpu.wait_idle();
            }
        }
        for m in &modes {
            run(&mut w, 0, "плита", speed, m, live_dt, trace, &mut rows);
        }
    }

    println!("\n== СВОДКА ==");
    println!(
        "{:20} {:>6} {:>7} {:>12} {:>8} {:>7} {:>9} {:>8} {:>6} {:>8} {:>8}",
        "цель", "м/с", "режим", "исход", "касаний", "внутри", "без конт.", "Δv", "ccd", "vx_шар", "pen"
    );
    for r in &rows {
        println!(
            "{:20} {:>6.0} {:>7} {:>12} {:>8} {:>7} {:>9} {:>8.2} {:>6} {:>8.2} {:>8.4}",
            r.class, r.speed, r.mode, r.outcome, r.hit_steps, r.inside_steps,
            r.inside_no_contact, r.dv, r.ccd, r.vx, r.max_pen
        );
    }
}
