// ГЛУБОКОЕ ПЕРЕКРЫТИЕ ПАРЫ: сколько тактов пара выходит и откуда она туда попала.
//
//   VF_MODE=place probe_deep_pair   — острый осколок заспавнен внутри круглого
//                                     тела с перекрытием VF_OVERLAP=0.02,0.05,0.10
//   VF_MODE=fly probe_deep_pair     — осколок влетает в круглое тело на
//                                     VF_SPEEDS=5,10,26 м/с
//   VF_MODE=why probe_deep_pair     — живая сцена: куб, выстрел 26 м/с с
//                                     расколом; поиск ПЕРВОГО такта, на котором
//                                     какая-то пара оказалась глубоко внутри, с
//                                     историей контактов этой пары до прыжка
//
// МЕРЫ (все по полям, метры):
//   * depth  — самый глубокий узел ПОВЕРХНОСТИ A внутри B: max(-fB(x)) по узлам
//     поля A с fA < 0. Это «насколько A сидит в B», не ограничено толщиной A
//     (узел внутри A, но у B мерится его собственное поле).
//   * inside — доля узлов A, оказавшихся внутри B (1.0 = A целиком в B).
//   * contacts — число записей пары в списке контактов (оба направления).
//   * pen_spot — максимальная глубина пятна из ЭТОГО ЖЕ списка (то, что видит
//     депенетрация), чтобы отличить «пятно не найдено» от «найдено, но мелко».
//
// Окружение:
//   VF_OVERLAP / VF_SPEEDS — сцены (списки через запятую)
//   VF_TICKS=40            — тактов на сцену
//   VF_SUB=2 VF_IT=120     — подшаги и итерации (дефолт живой игры)
//   VF_NO_SLEEP=1          — без сна (сон прячет дефекты)
//   VF_G0=1                — гравитация 0: чистая депенетрация без падения
//   VF_POSE_LOG=/path      — обычный лог поз (его читает scripts/pose-anomaly.py)
//   VF_WHY_DEPTH=0.02      — порог «глубоко» для why
use std::collections::HashMap;
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn sub() -> u32 {
    std::env::var("VF_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(2)
}
fn it() -> u32 {
    std::env::var("VF_IT").ok().and_then(|v| v.parse().ok()).unwrap_or(120)
}
fn ticks() -> usize {
    std::env::var("VF_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(40)
}

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Глубина A внутри B по узлам поля A и доля узлов A внутри B.
fn deep_pen(w: &Live, a: usize, b: usize) -> (f32, f32) {
    let (ba, bb) = (&w.bodies[a], &w.bodies[b]);
    let (Some(fa), Some(fb)) = (ba.sdf.as_ref(), bb.sdf.as_ref()) else {
        return (0.0, 0.0);
    };
    let (nx, ny) = (fa.dims[0], fa.dims[1]);
    let mut worst = 0.0f32;
    let mut inside = 0usize;
    let mut solid = 0usize;
    for z in 0..fa.dims[2] {
        for y in 0..ny {
            for x in 0..nx {
                let v = fa.val[(z * ny + y) * nx + x];
                if v >= 0.0 {
                    continue;
                }
                solid += 1;
                let p = [
                    ((fa.lo[0] + x as i32) as f32 * fa.step + ba.sdf_shift[0]) as f64,
                    ((fa.lo[1] + y as i32) as f32 * fa.step + ba.sdf_shift[1]) as f64,
                    ((fa.lo[2] + z as i32) as f32 * fa.step + ba.sdf_shift[2]) as f64,
                ];
                /* система тела A -> мир */
                let rw = rot_inv([ba.quat[0], -ba.quat[1], -ba.quat[2], -ba.quat[3]], p);
                let pw = [rw[0] + ba.pos[0], rw[1] + ba.pos[1], rw[2] + ba.pos[2]];
                /* мир -> система B */
                let d = [pw[0] - bb.pos[0], pw[1] - bb.pos[1], pw[2] - bb.pos[2]];
                let q = rot_inv(bb.quat, d);
                let n = [
                    (q[0] as f32 - bb.sdf_shift[0]) / fb.step,
                    (q[1] as f32 - bb.sdf_shift[1]) / fb.step,
                    (q[2] as f32 - bb.sdf_shift[2]) / fb.step,
                ];
                if (0..3).any(|k| {
                    n[k] < fb.lo[k] as f32 - 0.5
                        || n[k] > (fb.lo[k] + fb.dims[k] as i32 - 1) as f32 + 0.5
                }) {
                    continue;
                }
                let fbv = fb.sample(n) * fb.step;
                if fbv < 0.0 {
                    inside += 1;
                    worst = worst.max(-fbv);
                }
            }
        }
    }
    let frac = if solid > 0 { inside as f32 / solid as f32 } else { 0.0 };
    (worst, frac)
}

/// Контакты пары: (сколько записей, максимальная глубина пятна, макс. |n|).
fn pair_contacts(w: &mut Live, a: usize, b: usize) -> (usize, f32, f32) {
    w.gpu.wait_idle();
    let cons = w.gpu.read_contacts();
    let mut n = 0usize;
    let mut pen = 0.0f32;
    let mut nn = 0.0f32;
    for (i, j) in [(a, b), (b, a)] {
        if let Some(list) = cons.get(i) {
            for c in list {
                if c.other as usize == j {
                    n += 1;
                    pen = pen.max(c.pen.max(c.pen_pt));
                    nn = nn.max((c.n[0] * c.n[0] + c.n[1] * c.n[1] + c.n[2] * c.n[2]).sqrt());
                }
            }
        }
    }
    (n, pen, nn)
}

/// Энергия ½m|v|² + ½I|ω|² по снимку устройства (масса и момент — из него же).
fn energy_of(w: &mut Live, i: usize) -> f64 {
    w.gpu.wait_idle();
    let snap = w.gpu.read_bodies();
    let Some(g) = snap.get(i) else { return 0.0 };
    let im = g.vel_m[3] as f64;
    let ii = g.ang_i[3] as f64;
    let v = norm3([g.vel_m[0] as f64, g.vel_m[1] as f64, g.vel_m[2] as f64]);
    let om = norm3([g.ang_i[0] as f64, g.ang_i[1] as f64, g.ang_i[2] as f64]);
    let e = if im > 0.0 { 0.5 * v * v / im } else { 0.0 };
    let r = if ii > 0.0 { 0.5 * om * om / ii } else { 0.0 };
    e + r
}

/// Толщина тела: минимальный полуразмер габарита тетов (м).
fn thickness(b: &LiveBody) -> f32 {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for t in &b.tets {
        for v in &t.v {
            let s = voxelforge_world::tet::node_step(t.level);
            let p = [v.0 as f32 * s, v.1 as f32 * s, v.2 as f32 * s];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    (0..3).map(|k| (hi[k] - lo[k]) * 0.5).fold(f32::MAX, f32::min)
}

/// Самый вытянутый (max/min габарита) осколок плиты: «острый» осколок игры.
/// Ограничения — чтобы осколок ВЛЕЗ в круглое тело сцены, а не был плитой:
/// максимальный габарит ≤ 0.40 м, толщина 1.5–9 см.
fn sharp_shard() -> TetBody {
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let pts = plate.shatter_pts(24, 0x51A3_7EED, [0.12, 0.06, -0.04]);
    let shards = plate.shatter_fields(&pts);
    let mut best: Option<(f32, usize, [f32; 3])> = None;
    for (i, s) in shards.iter().enumerate() {
        if s.tets.is_empty() {
            continue;
        }
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for t in &s.tets {
            for v in &t.v {
                let st = voxelforge_world::tet::node_step(t.level);
                let p = [v.0 as f32 * st, v.1 as f32 * st, v.2 as f32 * st];
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let d: Vec<f32> = (0..3).map(|k| hi[k] - lo[k]).collect();
        let mn = d.iter().cloned().fold(f32::MAX, f32::min);
        let mx = d.iter().cloned().fold(0.0, f32::max);
        let ar = mx / mn;
        if std::env::var("VF_SHARD_DUMP").is_ok() {
            eprintln!("  осколок {i}: тетов {} · габарит [{:.2},{:.2},{:.2}] · отнош {:.1}", s.tets.len(), d[0], d[1], d[2], ar);
        }
        if mn >= 0.02 && mn <= 0.16 && mx <= 1.0 && mx > 0.5 {
            if best.map(|(b, ..)| ar > b).unwrap_or(true) {
                best = Some((ar, i, [d[0], d[1], d[2]]));
            }
        }
    }
    let (ar, i, d) = best.expect("раскол не дал вытянутого осколка нужного размера");
    eprintln!(
        "[проба] острый осколок #{i}: тетов {} · габарит [{:.2}, {:.2}, {:.2}] · вытянутость {:.1}",
        shards[i].tets.len(),
        d[0],
        d[1],
        d[2],
        ar
    );
    shards.into_iter().nth(i).unwrap()
}

fn world(sh: &std::path::Path) -> Live {
    let mut w = Live::new(sh);
    if std::env::var("VF_NO_SLEEP").is_ok() {
        w.set_sleep(false);
    }
    /* В сценах пары раскол выключен: мерим ВЫТАЛКИВАНИЕ, а не дробление. */
    w.set_fracture(false);
    if std::env::var("VF_G0").is_ok() {
        /* ДВЕ копии параметров: CPU-зеркало и та, что уходит в push. */
        w.params.gravity = 0.0;
        w.gpu.params.gravity = 0.0;
    }
    w
}

/// Пара «круглое тело + острый осколок». Возвращает (слот круга, слот осколка).
fn spawn_pair(w: &mut Live, overlap: f64, y: f64) -> Option<(usize, usize)> {
    let r = 0.5f64;
    let ball = TetBody::ball([0.0, 0.0, 0.0], r as f32, 0);
    if std::env::var("VF_DBG").is_ok() {
        let f = ball.sdf();
        println!(
            "  [dbg] TetBody::ball(0.5): тетов {} · объём {:.4} м³ · поле {:?} шаг {:.4} · границы {:?}",
            ball.tets.len(),
            ball.volume(),
            f.dims,
            f.step,
            ball.bounds()
        );
    }
    let round = w.spawn_tet(&ball, [0.0, y, 0.0], [0.0, 0.0, 0.0], Kind::Target)?;
    let shard = sharp_shard();
    /* Осколок ставим слева так, чтобы его БЛИЖАЙШАЯ К ЦЕНТРУ поверхность была
     * внутри круга на `overlap` (это и есть глубина перекрытия по полям). */
    let hx = {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for t in &shard.tets {
            for v in &t.v {
                let st = voxelforge_world::tet::node_step(t.level);
                lo = lo.min(v.0 as f32 * st);
                hi = hi.max(v.0 as f32 * st);
            }
        }
        0.5 * (hi - lo)
    } as f64;
    let x = -(r + hx) + overlap;
    let s = w.spawn_tet(&shard, [x, y, 0.0], [0.0, 0.0, 0.0], Kind::Shard)?;
    Some((round, s))
}

fn run_place(sh: &std::path::Path, items: &[f64]) {
    let y = 2.0;
    for &ov in items {
        let mut w = world(sh);
        let Some((round, shard)) = spawn_pair(&mut w, ov, y) else {
            println!("[place {:.0} см] спавн отклонён", ov * 100.0);
            continue;
        };
        w.refresh_poses();
        let (d0, f0) = deep_pen(&w, shard, round);
        println!(
            "\n=== place {:.0} см · слоты круг {round} осколок {shard} · толщина осколка {:.1} см · \
             сразу: глубина {:.1} мм · внутри {:.0} %",
            ov * 100.0,
            thickness(&w.bodies[shard]) * 100.0,
            d0 * 1000.0,
            f0 * 100.0
        );
        println!(
            "  {:>4} {:>9} {:>7} {:>9} {:>8} {:>9} {:>8} {:>9} {:>8}",
            "такт", "глубина", "конт", "пятно", "|dp|ос", "v·dt", "|dp|кр", "v·dt", "E"
        );
        let dt = 1.0f32 / 20.0;
        let mut prev: Option<([f64; 3], [f64; 3])> = Some((w.bodies[round].pos, w.bodies[shard].pos));
        let mut out_tick: Option<(usize, f32)> = None;
        let mut min_tick: Option<(usize, f32)> = None;
        let mut e_prev = 0.0f64;
        let mut e_grow = 0.0f64;
        for t in 0..ticks() {
            w.step(dt, sub(), it());
            w.gpu.wait_idle();
            w.refresh_poses();
            let (d, frac) = deep_pen(&w, shard, round);
            let (n, pen, _) = pair_contacts(&mut w, round, shard);
            if std::env::var("VF_DBG").is_ok() {
                w.gpu.wait_idle();
                let cons = w.gpu.read_contacts();
                for (i, j, tag) in [(round, shard, "круг"), (shard, round, "оск")] {
                    if let Some(list) = cons.get(i) {
                        for c in list.iter().filter(|c| c.other as usize == j) {
                            println!(
                                "    [dbg] {tag} n=({:+.2},{:+.2},{:+.2}) pen={:.1}мм pt={:.1}мм",
                                c.n[0], c.n[1], c.n[2], c.pen * 1000.0, c.pen_pt * 1000.0
                            );
                        }
                    }
                }
            }
            let (pp, sp) = prev.unwrap();
            let dpr = norm3([
                w.bodies[round].pos[0] - pp[0],
                w.bodies[round].pos[1] - pp[1],
                w.bodies[round].pos[2] - pp[2],
            ]);
            let dps = norm3([
                w.bodies[shard].pos[0] - sp[0],
                w.bodies[shard].pos[1] - sp[1],
                w.bodies[shard].pos[2] - sp[2],
            ]);
            let vr = norm3(w.bodies[round].vel);
            let vs = norm3(w.bodies[shard].vel);
            let e = energy_of(&mut w, round) + energy_of(&mut w, shard);
            if out_tick.is_none() && d < 0.005 {
                out_tick = Some((t + 1, d));
            }
            if min_tick.is_none() && frac < 0.5 {
                min_tick = Some((t + 1, d));
            }
            if t < 14 || t + 1 == ticks() {
                println!(
                    "  {:>4} {:>7.1}мм {:>7} {:>7.1}мм {:>8.1} {:>9.1} {:>8.1} {:>9.1} {:>8.2}{}",
                    t + 1,
                    d * 1000.0,
                    n,
                    pen * 1000.0,
                    dps * 1000.0,
                    vs * dt as f64 * 1000.0,
                    dpr * 1000.0,
                    vr * dt as f64 * 1000.0,
                    e,
                    if out_tick.is_some() && out_tick.unwrap().0 == t + 1 { "  <= выход" } else { "" }
                );
            }
            if e_prev > 0.0 && e > e_prev * 1.02 + 1e-3 {
                e_grow = e_grow.max(e / e_prev);
            }
            e_prev = e;
            prev = Some((w.bodies[round].pos, w.bodies[shard].pos));
        }
        println!(
            "  ИТОГ {:.0} см: выход (<5 мм) на такте {:?}; «наполовину вышел» {:?}; рост E x{:.2}",
            ov * 100.0, out_tick, min_tick, e_grow
        );
    }
}

fn run_fly(sh: &std::path::Path, speeds: &[f64]) {
    let y = 2.0;
    for &v in speeds {
        let mut w = world(sh);
        let ball = TetBody::ball([0.0, 0.0, 0.0], 0.5, 0);
        let Some(round) = w.spawn_tet(&ball, [0.0, y, 0.0], [0.0, 0.0, 0.0], Kind::Target) else {
            continue;
        };
        let shard = sharp_shard();
        let Some(shd) = w.spawn_tet(&shard, [-1.3, y, 0.0], [v, 0.0, 0.0], Kind::Shard) else {
            continue;
        };
        println!(
            "\n=== fly {v:.0} м/с · слоты круг {round} осколок {shd} · толщина {:.1} см",
            thickness(&w.bodies[shd]) * 100.0
        );
        {
            let b = &w.bodies[round];
            println!(
                "  круг: m={:.2} кг · тетов {} · поле {:?} · полуразмер {:?}",
                b.mass,
                b.tets.len(),
                b.sdf.as_ref().map(|f| (f.dims, f.step, b.sdf_shift)),
                b.radius
            );
        }
        println!(
            "  {:>4} {:>9} {:>7} {:>9} {:>9} {:>8} {:>9}",
            "такт", "глубина", "конт", "пятно", "|v|ос", "x ос", "E"
        );
        let dt = 1.0f32 / 20.0;
        let mut out_tick = None;
        let mut maxd = 0.0f32;
        for t in 0..ticks() {
            w.step(dt, sub(), it());
            w.gpu.wait_idle();
            w.refresh_poses();
            let (d, _) = deep_pen(&w, shd, round);
            let (n, pen, _) = pair_contacts(&mut w, round, shd);
            let vs = norm3(w.bodies[shd].vel);
            let e = energy_of(&mut w, round) + energy_of(&mut w, shd);
            if std::env::var("VF_DBG").is_ok() {
                println!(
                    "    [dbg] шар pos=({:+.3},{:+.3}) v=({:+.2},{:+.2}) · оск pos=({:+.3},{:+.3}) v=({:+.2},{:+.2}) m={:.2} тет={}",
                    w.bodies[round].pos[0], w.bodies[round].pos[1],
                    w.bodies[round].vel[0], w.bodies[round].vel[1],
                    w.bodies[shd].pos[0], w.bodies[shd].pos[1],
                    w.bodies[shd].vel[0], w.bodies[shd].vel[1],
                    w.bodies[shd].mass, w.bodies[shd].tets.len()
                );
            }
            maxd = maxd.max(d);
            if d > 0.005 && out_tick.is_none() {
                out_tick = Some(t + 1);
            }
            if t < 20 || d > 0.005 || t + 1 == ticks() {
                println!(
                    "  {:>4} {:>7.1}мм {:>7} {:>7.1}мм {:>9.2} {:>8.2} {:>9.2}",
                    t + 1,
                    d * 1000.0,
                    n,
                    pen * 1000.0,
                    vs,
                    w.bodies[shd].pos[0],
                    e
                );
            }
        }
        println!("  ИТОГ {v:.0} м/с: макс глубина {:.1} мм · первый >5 мм на такте {:?}", maxd * 1000.0, out_tick);
    }
}

/// ЖИВАЯ СЦЕНА: куб на плите, выстрел 26 м/с с расколом. Ищем пары, которые
/// оказались глубоко внутри, и печатаем, БЫЛ ЛИ У НИХ КОНТАКТ до прыжка.
fn run_why(sh: &std::path::Path) {
    let mut w = world(sh);
    w.set_fracture(true);
    let plate_top = w.bodies[0].pos[1] + 0.58;
    let cube = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let cy = plate_top + 0.26;
    let Some(cslot) = w.spawn_tet(&cube, [0.0, cy, 0.0], [0.0, 0.0, 0.0], Kind::Shard) else {
        println!("[why] слоты кончились");
        return;
    };
    let dt = 1.0f32 / 20.0;
    for _ in 0..6 {
        w.step(dt, sub(), it());
    }
    let hit = w.shoot([-1.35, cy, 0.0], [1.0, 0.0, 0.0], 26.0);
    println!(
        "[why] куб в слоте {cslot} · выстрел {} · тел {} · порог глубоко {:.0} мм",
        if hit { "принят" } else { "отклонён" },
        w.alive_count(),
        std::env::var("VF_WHY_DEPTH").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.02) * 1000.0
    );
    let deep_at: f32 = std::env::var("VF_WHY_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.02);
    /* история: (tick, depth, contacts, pen_spot, |v_rel|) по паре (id_a,id_b) */
    let mut hist: HashMap<(u64, u64), Vec<(usize, f32, usize, f32, f64)>> = HashMap::new();
    let mut reported: HashMap<(u64, u64), bool> = HashMap::new();
    let mut rows = 0usize;
    let mut seen: std::collections::HashSet<u64> = w.bodies.iter().map(|b| b.id).collect();
    for t in 0..ticks() {
        w.step(dt, sub(), it());
        w.gpu.wait_idle();
        w.refresh_poses();
        let cons = w.gpu.read_contacts();
        /* РОЖДЕНИЕ ВНУТРИ: новое тело, у которого на первом же такте есть
         * глубина в другого, — не «влезло», а «родилось там». */
        for i in 0..w.bodies.len() {
            if !w.bodies[i].alive || seen.contains(&w.bodies[i].id) {
                continue;
            }
            seen.insert(w.bodies[i].id);
            let mut worst = (0.0f32, 0usize);
            for j in 0..w.bodies.len() {
                if j == i || !w.bodies[j].alive || w.bodies[j].sdf.is_none() {
                    continue;
                }
                let (d, _) = deep_pen(&w, i, j);
                if d > worst.0 {
                    worst = (d, j);
                }
            }
            if worst.0 > 0.002 {
                println!(
                    "  [родился внутри] такт {} · id {} (слот {i}, тетов {}) в id {} на {:.1} мм",
                    t + 1,
                    w.bodies[i].id,
                    w.bodies[i].tets.len(),
                    w.bodies[worst.1].id,
                    worst.0 * 1000.0
                );
            }
        }
        let alive: Vec<usize> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
            .collect();
        let mut best: Option<(f32, f32, usize, usize, usize, f32, f64)> = None;
        for (ii, &a) in alive.iter().enumerate() {
            for &b in alive.iter().skip(ii + 1) {
                let dx = w.bodies[a].pos[0] - w.bodies[b].pos[0];
                let dy = w.bodies[a].pos[1] - w.bodies[b].pos[1];
                let dz = w.bodies[a].pos[2] - w.bodies[b].pos[2];
                if (dx * dx + dy * dy + dz * dz).sqrt() > 0.9 {
                    continue;
                }
                let (d, frac) = deep_pen(&w, a, b);
                let (d2, _) = deep_pen(&w, b, a);
                let (dm, fr) = if d >= d2 { (d, frac) } else { (d2, 1.0 - frac) };
                if dm <= 0.005 {
                    continue;
                }
                let ida = w.bodies[a].id;
                let idb = w.bodies[b].id;
                let key = if ida < idb { (ida, idb) } else { (idb, ida) };
                let mut n = 0usize;
                let mut pen = 0.0f32;
                for (i, j) in [(a, b), (b, a)] {
                    if let Some(list) = cons.get(i) {
                        for c in list {
                            if c.other as usize == j {
                                n += 1;
                                pen = pen.max(c.pen.max(c.pen_pt));
                            }
                        }
                    }
                }
                let vr = norm3([
                    w.bodies[a].vel[0] - w.bodies[b].vel[0],
                    w.bodies[a].vel[1] - w.bodies[b].vel[1],
                    w.bodies[a].vel[2] - w.bodies[b].vel[2],
                ]);
                hist.entry(key).or_default().push((t + 1, dm, n, pen, vr));
                if best.map(|(bd, ..)| dm > bd).unwrap_or(true) {
                    best = Some((dm, fr, a, b, n, pen, vr));
                }
            }
        }
        if let Some((dm, fr, a, b, n, pen, vr)) = best {
            let ida = w.bodies[a].id;
            let idb = w.bodies[b].id;
            let key = if ida < idb { (ida, idb) } else { (idb, ida) };
            if std::env::var("VF_WHY_TRACE").is_ok() {
                println!(
                    "  t{:>3} · {:.1} мм · id {ida}/{idb} · конт {n} · пятно {:.1} мм · внутри {:.0} % · |v_rel| {vr:.2}",
                    t + 1,
                    dm * 1000.0,
                    pen * 1000.0,
                    fr * 100.0
                );
            }
            if dm > deep_at && !reported.contains_key(&key) {
                reported.insert(key, true);
                rows += 1;
                println!(
                    "\n[why] ПЕРВОЕ глубокое ({:.1} мм) на такте {}: id {ida} (слот {a}, тетов {}, толщ {:.1} см) \
                     × id {idb} (слот {b}, тетов {}, толщ {:.1} см) · внутри {:.0} % · контактов {n} · пятно {:.1} мм · |v_rel| {vr:.2}",
                    dm * 1000.0,
                    t + 1,
                    w.bodies[a].tets.len(),
                    thickness(&w.bodies[a]) * 100.0,
                    w.bodies[b].tets.len(),
                    thickness(&w.bodies[b]) * 100.0,
                    fr * 100.0,
                    pen * 1000.0
                );
                println!("  история этой пары (такт · глубина · конт · пятно · |v_rel|):");
                if let Some(h) = hist.get(&key) {
                    for (tk, d, n, p, vr) in h.iter().rev().take(6).collect::<Vec<_>>().into_iter().rev() {
                        println!("    {tk:>4} · {:>7.1} мм · {n:>2} · {:>7.1} мм · {vr:>5.2}", d * 1000.0, p * 1000.0);
                    }
                }
                let tr = w.gpu.read_ccd_trace();
                if tr.is_empty() {
                    println!("  CCD-трасса пуста (CCD эту пару не трогал)");
                } else {
                    for r in tr.iter().rev().take(6) {
                        println!("  CCD: такт {:.0} тело {:.0} → {:.0} стадия {:.0}", r[0], r[1], r[2], r[3]);
                    }
                }
            }
        }
        if rows >= 12 {
            break;
        }
    }
    if rows == 0 {
        println!("[why] глубоких пар (>{:.0} мм) не появилось", deep_at * 1000.0);
    }
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS");
    let mode = std::env::var("VF_MODE").unwrap_or_else(|_| "place".into());
    match mode.as_str() {
        "place" => {
            let items: Vec<f64> = std::env::var("VF_OVERLAP")
                .unwrap_or_else(|_| "0.02,0.05,0.10".into())
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            run_place(&sh, &items);
        }
        "fly" => {
            let items: Vec<f64> = std::env::var("VF_SPEEDS")
                .unwrap_or_else(|_| "5,10,26".into())
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            run_fly(&sh, &items);
        }
        "why" => run_why(&sh),
        other => println!("неизвестный VF_MODE={other}"),
    }
}
