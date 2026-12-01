// Проникновение тел друг в друга по сценам — один вход, числа по каждой.
//
//   probe_pen_scenes                 — все сцены (плита, куча 50, куча 100, CCD)
//   VF_SCENES=fast probe_pen_scenes  — только выбранные (через запятую)
//   VF_TICKS=120 VF_N=100 probe_pen_scenes
//
// Меряется честно по ПОЛЯМ тел: вдоль отрезка центров берутся трилинейные
// пробы ОБОИХ полей, и в каждой точке берётся `min(-fA, -fB)` — насколько
// точка ушла внутрь каждого из тел. Максимум по отрезку — глубина взаимного
// проникновения (метры). Это не глубина контакта из шейдера (у плоских граней
// она врёт), а реальное перекрытие тел, о котором спрашивает задача.
//
// Формула `-v.max(wv) * fa.step` ЗДЕСЬ БЫЛА ОШИБКОЙ: `v` — значение узла в
// шагах сетки, `wv` уже в метрах, и результат ещё раз умножался на шаг
// (занижение до 14×); вдобавок мера была узельная и перекрытие меньше шага
// (2–7 см) не видела. Мера скопирована из теста поля
// `tests/refsim/tests/live.rs::penetration`.
//
// Сцены:
//   1. плита — шар r=0.14 падает на плиту и лежит: одиночный контакт;
//   2. кладка N — ДЕТЕРМИНИРОВАННАЯ кладка кубов 0.28 со скоростью −3 м/с:
//      раскол Voronoi случаен, а сравнение «до/после» требует одинаковых тел;
//   3. куча N — плита дробится `split` до N тел (осколки наследуют место);
//   4. столб N — кубы друг на друге: нагрузка копится (худший случай просадки);
//   5. CCD — снаряд 26/60/120/240 м/с в плиту без раскола;
//   6. утоплен — тело заспавнено на 10 см внутри плиты (верхняя граница того,
//      что вообще бывает: спавн в теле).

/* Подшаги и итерации — из окружения: VF_SUB / VF_IT. Нужны, чтобы мерить
 * ОДНУ сцену при разном числе подшагов, не пересобирая пробу. */
fn sub() -> u32 { std::env::var("VF_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(10) }
fn it() -> u32 { std::env::var("VF_IT").ok().and_then(|v| v.parse().ok()).unwrap_or(18) }

use voxelforge_world::live::{Kind, Live, MIN_TETS};
use voxelforge_world::sim::find_shaders;

const WALL_XZ: f64 = 2.2;

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

/// Радиус шара вокруг центра тела, который заведомо содержит весь блок поля:
/// консервативный отсев пар, между которыми перекрытия быть не может.
fn field_bound(b: &voxelforge_world::live::LiveBody) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return 0.0 };
    let mut r2 = 0.0f64;
    for k in 0..3 {
        let a = f.lo[k] as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        let c = (f.lo[k] + f.dims[k] as i32 - 1) as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        r2 += a.abs().max(c.abs()).powi(2);
    }
    r2.sqrt()
}

/// Глубина перекрытия тел `a` и `b` по полям (метры).
///
/// Вдоль отрезка между центрами берутся пробы обоих полей, и в каждой точке
/// считается `min(dA, dB)` — насколько точка ушла ВНУТРЬ каждого из тел.
/// Максимум по отрезку — глубина взаимного проникновения; ноль, если тела не
/// касаются. Для двух поверхностей, сжатых на δ, это δ/2 (точка в центре
/// перекрытия сидит на δ/2 внутри обоих), для касания — 0.
///
/// `min`, а не сумма `fA+fB`: сумма верна только у самих поверхностей, а на
/// отрезке между центрами проходит через толщу тел и меряет их толщину.
/// Выборка трилинейная по отрезку, а не по узлам сетки: `NodeField::val`
/// квантован шагом узла, и узельная мера не видит перекрытие меньше шага
/// (3 см при шаге 2.3–7 см — ровно случай задачи).
///
/// Вне блока поля `sample` прижимается к крайнему узлу (часто внутреннему, <0)
/// и «находит» перекрытие там, где поля нет, — такие пробы пропускаются.
///
/// Дословно мера из `tests/refsim/tests/live.rs::penetration`; отличие только
/// в консервативном отсеве пар по габариту поля (перекрытия быть не может).
fn penetration(w: &Live, a: usize, b: usize) -> f32 {
    let (ba, bb) = (&w.bodies[a], &w.bodies[b]);
    let (Some(fa), Some(fb)) = (ba.sdf.as_ref(), bb.sdf.as_ref()) else {
        return 0.0;
    };
    let d = [
        ba.pos[0] - bb.pos[0],
        ba.pos[1] - bb.pos[1],
        ba.pos[2] - bb.pos[2],
    ];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if dist > field_bound(ba) + field_bound(bb) {
        return 0.0;
    }
    let field_at =
        |body: &voxelforge_world::live::LiveBody, f: &voxelforge_world::field::NodeField, p: [f64; 3]| -> Option<f32> {
            let rel = [p[0] - body.pos[0], p[1] - body.pos[1], p[2] - body.pos[2]];
            let q = rot_inv(body.quat, rel);
            let node = [
                (q[0] as f32 - body.sdf_shift[0]) / f.step,
                (q[1] as f32 - body.sdf_shift[1]) / f.step,
                (q[2] as f32 - body.sdf_shift[2]) / f.step,
            ];
            if (0..3).any(|k| {
                node[k] < f.lo[k] as f32 - 0.5
                    || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5
            }) {
                return None;
            }
            Some(f.sample(node) * f.step)
        };
    let n = 400;
    let mut worst = 0.0f32;
    for k in 0..=n {
        let t = k as f64 / n as f64;
        let p = [
            ba.pos[0] + (bb.pos[0] - ba.pos[0]) * t,
            ba.pos[1] + (bb.pos[1] - ba.pos[1]) * t,
            ba.pos[2] + (bb.pos[2] - ba.pos[2]) * t,
        ];
        let (Some(fa_v), Some(fb_v)) = (field_at(ba, fa, p), field_at(bb, fb, p)) else {
            continue;
        };
        let d = (-fa_v).max(0.0).min((-fb_v).max(0.0));
        worst = worst.max(d);
    }
    worst
}

#[derive(Default, Clone, Copy)]
struct Stats {
    max: f32,
    mean: f32,
    pairs: usize,
    gt1cm: usize,
    gt5cm: usize,
}

/// Полный обход пар живых тел с полем.
fn measure(w: &mut Live) -> Stats {
    w.gpu.wait_idle();
    /* Позы в GPU-пути живут на устройстве и в такте НЕ читаются обратно
     * (`Live::sync_all` — только по событию). Без этого вызова проба меряет
     * УСТАРЕВШИЕ позы: тела, созданные расколом в разные такты, оказываются
     * в одной старой конфигурации, и «перекрытие» кучи 100 выходило 99 мм при
     * реальных 0.9 мм. Подробности — probe_pile_deep. */
    w.refresh_poses();
    let alive: Vec<usize> = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
        .collect();
    let mut d: Vec<f32> = Vec::new();
    for (i, &a) in alive.iter().enumerate() {
        for &b in alive.iter().skip(i + 1) {
            let v = penetration(w, a, b);
            if v > 0.0 {
                d.push(v);
            }
        }
    }
    let max = d.iter().fold(0.0f32, |m, v| m.max(*v));
    let mean = if d.is_empty() { 0.0 } else { d.iter().sum::<f32>() / d.len() as f32 };
    Stats {
        max,
        mean,
        pairs: d.len(),
        gt1cm: d.iter().filter(|v| **v > 0.01).count(),
        gt5cm: d.iter().filter(|v| **v > 0.05).count(),
    }
}

/// Стены замера: тело вне [±WALL_XZ] или ниже пола ставится на стенку.
fn confine(w: &mut Live) {
    for b in w.bodies.iter_mut() {
        if !b.alive {
            continue;
        }
        for k in 0..3 {
            let lim = if k == 1 { 6.0 } else { WALL_XZ };
            if b.pos[k] > lim {
                b.pos[k] = lim;
                if b.vel[k] > 0.0 {
                    b.vel[k] = -0.25 * b.vel[k];
                }
            } else if b.pos[k] < -lim {
                b.pos[k] = -lim;
                if b.vel[k] < 0.0 {
                    b.vel[k] = -0.25 * b.vel[k];
                }
            }
        }
        if b.pos[1] < 0.05 {
            b.pos[1] = 0.05;
            if b.vel[1] < 0.0 {
                b.vel[1] = 0.0;
            }
        }
    }
}

/// Дробить самое крупное тело, пока в мире не станет `target` тел.
fn fill(w: &mut Live, target: usize) {
    let mut guard = 0;
    while w.alive_count() < target && guard < 4000 {
        guard += 1;
        let mut best: Option<usize> = None;
        let mut best_t = 0usize;
        for (i, b) in w.bodies.iter().enumerate() {
            if b.alive && b.kind != Kind::Bullet && b.tets.len() > best_t {
                best_t = b.tets.len();
                best = Some(i);
            }
        }
        let Some(i) = best else { break };
        if best_t < 2 * MIN_TETS {
            break;
        }
        let p = w.bodies[i].pos;
        let before = w.alive_count();
        w.split(i, [p[0] as f32, p[1] as f32, p[2] as f32], 4000.0, 8);
        if w.alive_count() == before {
            break;
        }
        if guard % 4 == 0 {
            w.step(1.0 / 20.0, sub(), it());
        }
    }
}

fn scene_plate(sh: &std::path::Path, ticks: usize) {
    let mut w = Live::new(sh);
    let ball = voxelforge_world::tet::TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let top = w.bodies[0].pos[1] as f64 + 0.6;
    let slot = w.spawn_tet(&ball, [0.0, top, 0.0], [0.0, -4.0, 0.0], Kind::Target);
    let pb = &w.bodies[0];
    let pf = pb.sdf.as_ref().unwrap();
    println!(
        "  [плита] поле плиты: y {:.3}..{:.3} (pos {:.3} + shift {:.3}) шаг {:.4}",
        pb.pos[1] + pb.sdf_shift[1] as f64 + pf.lo[1] as f64 * pf.step as f64,
        pb.pos[1] + pb.sdf_shift[1] as f64 + (pf.lo[1] + pf.dims[1] as i32 - 1) as f64 * pf.step as f64,
        pb.pos[1],
        pb.sdf_shift[1],
        pf.step
    );
    println!("  [плита] тел {} · слот {slot:?} · старт y {top:.3} · v −4 м/с", w.bodies.len());
    let dt = 1.0f32 / 20.0;
    let mut run = Stats::default();
    let mut last = Stats::default();
    for t in 0..ticks {
        w.step(dt, sub(), it());
        let s = measure(&mut w);
        if s.pairs > 0 || t % 10 == 9 || t + 1 == ticks {
            println!(
                "  [плита] такт {:3} · пар {} · макс {:.4} м · средн {:.4} м · шар y {:.3}",
                t + 1,
                s.pairs,
                s.max,
                s.mean,
                w.bodies[1].pos[1]
            );
        }
        run.max = run.max.max(s.max);
        last = s;
    }
    println!(
        "ИТОГ плита: макс за прогон {:.4} м · в конце макс {:.4} м · средн {:.4} м · пар {} · NaN {}",
        run.max, last.max, last.mean, last.pairs, w.nan_count()
    );
}

fn scene_pile(sh: &std::path::Path, n: usize, ticks: usize) {
    let mut w = Live::new(sh);
    fill(&mut w, n);
    println!("  [куча {n}] тел собрано: {}", w.alive_count());
    let dt = 1.0f32 / 20.0;
    let s0 = measure(&mut w);
    println!(
        "  [куча {n}] СРАЗУ после раскола: пар {} · макс {:.4} м · средн {:.4} м · >1 см {} · >5 см {}",
        s0.pairs, s0.max, s0.mean, s0.gt1cm, s0.gt5cm
    );
    let mut run_max = 0.0f32;
    let mut run_mean = 0.0f32;
    let mut run_gt1 = 0usize;
    let mut last = Stats::default();
    let every = (ticks / 8).max(1);
    for t in 0..ticks {
        w.step(dt, sub(), it());
        confine(&mut w);
        if t % every == every - 1 || t + 1 == ticks {
            let s = measure(&mut w);
            println!(
                "  [куча {n}] такт {:3} · тел {} · пар {} · макс {:.4} · средн {:.4} · >1 см {} · >5 см {}",
                t + 1,
                w.alive_count(),
                s.pairs,
                s.max,
                s.mean,
                s.gt1cm,
                s.gt5cm
            );
            run_max = run_max.max(s.max);
            run_mean = run_mean.max(s.mean);
            run_gt1 = run_gt1.max(s.gt1cm);
            last = s;
        }
    }
    println!(
        "ИТОГ куча {n}: макс за прогон {:.4} м · худшее среднее {:.4} м · в конце макс {:.4} м / средн {:.4} м · пар в конце {} · >1 см макс за такт {run_gt1} · тел {} · NaN {}",
        run_max,
        run_mean,
        last.max,
        last.mean,
        last.pairs,
        w.alive_count(),
        w.nan_count()
    );
}

/// Профиль поля плиты вдоль x (для разбора CCD): значение SDF в мировых метрах
/// и численный градиент по y — по нему видно, «плоская» ли грань в поле.
fn dump_plate_profile(w: &Live, y: f64) {
    let b = &w.bodies[0];
    let Some(f) = b.sdf.as_ref() else { return };
    println!(
        "  [поле] плита: step {:.4} · dims {:?} · lo {:?} · pos {:?} · shift {:?}",
        f.step, f.dims, f.lo, b.pos, b.sdf_shift
    );
    let at = |x: f64, y: f64| -> Option<f32> {
        let q = [x - b.pos[0], y - b.pos[1], 0.0 - b.pos[2]];
        let node = [
            (q[0] as f32 - b.sdf_shift[0]) / f.step,
            (q[1] as f32 - b.sdf_shift[1]) / f.step,
            (q[2] as f32 - b.sdf_shift[2]) / f.step,
        ];
        if (0..3).any(|k| {
            node[k] < f.lo[k] as f32 - 0.5 || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5
        }) {
            return None;
        }
        Some(f.sample(node) * f.step)
    };
    let mut x = -1.2;
    while x <= -0.2 {
        let v = at(x, y);
        let vy = match (at(x, y + 0.02), at(x, y - 0.02)) {
            (Some(a), Some(c)) => a - c,
            _ => 0.0,
        };
        let vx = match (at(x + 0.02, y), at(x - 0.02, y)) {
            (Some(a), Some(c)) => a - c,
            _ => 0.0,
        };
        println!(
            "    x {:+.3} · sdf {:>9} · d/dx {:>8.4} · d/dy {:>8.4}",
            x,
            v.map(|v| format!("{v:+.4}")).unwrap_or_else(|| "  —".into()),
            vx,
            vy
        );
        x += 0.05;
    }
}

fn scene_fast(sh: &std::path::Path, speeds: &[f64], ticks: usize) {
    for &speed in speeds {
        let mut w = Live::new(sh);
        w.set_fracture(false);
        let dt = 1.0f32 / 20.0;
        for _ in 0..6 {
            w.step(dt, sub(), it());
        }
        let p = w.bodies[0].pos;
        if std::env::var("VF_CCD_TRACE").is_ok() {
            dump_plate_profile(&w, p[1] + 0.15);
        }
        if !w.shoot([p[0] - 4.0, p[1] + 0.15, p[2]], [1.0, 0.0, 0.0], speed) {
            println!("  [CCD {speed} м/с] выстрел отклонён");
            continue;
        }
        /* Индекс снаряда — последнее живое тело. */
        let mut run = Stats::default();
        let bullet = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
            .next_back()
            .unwrap_or(0);
        let plate_x = p[0];
        let mut passed = false;
        for t in 0..ticks {
            if std::env::var("VF_CCD_TRACE").is_ok() {
                let bb = &w.bodies[bullet];
                println!(
                    "    [ccd-pre] такт {:2} · pos ({:+.3},{:+.3},{:+.3}) · v ({:+.2},{:+.2},{:+.2})",
                    t + 1, bb.pos[0], bb.pos[1], bb.pos[2], bb.vel[0], bb.vel[1], bb.vel[2]
                );
            }
            w.step(dt, sub(), it());
            let s = measure(&mut w);
            let bx = w.bodies[bullet].pos[0];
            let bv = w.bodies[bullet].vel[0];
            if bx > plate_x + 1.0 {
                passed = true;
            }
            if s.pairs > 0 || t + 1 == ticks {
                println!(
                    "  [CCD {speed} м/с] такт {:2} · пар {} · макс {:.4} м · средн {:.4} м · снаряд x {:+.3} vx {:+.2}",
                    t + 1,
                    s.pairs,
                    s.max,
                    s.mean,
                    bx,
                    bv
                );
            }
            run.max = run.max.max(s.max);
            if std::env::var("VF_CCD_TRACE").is_ok() {
                let bb = &w.bodies[bullet];
                println!(
                    "    [ccd-b] такт {:2} · pos ({:+.3},{:+.3},{:+.3}) · v ({:+.2},{:+.2},{:+.2})",
                    t + 1, bb.pos[0], bb.pos[1], bb.pos[2], bb.vel[0], bb.vel[1], bb.vel[2]
                );
                let tr = w.gpu.read_ccd_trace();
                for r in &tr {
                    println!(
                        "    [ccd-t] такт {:2} тело {:.0} → {:.0} стадия {:.0} · {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} |{:.4}",
                        t + 1, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]
                    );
                }
            }
        }
        println!(
            "ИТОГ CCD {speed} м/с: макс перекрытие за {ticks} тактов {:.4} м · пролёт сквозь плиту {} · NaN {}",
            run.max,
            if passed { "ДА" } else { "нет" },
            w.nan_count()
        );
    }
}

fn scene_heap(sh: &std::path::Path, n: usize, ticks: usize) {
    use voxelforge_world::tet::TetBody;
    let mut w = Live::new(sh);
    let plate_top = w.bodies[0].pos[1] + 0.58;
    /* Детерминированная кладка: та же сцена в обоих прогонах A/B (раскол
     * Voronoi случаен, а сравнение «до/после» требует одинаковых тел). */
    let cols = 4usize;
    let rows = 4usize;
    let mut made = 0usize;
    let mut k = 0usize;
    'outer: for layer in 0..8usize {
        for iy in 0..rows {
            for ix in 0..cols {
                if made >= n {
                    break 'outer;
                }
                let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
                // детерминированный «джиттер» вместо ГСЧ
                let jx = 0.012 * (((k * 37) % 5) as f64 - 2.0);
                let jz = 0.012 * (((k * 53) % 5) as f64 - 2.0);
                let x = (ix as f64 - (cols as f64 - 1.0) * 0.5) * 0.33 + jx;
                let z = (iy as f64 - (rows as f64 - 1.0) * 0.5) * 0.33 + jz;
                let y = plate_top + 0.30 + layer as f64 * 0.34;
                if w.spawn_tet(&cube, [x, y, z], [0.0, -3.0, 0.0], Kind::Shard).is_none() {
                    println!("  [кладка {n}] слоты кончились на {made}");
                    break 'outer;
                }
                made += 1;
                k += 1;
            }
        }
    }
    println!("  [кладка {n}] тел собрано: {}", w.alive_count());
    let dt = 1.0f32 / 20.0;
    let mut run_max = 0.0f32;
    let mut run_mean = 0.0f32;
    let mut run_gt1 = 0usize;
    let mut last = Stats::default();
    let every = (ticks / 10).max(1);
    for t in 0..ticks {
        w.step(dt, sub(), it());
        if t % every == every - 1 || t + 1 == ticks {
            let s = measure(&mut w);
            println!(
                "  [кладка {n}] такт {:3} · тел {} · пар {} · макс {:.4} · средн {:.4} · >1 см {} · >5 см {}",
                t + 1,
                w.alive_count(),
                s.pairs,
                s.max,
                s.mean,
                s.gt1cm,
                s.gt5cm
            );
            run_max = run_max.max(s.max);
            run_mean = run_mean.max(s.mean);
            run_gt1 = run_gt1.max(s.gt1cm);
            last = s;
        }
    }
    let nn = w.nan_count();
    println!(
        "ИТОГ кладка {n}: макс за прогон {:.4} м · худшее среднее {:.4} м · в конце макс {:.4} м / средн {:.4} м · пар {} · >1 см макс за такт {run_gt1} · тел {} · осколков {} · NaN {}",
        run_max,
        run_mean,
        last.max,
        last.mean,
        last.pairs,
        w.alive_count(),
        w.shards_made,
        nn
    );
}

fn scene_sink(sh: &std::path::Path, ticks: usize) {
    use voxelforge_world::tet::TetBody;
    let mut w = Live::new(sh);
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    /* Тело СРАЗУ внутри плиты на 10 см — начальное перекрытие, которое солвер
     * обязан развести. Это верхняя граница того, что вообще бывает в игре
     * (спавн в теле), и именно тот случай, ради которого делают
     * позиционную коррекцию. */
    let y = w.bodies[0].pos[1] + 0.58 - 0.10;
    let slot = w.spawn_tet(&ball, [0.0, y, 0.0], [0.0, 0.0, 0.0], Kind::Target);
    println!("  [утоплен] слот {slot:?} · старт y {y:.3} (плита {:.3})", w.bodies[0].pos[1]);
    let dt = 1.0f32 / 20.0;
    let mut run = Stats::default();
    let mut out_tick = None;
    for t in 0..ticks {
        w.step(dt, sub(), it());
        let s = measure(&mut w);
        if s.max < 0.005 && out_tick.is_none() {
            out_tick = Some(t + 1);
        }
        if t < 12 || s.pairs == 0 || t + 1 == ticks {
            println!(
                "  [утоплен] такт {:2} · пар {} · макс {:.4} м · шар y {:.3}",
                t + 1,
                s.pairs,
                s.max,
                w.bodies[1].pos[1]
            );
        }
        run.max = run.max.max(s.max);
    }
    let nn = w.nan_count();
    println!(
        "ИТОГ утоплен: макс {:.4} м · перекрытие < 5 мм на такте {:?} · шар y в конце {:.3} · NaN {}",
        run.max,
        out_tick,
        w.bodies[1].pos[1],
        nn
    );
}

fn scene_stack(sh: &std::path::Path, n: usize, ticks: usize) {
    use voxelforge_world::tet::TetBody;
    let mut w = Live::new(sh);
    let plate_top = w.bodies[0].pos[1] + 0.58;
    /* Столб из N кубов: нагрузка копится вниз, и это худший случай для
     * солвера по просадке (каждая пара «продавливается» весом всего столба). */
    for i in 0..n {
        let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
        let y = plate_top + 0.16 + i as f64 * 0.30;
        if w.spawn_tet(&cube, [0.0, y, 0.0], [0.0, 0.0, 0.0], Kind::Shard).is_none() {
            println!("  [столб {n}] слоты кончились на {i}");
            break;
        }
    }
    println!("  [столб {n}] тел собрано: {}", w.alive_count());
    let dt = 1.0f32 / 20.0;
    let mut run_max = 0.0f32;
    let mut last = Stats::default();
    let every = (ticks / 10).max(1);
    for t in 0..ticks {
        w.step(dt, sub(), it());
        if t % every == every - 1 || t + 1 == ticks {
            let s = measure(&mut w);
            println!(
                "  [столб {n}] такт {:3} · пар {} · макс {:.4} · средн {:.4} · >1 см {}",
                t + 1,
                s.pairs,
                s.max,
                s.mean,
                s.gt1cm
            );
            run_max = run_max.max(s.max);
            last = s;
        }
    }
    let nn = w.nan_count();
    println!(
        "ИТОГ столб {n}: макс за прогон {:.4} м · в конце макс {:.4} м / средн {:.4} м · пар {} · >1 см {} · NaN {}",
        run_max, last.max, last.mean, last.pairs, last.gt1cm, nn
    );
}

/// «ВЫСТРЕЛ В КУБ»: шар 26 м/с влетает в куб 0.5 м, куб раскалывается на
/// осколки, осколки живут в поле вместе с шаром. Это САМАЯ близкая к игре
/// сцена (там ровно так и происходит: снаряд → раскол → осколки + шар) и
/// единственная, где раскол идёт ОТ УДАРА, а не от `split` с энергией 4000.
fn scene_shoot(sh: &std::path::Path, ticks: usize) {
    use voxelforge_world::tet::TetBody;
    let mut w = Live::new(sh);
    let plate_top = w.bodies[0].pos[1] + 0.58;
    /* Куб со стороной 0.5 м — тот же класс тела, что «вектор» в игре: у него
     * есть поле, он раскалывается по энергии удара. */
    let cube = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let cy = plate_top + 0.26;
    let Some(cslot) = w.spawn_tet(&cube, [0.0, cy, 0.0], [0.0, 0.0, 0.0], Kind::Shard) else {
        println!("  [выстрел] слоты кончились");
        return;
    };
    let dt = 1.0f32 / 20.0;
    /* Дать кубу осесть на плиту и запечь поле, потом стрелять. */
    for _ in 0..6 {
        w.step(dt, sub(), it());
    }
    let hit = w.shoot([-1.35, cy, 0.0], [1.0, 0.0, 0.0], 26.0);
    println!(
        "  [выстрел] куб в слоте {cslot} · удар {} · тел {}",
        if hit { "принят" } else { "отклонён" },
        w.alive_count()
    );
    let mut run = Stats::default();
    let mut last = Stats::default();
    let mut first_gap: Option<usize> = None;
    for t in 0..ticks {
        w.step(dt, sub(), it());
        confine(&mut w);
        let s = measure(&mut w);
        if s.max > 0.05 && first_gap.is_none() {
            first_gap = Some(t + 1);
        }
        if t % 20 == 19 || t + 1 == ticks || t < 3 {
            println!(
                "  [выстрел] такт {:3} · тел {} · осколков {} · пар {} · макс {:.4} м · средн {:.4} м",
                t + 1,
                w.alive_count(),
                w.shards_made,
                s.pairs,
                s.max,
                s.mean
            );
        }
        run.max = run.max.max(s.max);
        last = s;
    }
    let nn = w.nan_count();
    println!(
        "ИТОГ выстрел: макс за прогон {:.4} м · в конце макс {:.4} м / средн {:.4} м · тел {} · осколков {} · перекрытие >5 см на такте {:?} · NaN {}",
        run.max,
        last.max,
        last.mean,
        w.alive_count(),
        w.shards_made,
        first_gap,
        nn
    );
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv-out");
    let ticks: usize = std::env::var("VF_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(80);
    let n: usize = std::env::var("VF_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let scenes: Vec<String> = std::env::var("VF_SCENES")
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_else(|_| {
            vec![
                "plate".into(),
                "heap".into(),
                "pile50".into(),
                "pile100".into(),
                "fast".into(),
            ]
        });
    println!("устройство: {} · тактов {ticks} · N {n}", Live::new(&sh).gpu.name);
    for s in &scenes {
        match s.as_str() {
            "plate" => scene_plate(&sh, ticks),
            "pile50" => scene_pile(&sh, 50, ticks),
            "pile100" => scene_pile(&sh, n, ticks),
            "heap" => scene_heap(&sh, n, ticks),
            "fast" => scene_fast(&sh, &[26.0, 60.0, 120.0, 240.0], 8),
            "sink" => scene_sink(&sh, (ticks / 2).max(30)),
            "stack" => scene_stack(&sh, 8, ticks),
            "shoot" => scene_shoot(&sh, ticks),
            other => println!("неизвестная сцена: {other}"),
        }
    }
}
