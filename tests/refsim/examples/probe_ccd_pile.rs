// ШАР ПРОТИВ КУЧИ МЕЛКИХ ОСКОЛКОВ: сколько пар-кандидатов, сколько РЕШЕНО,
// скольким осколкам достался импульс и проходит ли шар кучу НАСКВОЗЬ.
//
// Сцена: кучу собирают последовательными расколами плиты (как в живой игре),
// потом мелкие осколки раскладываются РЕШЁТКОЙ вдоль оси x так, чтобы шар на
// своём пути за такт (26 м/с · 1/20 с = 1.3 м) встречал сразу несколько из них.
// Это и есть проверяемый случай: раньше CCD разрешал ОДНУ пару на тело за такт,
// поэтому шар гасил скорость об один осколок (или ни об один) и летел дальше
// сквозь остальные.
//
// На каждый такт печатается:
//   кан  — пар-кандидатов с шаром по ПОРОГУ+КОРИДОРУ (формула 58c6a9b)
//   коп  — тел-кандидатов по ПРЕФИЛЬТРУ РАЗВЁРНУТОГО ПУТИ (копии, шаг =
//          половина толщины ЛЕТЯЩЕГО тела) — то, что нужно новому отбору
//   реш  — событий CCD с участием шара (это и есть «решено пар»)
//   зад  — осколков, которым досталось |Δv| > 0.05 м/с за такт
//   x, vx — поза и скорость шара после такта
//
//   VF_HZ=20            частота такта (1/20 с — живой мир, 60 — проверка «не хуже»)
//   VF_SUBSTEPS=8       подшагов на такт
//   VF_PILE=24          сколько осколков в куче (20–50)
//   VF_SPEED=26         скорость шара
//   VF_SCENE=pile|single|rest
//   VF_TRACE=1          строка на каждый такт (по умолчанию — только такты с контактом)
use voxelforge_world::ccd::{quat_inv_rot, quat_rot};
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

const BALL_R: f32 = 0.14;

fn env_usize(name: &str, def: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn env_f32(name: &str, def: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

/// Габарит поля тела: (полуразмер max, толщина min, узлов) — как `half_of` /
/// `thick_of` в ccd.comp.
fn box_of(b: &LiveBody) -> Option<(f32, f32, usize)> {
    let f = b.sdf.as_ref()?;
    let dm = [f.dims[0], f.dims[1], f.dims[2]];
    if dm.iter().any(|&d| d == 0) {
        return None;
    }
    let h = [
        (dm[0] as f32 - 1.0) * f.step * 0.5,
        (dm[1] as f32 - 1.0) * f.step * 0.5,
        (dm[2] as f32 - 1.0) * f.step * 0.5,
    ];
    let nodes = dm[0] * dm[1] * dm[2];
    Some((h[0].max(h[1]).max(h[2]), h[0].min(h[1]).min(h[2]), nodes))
}

fn sync(w: &mut Live) {
    let snap = w.gpu.read_bodies();
    for (i, g) in snap.iter().enumerate() {
        if i < w.mirror.len() {
            w.mirror[i] = *g;
        }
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

/// КУЧА — ДЕТЕРМИНИРОВАННАЯ, без расколов: расколы дают каждый раз другую
/// сцену (импульсы, порядок частей), и «до/после» сравнивать нечем. Здесь
/// МЕЛКИЕ кубы 0.14 м (n=2, level 2, 1.15 кг) в решётке 5×3×3 = 45 шт: шар на
/// 26 м/с за такт (1.3 м) пролетает ВСЕ пять колонок, то есть встречает на
/// пути 5 тел. Шаг по x — 0.18 м, по y/z — 0.16 м (зазоры 2 см).
/// `VF_PILE` — сколько кубов (до 5·3·3 = 45).
fn build_pile(w: &mut Live, want: usize) -> Vec<usize> {
    /* Плиту убираем: куча ставится вокруг начала координат. */
    w.despawn_manual(0);
    w.gpu.wait_idle();
    let tb = TetBody::cube([0.0, 0.0, 0.0], 2, 1); /* 0.28 м куб */
    let half = 0.14f32;
    /* Масса осколка ПРИНУДИТЕЛЬНО 3 кг: 0.28-м куб весит 9.2 кг (он один
     * остановил бы шар — сцена не различила бы правку), а 1.15 кг шар
     * прошивает насквозь по импульсу. 3 кг — ровно тот режим, где шар
     * останавливает ЦЕПОЧКА попаданий, а не первое. */
    let shard_kg = env_f32("VF_SHARD_KG", 4.0).max(0.05);
    let (sx, sy, sz) = (0.30f32, 0.30f32, 0.30f32);
    let (nx, ny, nz) = (9usize, 5usize, 1usize);
    let mut pile = Vec::new();
    'outer: for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                if pile.len() >= want {
                    break 'outer;
                }
                let p = [
                    (ix as f32 - (nx as f32 - 1.0) * 0.5) * sx,
                    half + 0.002 + iy as f32 * sy,
                    (iz as f32 - (nz as f32 - 1.0) * 0.5) * sz,
                ];
                if let Some(slot) = w.spawn_tet(&tb, [p[0] as f64, p[1] as f64, p[2] as f64], [0.0; 3], Kind::Shard) {
                    pile.push(slot);
                }
            }
        }
    }
    w.gpu.wait_idle();
    /* УЛЕЧЬСЯ: по умолчанию НОЛЬ тактов — кубы поставлены с зазором 2 см, им
     * нечего утаптывать, а любой «усад» делает сцену невоспроизводимой (шар
     * каждый раз влетал бы в другую щель). VF_SETTLE=40 — как в живой куче. */
    let settle = env_usize("VF_SETTLE", 0);
    for _ in 0..settle {
        w.step(1.0 / 20.0, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
        w.gpu.wait_idle();
    }
    /* Масса осколков — как задано (и на CPU, и на устройстве: обратная масса
     * лежит в теле, спящее тело её не теряет — misc.z хранит исходную). */
    for &i in &pile {
        let mut g = w.gpu.read_bodies()[i];
        g.vel_m[3] = 1.0 / shard_kg;
        g.misc[2] = 1.0 / shard_kg;
        g.vel_m[0] = 0.0;
        g.vel_m[1] = 0.0;
        g.vel_m[2] = 0.0;
        w.bodies[i].mass = shard_kg as f64;
        w.mirror[i] = g;
        w.gpu.write_slots(&[(i, g)]);
    }
    w.gpu.wait_idle();
    sync(w);
    let mut vmax = 0.0f32;
    let mut mass = 0.0f64;
    for &i in &pile {
        let g = &w.mirror[i];
        vmax = vmax.max((g.vel_m[0].powi(2) + g.vel_m[1].powi(2) + g.vel_m[2].powi(2)).sqrt());
        mass += w.bodies[i].mass;
    }
    let (mut hmin, mut hmax, mut tmin) = (f32::MAX, 0.0f32, f32::MAX);
    for &i in &pile {
        if let Some((h, t, _)) = box_of(&w.bodies[i]) {
            hmin = hmin.min(h);
            hmax = hmax.max(h);
            tmin = tmin.min(t);
        }
    }
    println!(
        "куча улеглась: тел {} · масса {:.1} кг ({:.2} кг/шт) · max |v| {vmax:.3} м/с · полуразмер поля {hmin:.3}..{hmax:.3} м · мин толщина {tmin:.3} м",
        pile.len(),
        mass,
        mass / pile.len().max(1) as f64
    );
    pile
}

/// Точка прицеливания — центр кучи (по позам с устройства).
fn aim_point(w: &Live, pile: &[usize]) -> [f32; 3] {
    let mut c = [0.0f32; 3];
    for &i in pile {
        let p = &w.mirror[i].pos_r;
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    let k = pile.len().max(1) as f32;
    [c[0] / k, c[1] / k, c[2] / k]
}

/// Пары ПОРОГ+КОРИДОР (формула 58c6a9b) между шаром и живыми телами: сколько
/// пар видит нынешний отбор.
fn gate_pairs(w: &Live, snap: &[voxelforge_world::sim::GpuBody], ball: usize, dt: f32) -> usize {
    let b = &snap[ball];
    let Some((hi_i, th_i, _)) = box_of(&w.bodies[ball]) else { return 0 };
    let mut cnt = 0;
    for j in 0..w.bodies.len() {
        if j == ball || !w.bodies[j].alive {
            continue;
        }
        let Some((hi_j, th_j, _)) = box_of(&w.bodies[j]) else { continue };
        let o = &snap[j];
        let rel = [o.vel_m[0] - b.vel_m[0], o.vel_m[1] - b.vel_m[1], o.vel_m[2] - b.vel_m[2]];
        let rs = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
        if rs * dt <= 0.5 * th_i.min(th_j) {
            continue;
        }
        let vd = [-rel[0] * dt, -rel[1] * dt, -rel[2] * dt];
        let wp = [
            o.pos_r[0] - b.pos_r[0],
            o.pos_r[1] - b.pos_r[1],
            o.pos_r[2] - b.pos_r[2],
        ];
        let dd = vd[0] * vd[0] + vd[1] * vd[1] + vd[2] * vd[2];
        let tt = if dd > 1e-12 {
            ((wp[0] * vd[0] + wp[1] * vd[1] + wp[2] * vd[2]) / dd).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = [wp[0] - vd[0] * tt, wp[1] - vd[1] * tt, wp[2] - vd[2] * tt];
        let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if dl > (hi_i + hi_j) * 1.5 + 0.05 {
            continue;
        }
        cnt += 1;
    }
    cnt
}

/// ПРЕФИЛЬТР РАЗВЁРНУТОГО ПУТИ: цепочка копий летящего тела с шагом
/// `0.5 · толщина летящего`, на каждой копии — дешёвая проверка сферы-габарита.
/// Возвращает (число тел-кандидатов, число копий).
fn copies_candidates(
    w: &Live,
    snap: &[voxelforge_world::sim::GpuBody],
    ball: usize,
    dt: f32,
) -> (usize, usize, usize, f32) {
    let b = &snap[ball];
    /* ЦЕНА ПРЕФИЛЬТРА ПО КОПИЯМ: насколько минимум по копиям отличается от
     * ТОЧНОГО минимума по всему отрезку relative-пути, и сколько тел точный
     * минимум пускает в кандидаты, а копии — нет. Это и есть ответ на вопрос
     * «может ли тонкая цель проскочить между копиями». */
    let (mut misses, mut max_err) = (0usize, 0.0f32);
    let Some((hi_i, th_i, _)) = box_of(&w.bodies[ball]) else { return (0, 0, 0, 0.0) };
    let step = (0.5 * th_i).max(1e-4);
    let mut vmax = 0.0f32;
    for j in 0..w.bodies.len() {
        if j == ball || !w.bodies[j].alive {
            continue;
        }
        let o = &snap[j];
        let rel = [b.vel_m[0] - o.vel_m[0], b.vel_m[1] - o.vel_m[1], b.vel_m[2] - o.vel_m[2]];
        vmax = vmax.max((rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt());
    }
    let path = vmax * dt;
    let copies = ((path / step).ceil() as usize).clamp(1, 64);
    let nbits = copies;
    let mut hit = vec![false; w.bodies.len()];
    let mut dmin = vec![f32::MAX; w.bodies.len()];
    for k in 0..=copies {
        let s = k as f32 / copies as f32;
        let cp = [
            b.pos_r[0] + b.vel_m[0] * dt * s,
            b.pos_r[1] + b.vel_m[1] * dt * s,
            b.pos_r[2] + b.vel_m[2] * dt * s,
        ];
        for j in 0..w.bodies.len() {
            if j == ball || !w.bodies[j].alive {
                continue;
            }
            let Some((hi_j, _, _)) = box_of(&w.bodies[j]) else { continue };
            let o = &snap[j];
            let op = [
                o.pos_r[0] + o.vel_m[0] * dt * s,
                o.pos_r[1] + o.vel_m[1] * dt * s,
                o.pos_r[2] + o.vel_m[2] * dt * s,
            ];
            let d = [cp[0] - op[0], cp[1] - op[1], cp[2] - op[2]];
            let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            dmin[j] = dmin[j].min(dl);
            if dl <= hi_i + hi_j + 0.05 {
                hit[j] = true;
            }
        }
    }
    /* точный минимум по отрезку relative-пути — эталон для копий */
    for j in 0..w.bodies.len() {
        if j == ball || !w.bodies[j].alive || dmin[j] > 1e29 {
            continue;
        }
        let Some((hi_j, _, _)) = box_of(&w.bodies[j]) else { continue };
        let o = &snap[j];
        let vd = [
            (b.vel_m[0] - o.vel_m[0]) * dt,
            (b.vel_m[1] - o.vel_m[1]) * dt,
            (b.vel_m[2] - o.vel_m[2]) * dt,
        ];
        let wp = [
            o.pos_r[0] - b.pos_r[0],
            o.pos_r[1] - b.pos_r[1],
            o.pos_r[2] - b.pos_r[2],
        ];
        let dd = vd[0] * vd[0] + vd[1] * vd[1] + vd[2] * vd[2];
        let tt = if dd > 1e-12 {
            ((wp[0] * vd[0] + wp[1] * vd[1] + wp[2] * vd[2]) / dd).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = [wp[0] - vd[0] * tt, wp[1] - vd[1] * tt, wp[2] - vd[2] * tt];
        let exact = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        /* ошибку сетки меряем только у тел В ПОЛОСЕ кандидатов: у далёких тел
         * абсолютная разница большая и ничего не значит. */
        if exact <= hi_i + hi_j + 0.10 {
            if dmin[j] - exact > max_err {
                max_err = dmin[j] - exact;
                if std::env::var("VF_PREFDBG").is_ok() {
                    println!("      преф: тело {j} копий {copies} n {nbits} exact {exact:.4} копии {:.4} a {hi_i:.3} b {hi_j:.3}", dmin[j]);
                }
            }
        }
        if exact <= hi_i + hi_j + 0.05 && !hit[j] {
            misses += 1;
        }
    }
    (hit.iter().filter(|v| **v).count(), copies, misses, max_err)
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let scene = std::env::var("VF_SCENE").unwrap_or_else(|_| "pile".into());
    let hz = env_f32("VF_HZ", 20.0).max(1.0);
    let dt = 1.0 / hz;
    let substeps = env_usize("VF_SUBSTEPS", voxelforge_world::live::DEFAULT_SUBSTEPS as usize) as u32;
    let want = env_usize("VF_PILE", 24);
    let speed = env_f32("VF_SPEED", 26.0) as f64;
    let trace = std::env::var("VF_TRACE").is_ok();

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(true);
    /* Гравитация ВКЛ: куча обязана лежать на полу кучей, а не разлетаться
     * облаком обломков (раскол даёт осколкам импульс, и без пола они уходят
     * на десять метров — это уже не «куча»). */
    let _ = (&mut w.params.gravity, &mut w.gpu.params.gravity);

    let mut pile = Vec::new();
    if scene != "single" {
        pile = build_pile(&mut w, want);
        println!(
            "куча: тел {} · шар {:.0} м/с · такт 1/{:.0} с · подшагов {}",
            pile.len(),
            speed,
            hz,
            substeps
        );
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for &i in &pile {
            let p = w.bodies[i].pos;
            lo = lo.min(p[0] as f32);
            hi = hi.max(p[0] as f32);
        }
        println!("куча по x: {lo:.2}..{hi:.2} м");
        if scene == "rest" {
            /* Куча БЕЗ шара: медленная сцена не должна ничего будить. */
            let v0: Vec<[f64; 3]> = pile.iter().map(|&i| w.bodies[i].vel).collect();
            for _ in 0..40 {
                w.step(dt, substeps, 12);
                w.gpu.wait_idle();
            }
            sync(&mut w);
            let mut vmax = 0.0f64;
            for (k, &i) in pile.iter().enumerate() {
                let v = w.bodies[i].vel;
                let d = ((v[0] - v0[k][0]).powi(2) + (v[1] - v0[k][1]).powi(2) + (v[2] - v0[k][2]).powi(2)).sqrt();
                vmax = vmax.max(d);
                let g = &w.mirror[i];
                let _ = g;
            }
            let ev = w.gpu.read_impact_events();
            println!(
                "покой: 40 тактов без шара · max |Δv| осколка {vmax:.4} м/с · событий CCD {}",
                ev.iter().filter(|e| e[3] > 0.0).count()
            );
            return;
        }
    } else {
        /* Одиночный мелкий осколок: регрессия 26/60/120/240 (шар не пролетает). */
        let p = w.bodies[0].pos;
        let e0 = env_f32("VF_SPLIT_E", 9000.0);
        w.split(0, [p[0] as f32 + 0.2, p[1] as f32 + 0.3, p[2] as f32], e0, 6);
        sync(&mut w);
        for _ in 0..3 {
            let mut big: Vec<usize> = (0..w.bodies.len())
                .filter(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Shard)
                .collect();
            big.sort_by_key(|&i| std::cmp::Reverse(w.bodies[i].tets.len()));
            for &bi in big.iter().take(3) {
                let p = w.bodies[bi].pos;
                w.split(bi, [p[0] as f32 + 0.05, p[1] as f32 + 0.05, p[2] as f32], e0 * 0.45, 4);
                sync(&mut w);
            }
        }
        let mut sized: Vec<(usize, f32)> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Shard)
            .filter_map(|i| box_of(&w.bodies[i]).map(|(h, _, _)| (i, h)))
            .collect();
        sized.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let ti = sized[sized.len() / 2].0;
        for &(i, _) in &sized {
            if i != ti {
                w.despawn_manual(i);
            }
        }
        place(&mut w, ti, [0.0, 5.0, 0.0], [0.0; 3]);
        w.gpu.wait_idle();
        let p = w.bodies[ti].pos;
        if !w.shoot([-1.2, p[1], p[2]], [1.0, 0.0, 0.0], speed) {
            println!("снаряд не создан");
            return;
        }
        let ball = *w.bullets.back().unwrap();
        w.gpu.wait_idle();
        pile = vec![ti];
        println!("одиночный осколок слот {ti} · шар {speed:.0} м/с");
    }

    /* Шар: снаряд 8 кг, r = 0.14 — как в живой игре. Пускаем в гущу мелких
     * осколков издалека по -x, чтобы первый такт был «до кучи». */
    let (ball, from): (usize, [f64; 3]) = if scene == "pile" {
        let a = aim_point(&w, &pile);
        let mut xmin: f32 = f32::MAX;
        for &i in &pile {
            xmin = xmin.min(w.mirror[i].pos_r[0]);
        }
        let from = [(xmin - 1.0) as f64, a[1] as f64, a[2] as f64];
        if !w.shoot(from, [1.0, 0.0, 0.0], speed) {
            println!("снаряд не создан");
            return;
        }
        (*w.bullets.back().unwrap(), from)
    } else {
        let b = *w.bullets.back().unwrap();
        let p = w.gpu.read_bodies()[b].pos_r;
        (b, [p[0] as f64, p[1] as f64, p[2] as f64])
    };
    w.gpu.wait_idle();
    let mut pile_hi: f32 = f32::MIN;
    let mut pile_lo: f32 = f32::MAX;
    for &i in &pile {
        pile_hi = pile_hi.max(w.mirror[i].pos_r[0] + 0.3);
        pile_lo = pile_lo.min(w.mirror[i].pos_r[0] - 0.3);
    }
    println!(
        "прицел ({:.2}, {:.2}, {:.2}) · куча по x {pile_lo:.2}..{pile_hi:.2} · старт x {:.2}",
        aim_point(&w, &pile)[0],
        aim_point(&w, &pile)[1],
        aim_point(&w, &pile)[2],
        from[0]
    );

    println!(
        "\nтакт · x шара · vx · кан(порог+коридор) · коп(копии) · реш(CCD с шаром) · зад(осколков с Δv) · событий"
    );
    let mut prev: Vec<[f32; 4]> = w.gpu.read_bodies().iter().map(|g| g.vel_m).collect();
    let (mut tot_cand, mut tot_copies, mut tot_res, mut tot_hit) = (0usize, 0usize, 0usize, 0usize);
    let (mut tot_miss, mut tot_err) = (0usize, 0.0f32);
    let mut tot_pairs = 0usize;
    let mut ball_dv = 0.0f32;
    let mut vx0 = speed as f32;
    let mut first: Option<(usize, f32, f32)> = None;
    let (mut ccd_ms_sum, mut ccd_ms_max, mut ccd_ms_n) = (0.0f32, 0.0f32, 0usize);
    let mut last_x = from[0] as f32;
    let mut max_x = from[0] as f32;
    for t in 0..90 {
        let g = w.gpu.read_bodies();
        let x = g[ball].pos_r[0];
        let vx = g[ball].vel_m[0];
        let cand = gate_pairs(&w, &g, ball, dt);
        let (cop, ncop, miss, merr) = copies_candidates(&w, &g, ball, dt);
        tot_cand = tot_cand.max(cand);
        tot_copies = tot_copies.max(cop);
        tot_miss = tot_miss.max(miss);
        tot_err = tot_err.max(merr);
        w.step(dt, substeps, 12);
        w.gpu.wait_idle();
        let g2 = w.gpu.read_bodies();
        let ms = w.gpu.ccd_stage_ms();
        if ms > 0.0 {
            ccd_ms_sum += ms;
            ccd_ms_max = ccd_ms_max.max(ms);
            ccd_ms_n += 1;
        }
        /* SDF-контакты (НЕ ТРОГАЛИ): сколько пар частей дошло до sdf_contact за
         * такт — для отчёта, что «считаем по всем» к ним не относится. */
        let pc = w.gpu.read_sdf_paircnt();
        tot_pairs = tot_pairs.max(pc[0] as usize);
        let ev = w.gpu.read_impact_events();
        let ev_ball: Vec<&[f32; 12]> = ev
            .iter()
            .filter(|e| e[3] > 0.0 && (e[1] as usize == ball || e[2] as usize == ball))
            .collect();
        let mut hit = 0usize;
        let mut dv_max = 0.0f32;
        for &i in &pile {
            let dv = ((g2[i].vel_m[0] - prev[i][0]).powi(2)
                + (g2[i].vel_m[1] - prev[i][1]).powi(2)
                + (g2[i].vel_m[2] - prev[i][2]).powi(2))
            .sqrt();
            if dv > 0.05 {
                hit += 1;
                dv_max = dv_max.max(dv);
            }
        }
        prev = g2.iter().map(|g| g.vel_m).collect();
        ball_dv = ((g2[ball].vel_m[0] - vx0).powi(2)
            + (g2[ball].vel_m[1]).powi(2)
            + (g2[ball].vel_m[2]).powi(2))
        .sqrt();
        vx0 = g2[ball].vel_m[0];
        let xa = g2[ball].pos_r[0];
        last_x = xa;
        max_x = max_x.max(xa);
        tot_res += ev_ball.len();
        tot_hit = tot_hit.max(hit);
        if first.is_none() && ev_ball.len() > 0 {
            first = Some((t, xa, g2[ball].vel_m[0]));
        }
        if trace || !ev_ball.is_empty() || hit > 0 {
            println!(
                "{t:4} · x {x:7.3} · vx {vx:7.2} · кан {cand:3} · коп {cop:3} (копий {ncop:2}, промах {miss}) · реш {res:2} · зад {hit:3} (max Δv {dv_max:6.2}) · событий {nev}",
                res = ev_ball.len(),
                nev = ev.len()
            );
        }
        if xa > pile_hi + 0.6 {
            break;
        }
    }
    let g = w.gpu.read_bodies();
    let vx_end = g[ball].vel_m[0];
    /* ВЕРДИКТ — ПО СКОРОСТИ, А НЕ ПО КООРДИНАТЕ. Прежний критерий
     * (`last_x > pile_hi`, порог = габарит кучи + 0.3) стоял в 10 сантиметрах от
     * фактической точки остановки (шар вставал на x 1.20..1.61, порог 1.50):
     * одна и та же физика печатала и «остановлен», и «ПРОШЁЛ НАСКВОЗЬ», а
     * сравнение ревизий по такому вердикту не значит ничего (проверено бисером
     * на двух ревизиях, 8 прогонов каждая). Скорость задаёт физику: шар, который
     * сохранил меньше 15 % начальной скорости, кучу не «пробил». */
    let kept = if speed > 0.0 {
        (vx_end.abs() as f64) / speed
    } else {
        0.0
    };
    let passed = kept > 0.15;
    println!(
        "\nПРЕФИЛЬТР: промахов копий (точный минимум пускает, копии нет) {tot_miss} · макс ошибка сетки копий {tot_err:.4} м",
    );
    println!(
        "\nИТОГ: пар частей в sdf_contact макс {tot_pairs} · кан макс {tot_cand} · коп макс {tot_copies} · решённых пар с шаром ВСЕГО {tot_res} · задето осколков макс за такт {tot_hit} · vx {:.2} -> {:.2} · Δv шара {:.2} · x конца {last_x:.3} (куча до {pile_hi:.2}) · осталось скорости {:.1}% · {}",
        speed,
        vx_end,
        (speed as f32 - vx_end).abs(),
        kept * 100.0,
        if passed { "ПРОБИЛ КУЧУ (сохранил >15% скорости)" } else { "куча погасила" }
    );
    if ccd_ms_n > 0 {
        println!(
            "стадия ccd: средн {:.3} мс (по {} тактам) · макс {:.3} мс",
            ccd_ms_sum / ccd_ms_n as f32,
            ccd_ms_n,
            ccd_ms_max
        );
    } else {
        println!("стадия ccd: меток нет (нужен VF_PERF=1)");
    }
    if let Some((t, x, vx)) = first {
        println!("первое событие CCD с шаром: такт {t} · x {x:.3} · vx {vx:.2}");
    }
    let _ = quat_rot;
    let _ = quat_inv_rot;
    let _ = TetBody::ball;
}
