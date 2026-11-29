// КАТИТСЯ ПРОТИВ ЛЕТИТ и НИЗ ПРОТИВ ВЕРХА: куда уходит энергия удара шара по
// осколку, стоящему на полу.
//
// Сцена одна на прогон: плита раздроблена до осколков, куча УЛЕГЛАСЬ (осколки
// спят), шар пускается в САМЫЙ ПРАВЫЙ осколок с чистой дорогой:
//   roll — центр шара на высоте радиуса (шар катится по полу, пол в контакте);
//   fly  — центр шара на высоте точки прицела (пола в контакте нет).
// Прицел (VF_AIM) выбирает долю высоты материала:
//   low  — 0.15 высоты (низ осколка, у пола);
//   high — 0.85 высоты (верх);
//   mid  — 0.50.
//
// Такт = ОДИН кусок (VF_SUB=1 по умолчанию) и мелкий dt, поэтому список
// контактов, прочитанный после такта, — ровно тот, по которому считал
// impact.comp; энергии считаются от скоростей ДО солвера по той же формуле,
// что в нём: e = 0.5·mu·vn², mu = 1/(1/m_a + 1/m_b).
//
//   VF_SHADERS=$PWD/shaders/spv-out cargo run --release --example probe_roll_impact
//   VF_SPEEDS=5,10,20,26   VF_MODE=roll|fly|both   VF_AIM=low|high|mid
//   VF_DT=0.00625 VF_SUB=1 VF_IT=16 VF_SETTLE=400
//   VF_TRACE=0 — только итог
//   VF_VTRACE=1 — каждый такт: поза/скорость шара, ВСЕ контакты шара и цели,
//                 кольцо событий раскола целиком, флаг сна цели
//   VF_FRACTURE=1 — раскол включён (по умолчанию ВЫКЛЮЧЕН: с ним цель исчезает
//                 посреди замера). Приёмка «раскалывается/нет» — с 1.
//   VF_KIND=bullet|target — тип снаряда: в игре это Bullet (по умолчанию).
use voxelforge_world::ccd::{quat_inv_rot, quat_rot};
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::{find_shaders, FRACTURE_ENERGY};
use voxelforge_world::tet::TetBody;

const BALL_R: f32 = 0.14;
const BALL_M: f64 = 8.0;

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

/// Значение поля тела (метры) в мировой точке; None — точка вне блока поля.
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

/// Габарит ЗАНЯТЫХ узлов поля в мире и точка прицела.
struct Solid {
    aim: [f32; 3],
    x_lo: f32,
    x_hi: f32,
    y_lo: f32,
    y_hi: f32,
    nodes: usize,
    /// Занятые узлы в нижней полосе (первые 20 % высоты материала).
    low_nodes: usize,
    low_neg_min: f32,
}

fn solid(b: &LiveBody) -> Option<Solid> {
    let f = b.sdf.as_ref()?;
    let (nx, ny, nz) = (f.dims[0], f.dims[1], f.dims[2]);
    let q = [b.quat[0] as f32, b.quat[1] as f32, b.quat[2] as f32, b.quat[3] as f32];
    let pos = [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32];
    let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
    let (mut clo, mut chi) = ([f32::MAX; 3], [f32::MIN; 3]);
    let mut nodes = 0usize;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if f.val[(z * ny + y) * nx + x] >= 0.0 {
                    continue;
                }
                nodes += 1;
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
    if lo[0] > hi[0] {
        return None;
    }
    /* Колонка (y, z) с максимумом занятых узлов вдоль x — прицел по x. */
    use std::collections::HashMap;
    let mut col: HashMap<(i32, i32), (usize, f32, f32)> = HashMap::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let v = f.val[(z * ny + y) * nx + x];
                if v >= 0.0 {
                    continue;
                }
                let lx = b.sdf_shift[0] + (f.lo[0] + x as i32) as f32 * f.step;
                let lw = quat_rot(q, [lx, 0.0, 0.0]);
                let e = col
                    .entry(((f.lo[1] + y as i32), (f.lo[2] + z as i32)))
                    .or_insert((0, f32::MAX, f32::MIN));
                e.0 += 1;
                e.1 = e.1.min(lw[0]);
                e.2 = e.2.max(lw[0]);
            }
        }
    }
    let mut best = ((0, 0), (0usize, 0.0f32, 0.0f32));
    for (k, v) in &col {
        if v.0 > best.1 .0 {
            best = (*k, *v);
        }
    }
    let ((cy, cz), (_, cmin, cmax)) = best;
    /* Нижняя полоса материала: сколько узлов и самое «глубокое» значение поля
     * (проверка гипотезы «поле подрезано полом»). */
    let y_lo_w = clo[1] + pos[1];
    let y_hi_w = chi[1] + pos[1];
    let band = y_lo_w + 0.2 * (y_hi_w - y_lo_w);
    let mut low_nodes = 0usize;
    let mut low_neg_min = 0.0f32;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let v = f.val[(z * ny + y) * nx + x];
                if v >= 0.0 {
                    continue;
                }
                let wy = b.sdf_shift[1] + (f.lo[1] + y as i32) as f32 * f.step + pos[1];
                if wy <= band {
                    low_nodes += 1;
                    low_neg_min = low_neg_min.min(v);
                }
            }
        }
    }
    Some(Solid {
        aim: [
            0.5 * (cmin + cmax) + pos[0],
            b.sdf_shift[1] + cy as f32 * f.step + pos[1],
            b.sdf_shift[2] + cz as f32 * f.step + pos[2],
        ],
        x_lo: clo[0] + pos[0],
        x_hi: chi[0] + pos[0],
        y_lo: y_lo_w,
        y_hi: y_hi_w,
        nodes,
        low_nodes,
        low_neg_min: low_neg_min * f.step,
    })
}

/// Мировой AABB по ТЕТАМ тела (для проверки «дорога пуста» и для ожидаемого
/// габарита пары). Поле шире тетов на несколько шагов, поэтому габарит грубый —
/// для коридора этого достаточно, он берётся с запасом.
fn tet_aabb(b: &LiveBody) -> Option<([f32; 3], [f32; 3])> {
    if b.tets.is_empty() {
        return None;
    }
    let q = [b.quat[0] as f32, b.quat[1] as f32, b.quat[2] as f32, b.quat[3] as f32];
    let pos = [b.pos[0] as f32, b.pos[1] as f32, b.pos[2] as f32];
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in &b.tets {
        for k in 0..4 {
            let v = [t.v[k].0 as f32, t.v[k].1 as f32, t.v[k].2 as f32];
            let w = quat_rot(q, v);
            for a in 0..3 {
                lo[a] = lo[a].min(w[a] + pos[a]);
                hi[a] = hi[a].max(w[a] + pos[a]);
            }
        }
    }
    Some((lo, hi))
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let envb = |k: &str, d: bool| {
        std::env::var(k)
            .ok()
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(d)
    };
    let speeds: Vec<f64> = std::env::var("VF_SPEEDS")
        .unwrap_or_else(|_| "5,10,20,26".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let mode_env = std::env::var("VF_MODE").unwrap_or_else(|_| "both".into());
    let modes: Vec<&str> = match mode_env.as_str() {
        "roll" => vec!["roll"],
        "fly" => vec!["fly"],
        _ => vec!["roll", "fly"],
    };
    let aim_env = std::env::var("VF_AIM").unwrap_or_else(|_| "low".into());
    let aims: Vec<&str> = match aim_env.as_str() {
        "low" => vec!["low"],
        "high" => vec!["high"],
        "mid" => vec!["mid"],
        _ => vec!["low", "high"],
    };
    let trace = std::env::var("VF_TRACE").map(|v| v != "0").unwrap_or(true);
    let vtrace = envb("VF_VTRACE", false);
    let park = envb("VF_PARK", true);
    let restore = envb("VF_RESTORE", true);
    let fracture = envb("VF_FRACTURE", false);
    let kind = match std::env::var("VF_KIND").unwrap_or_else(|_| "bullet".into()).as_str() {
        "target" | "body" => Kind::Target,
        _ => Kind::Bullet,
    };
    let settle: usize = std::env::var("VF_SETTLE").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let dt: f32 = envf("VF_DT", 0.00625);
    let sub: u32 = envf("VF_SUB", 1.0) as u32;
    let it: u32 = envf("VF_IT", 16.0) as u32;

    println!(
        "порог раскола {FRACTURE_ENERGY} Дж · шар r {BALL_R} м, m {BALL_M} кг · \
         dt {dt} · подшагов {sub} · итераций {it} · усадка {settle} тактов · \
         раскол {fracture} · снаряд {kind:?}"
    );

    for mode in &modes {
        for aim in &aims {
            for &speed in &speeds {
                /* Сцена заново на каждую скорость: прогон с расколом меняет кучу,
                 * а нам нужны сравнимые числа. */
                let mut w = Live::new(&sh);
                w.set_fracture(fracture);
                /* VF_MU=<мю> — трение сцены (по умолчанию 0.45, как в живой
                 * игре): проверка «трение пола съедает скорость шара до удара»
                 * без правок солвера. */
                if let Some(m) = std::env::var("VF_MU").ok().and_then(|v| v.parse::<f32>().ok()) {
                    w.params.friction = m;
                    w.gpu.params.friction = m;
                }
                let alive0 = build_shards(&mut w);
                sync_mirror(&mut w);
                /* Цель — САМЫЙ ПРАВЫЙ осколок с материалом: дорога к нему пуста. */
                let mut best: Option<(usize, Solid)> = None;
                for &i in &alive0 {
                    if !w.bodies[i].alive || w.bodies[i].kind != Kind::Shard {
                        continue;
                    }
                    let Some(s) = solid(&w.bodies[i]) else { continue };
                    if s.nodes < 60 {
                        continue;
                    }
                    if best.as_ref().map(|(_, b)| s.x_hi > b.x_hi).unwrap_or(true) {
                        best = Some((i, s));
                    }
                }
                let Some((target, mut s)) = best else {
                    println!("{mode:5} {aim:4} {speed:5.1} · подходящего осколка нет");
                    continue;
                };
                let lift: f32 = envf("VF_LIFT", 0.0);
                let mut slept0 = w.mirror[target].misc[1] > 0.5;
                /* ДОРОГА: остальные осколки — на «стоянку» (вниз, спят).
                 * Иначе шар бьёт не цель, а первый осколок на пути, и все числа
                 * относятся к чужому удару: в живой игре выстрел идёт в осколок
                 * с чистой дорогой. VF_PARK=0 — прежнее поведение (куча цела). */
                if park {
                    let mut wl: Vec<(usize, voxelforge_world::sim::GpuBody)> = Vec::new();
                    let mut parked = 0usize;
                    for &i in &alive0 {
                        if i == target || !w.bodies[i].alive {
                            continue;
                        }
                        if let Some(mut g) = w.mirror.get(i).copied() {
                            g.pos_r = [0.0, -400.0 - 0.01 * i as f32, 0.0, g.pos_r[3]];
                            g.prev_pos_r = g.pos_r;
                            g.vel_m = [0.0, 0.0, 0.0, g.vel_m[3]];
                            g.ang_i = [0.0, 0.0, 0.0, g.ang_i[3]];
                            g.misc[1] = 1.0;
                            g.misc[0] = 0.0;
                            w.bodies[i].pos = [0.0, -400.0 - 0.01 * i as f64, 0.0];
                            w.bodies[i].vel = [0.0; 3];
                            w.mirror[i] = g;
                            wl.push((i, g));
                            parked += 1;
                        }
                    }
                    w.gpu.write_slots(&wl);
                    sync_mirror(&mut w);
                    if trace || vtrace {
                        println!("  на стоянку убрано осколков: {parked}");
                    }
                }
                /* ПОДЪЁМ ЦЕЛИ (VF_LIFT>0): осколок переносится в воздух — это
                 * колонка «пола нет»: ни цель, ни шар пола не касаются. Поза
                 * ставится и в зеркало, и в GPU, иначе симуляция её не увидит. */
                if lift != 0.0 {
                    if let Some(mut g) = w.mirror.get(target).copied() {
                        g.pos_r[1] += lift;
                        g.prev_pos_r[1] += lift;
                        g.vel_m = [0.0, 0.0, 0.0, g.vel_m[3]];
                        g.ang_i = [0.0, 0.0, 0.0, g.ang_i[3]];
                        w.bodies[target].pos[1] += lift as f64;
                        w.bodies[target].vel = [0.0; 3];
                        w.mirror[target] = g;
                        w.gpu.write_slots(&[(target, g)]);
                    }
                    sync_mirror(&mut w);
                    if let Some(s2) = solid(&w.bodies[target]) {
                        s = s2;
                    }
                }
                /* УСАДКА — ПОСЛЕ стоянки: в куче усадка идёт через atomicAdd в
                 * контактах и НЕДЕТЕРМИНИРОВАНА, поэтому каждая скорость била
                 * по своему осколку (замер: при одном и том же коде нормаль
                 * пары выходила то -0.98, то -0.42, а энергия 2606 против 64
                 * Дж). Оставшись одна цель + пол, усадка детерминирована и
                 * вдесятеро дешевле; VF_PARK=0 сохраняет прежний порядок. */
                {
                    let mut asleep = 0usize;
                    for t in 0..settle {
                        w.step(dt, sub, it);
                        if t % 100 == 99 {
                            sync_mirror(&mut w);
                            asleep = alive0
                                .iter()
                                .filter(|&&i| w.bodies[i].alive && w.mirror[i].misc[1] > 0.5)
                                .count();
                            if trace {
                                println!(
                                    "  усадка {t:4}: живых {} · спят {asleep}/{}",
                                    alive0.iter().filter(|&&i| w.bodies[i].alive).count(),
                                    alive0.len()
                                );
                            }
                        }
                    }
                    sync_mirror(&mut w);
                    if let Some(s2) = solid(&w.bodies[target]) {
                        s = s2;
                    }
                    slept0 = w.mirror[target].misc[1] > 0.5;
                }
                let h = s.y_hi - s.y_lo;
                let frac = match *aim {
                    "low" => 0.15,
                    "high" => 0.85,
                    _ => 0.5,
                };
                let aim_y = s.y_lo + frac * h;
                let from_x = s.x_hi + 0.45;
                let ball_y = if *mode == "roll" { BALL_R + 0.003 } else { aim_y };
                /* Коридор подлёта: что ещё стоит на пути шара (до стоянки). */
                let mut blockers: Vec<(usize, Kind, f32, f32)> = Vec::new();
                for &i in &alive0 {
                    if i == target || !w.bodies[i].alive {
                        continue;
                    }
                    let Some((blo, bhi)) = tet_aabb(&w.bodies[i]) else { continue };
                    let hit_x = bhi[0] > s.x_hi - 0.02 && blo[0] < from_x;
                    let hit_y = bhi[1] > ball_y - BALL_R && blo[1] < ball_y + BALL_R;
                    let hit_z = bhi[2] > s.aim[2] - BALL_R && blo[2] < s.aim[2] + BALL_R;
                    if hit_x && hit_y && hit_z {
                        blockers.push((i, w.bodies[i].kind, blo[0], bhi[0]));
                    }
                }
                println!(
                    "\n{mode} · цель {aim} · {speed:5.1} м/с · осколок {target}: узлов {} \
                     (низ {:.0} %), x [{:.3},{:.3}]· y [{:.3},{:.3}] · поле в низу ≥ {:.3} м · \
                     спит {slept0} · масса {:.2} кг · подъём {lift:.2} · шар y {ball_y:.3} · \
                     дорога {}",
                    s.nodes,
                    100.0 * s.low_nodes as f32 / s.nodes.max(1) as f32,
                    s.x_lo,
                    s.x_hi,
                    s.y_lo,
                    s.y_hi,
                    s.low_neg_min,
                    w.bodies[target].mass,
                    if blockers.is_empty() {
                        "чиста".to_string()
                    } else {
                        format!("занята {blockers:?}")
                    }
                );
                if trace || vtrace {
                    println!(
                        "  такт | шар x    y     vx     vy  | пол ост | оск n(x,y,z)        pen     | \
                         vn     эн Дж  | порог | оск vx   сон | трещ"
                    );
                }
                /* СЛЕПОК ЦЕЛИ до выстрела: после прогона поза/скорость/сон
                 * возвращаются, чтобы следующая скорость била по ТОЙ ЖЕ
                 * геометрии. Иначе каждая скорость — новая усадка кучи
                 * (atomicAdd в контактах), и «стало лучше» не отличить от
                 * «осколок другой». VF_RESTORE=0 — не возвращать. */
                let tgt0 = w.mirror[target];
                let tb = TetBody::ball([0.0, 0.0, 0.0], BALL_R, 0);
                let Some(slot) = w.spawn_tet(
                    &tb,
                    [from_x as f64, ball_y as f64, s.aim[2] as f64],
                    [-(speed), 0.0, 0.0],
                    kind,
                ) else {
                    println!("{speed:5.1} · шар не создан");
                    continue;
                };
                w.bodies[slot].mass = BALL_M;
                let mut gb = w.gpu.read_bodies()[slot];
                gb.vel_m[3] = 1.0 / BALL_M as f32;
                gb.misc[2] = 1.0 / BALL_M as f32;
                w.gpu.write_slots(&[(slot, gb)]);
                sync_mirror(&mut w);
                let cracks0 = w.cracks;
                let tvel0 = w.bodies[target].vel;
                let slept_at_hit = w.mirror[target].misc[1] > 0.5;

                let nsteps = 200usize.min(((0.60 / (speed as f32 * dt)) as usize) + 40);
                let (mut floor_ticks, mut hit_ticks) = (0usize, 0usize);
                let (mut max_vn, mut max_e) = (0.0f32, 0.0f32);
                let mut hit = false;
                let mut ring_e = 0.0f32;
                let mut ring_n = 0usize;
                let mut ccd_n = 0usize;
                /* Пар тел в широком проходе — цена стадии контактов: одна
                 * рабочая группа на пару. Растёт от запаса AABB на путь. */
                let mut pair_max = 0u32;
                let mut pair_drop = 0u32;
                let mut woke = false;
                for t in 0..nsteps {
                    let v0 = w.gpu.read_bodies();
                    let (bvx, bvy, bvz) = (
                        v0[slot].vel_m[0],
                        v0[slot].vel_m[1],
                        v0[slot].vel_m[2],
                    );
                    let (tvx, tvy, tvz) = (
                        v0[target].vel_m[0],
                        v0[target].vel_m[1],
                        v0[target].vel_m[2],
                    );
                    let tim = v0[target].vel_m[3];
                    w.step(dt, sub, it);
                    let snap = w.gpu.read_bodies();
                    let cs = w.gpu.read_contacts();
                    let imp = w.gpu.read_impact();
                    let ev = w.gpu.read_impact_events();
                    let pcnt = w.gpu.read_sdf_paircnt();
                    pair_max = pair_max.max(pcnt.first().copied().unwrap_or(0));
                    pair_drop = pair_drop.max(pcnt.get(1).copied().unwrap_or(0));
                    if vtrace {
                        let ri = imp.get(slot).copied().unwrap_or([0.0; 8]);
                        let rt = imp.get(target).copied().unwrap_or([0.0; 8]);
                        println!(
                            "      imp шар {:.1} (партнёр {:.0}) · imp цель {:.1} (партнёр {:.0}) · \
                             событий {} · трещин {}",
                            ri[0],
                            ri[1],
                            rt[0],
                            rt[1],
                            ev.len(),
                            w.cracks - cracks0
                        );
                    }
                    /* mu как в impact.comp: у спящей цели обратная масса 0. */
                    let mu = if tim > 0.0 {
                        1.0 / (1.0 / BALL_M as f32 + tim)
                    } else {
                        1.0 / (1.0 / BALL_M as f32)
                    };
                    let b = &snap[slot];
                    let floor_n = cs[slot].iter().filter(|c| c.other < 0).count();
                    let mut hit_n = 0;
                    let mut nrm = [0.0f32; 3];
                    let mut pen = 0.0f32;
                    let mut vn = 0.0f32;
                    for c in &cs[slot] {
                        if c.other == target as i32 {
                            hit_n += 1;
                            let rel = [bvx - tvx, bvy - tvy, bvz - tvz];
                            let d =
                                (rel[0] * c.n[0] + rel[1] * c.n[1] + rel[2] * c.n[2]).abs();
                            if d > vn {
                                vn = d;
                                nrm = c.n;
                                pen = c.pen;
                            }
                        }
                    }
                    /* Цель может смотреть на шар своей половиной контакта. */
                    let mut tgt_n = 0;
                    for c in &cs[target] {
                        if c.other == slot as i32 {
                            tgt_n += 1;
                            let rel = [bvx - tvx, bvy - tvy, bvz - tvz];
                            let d =
                                (rel[0] * c.n[0] + rel[1] * c.n[1] + rel[2] * c.n[2]).abs();
                            if d > vn {
                                vn = d;
                                nrm = c.n;
                                pen = c.pen;
                            }
                        }
                    }
                    if floor_n > 0 {
                        floor_ticks += 1;
                    }
                    if hit_n > 0 || tgt_n > 0 {
                        hit = true;
                        hit_ticks += 1;
                    }
                    let e = 0.5 * mu * vn * vn;
                    if (hit_n > 0 || tgt_n > 0) && e > max_e {
                        max_e = e;
                        max_vn = vn;
                    }
                    let e_imp = imp.get(slot).map(|r| r[0]).unwrap_or(0.0);
                    for r in &ev {
                        if r[3] > 0.0 {
                            ccd_n += 1;
                        }
                        if (r[1] as usize == slot && r[2] as i32 == target as i32)
                            || (r[1] as usize == target && r[2] as i32 == slot as i32)
                        {
                            ring_n += 1;
                            ring_e = ring_e.max(r[0]);
                        }
                    }
                    let asleep = snap[target].misc[1] > 0.5;
                    if slept_at_hit && !asleep {
                        woke = true;
                    }
                    if vtrace {
                        let ball_cs: Vec<String> = cs[slot]
                            .iter()
                            .map(|c| {
                                format!(
                                    "{}:{:.3}({:.2},{:.2},{:.2})",
                                    c.other, c.pen, c.n[0], c.n[1], c.n[2]
                                )
                            })
                            .collect();
                        let tgt_cs: Vec<i32> = cs[target].iter().map(|c| c.other).collect();
                        let who: Vec<usize> = (0..cs.len())
                            .filter(|&k| cs[k].iter().any(|c| c.other == slot as i32))
                            .collect();
                        let evs: Vec<String> = ev
                            .iter()
                            .map(|r| {
                                format!("e{:.0}/{}/{}/{:.3}", r[0], r[1], r[2], r[3])
                            })
                            .collect();
                        println!(
                            "  {t:4} | b[{:.2},{:.2},{:.2}] v[{bvx:6.2},{bvy:6.2},{bvz:6.2}] im {:.3} \
                             misc {:.2}/{:.2} | tgt sleep {:>3} v[{tvx:6.2},{tvy:6.2}] im {:.3} \
                             misc {:.2}/{:.2} pos y {:.3} | к шар {:?} к цели {:?} кто {:?} | \
                             ev {evs:?}",
                            b.pos_r[0],
                            b.pos_r[1],
                            b.pos_r[2],
                            b.vel_m[3],
                            b.misc[0],
                            b.misc[1],
                            snap[target].pos_r[0],
                            snap[target].vel_m[3],
                            snap[target].misc[0],
                            snap[target].misc[1],
                            snap[target].pos_r[1],
                            ball_cs,
                            tgt_cs,
                            who,
                        );
                    } else if trace && (hit_n > 0 || tgt_n > 0 || e_imp > 0.0 || !ev.is_empty())
                    {
                        println!(
                            "  {t:4} | {:6.3} {:5.3} {:6.2} {:6.2} | {floor_n:3} {hit_n:3} | \
                             {:5.2} {:5.2} {:5.2} {:8.4} | {:6.2} {:8.1} | {:5} | \
                             {:6.2} {:>3} | {}",
                            b.pos_r[0],
                            b.pos_r[1],
                            b.vel_m[0],
                            b.vel_m[1],
                            nrm[0],
                            nrm[1],
                            nrm[2],
                            pen,
                            vn,
                            e,
                            if e >= FRACTURE_ENERGY { "да" } else { "нет" },
                            snap[target].vel_m[0],
                            if asleep { "да" } else { "нет" },
                            w.cracks - cracks0,
                        );
                    }
                }
                sync_mirror(&mut w);
                let cracks = w.cracks - cracks0;
                let tf = &w.bodies[target];
                let dv = ((tf.vel[0] - tvel0[0]).powi(2)
                    + (tf.vel[1] - tvel0[1]).powi(2)
                    + (tf.vel[2] - tvel0[2]).powi(2))
                .sqrt();
                let field_here =
                    field_at(tf, [tf.pos[0] as f32, tf.pos[1] as f32, tf.pos[2] as f32]);
                println!(
                    "  ИТОГ {mode} {aim} {speed:5.1} м/с: попадание {hit} · пол {floor_ticks} так · \
                     осколок {hit_ticks} так · vn max {max_vn:6.2} · энергия {max_e:8.1} Дж \
                     (порог {FRACTURE_ENERGY}) · кольцо {ring_e:7.1} ({ring_n} соб) · ccd {ccd_n} · \
                     пар max {pair_max} (дроп {pair_drop}) · \
                     спит был {slept_at_hit} · проснулся {woke} · Δv {dv:5.2} · трещин {cracks} · \
                     поле в центре {:?}",
                    field_here.map(|v| (v * 1000.0).round() / 1000.0)
                );
                /* Шар — «на стоянку» (как неиспользуемые слоты в scene_plate):
                 * вниз, скорость ноль, спит. */
                if let Some(mut g) = w.mirror.get(slot).copied() {
                    g.pos_r = [0.0, -400.0, 0.0, g.pos_r[3]];
                    g.vel_m = [0.0, 0.0, 0.0, g.vel_m[3]];
                    g.ang_i = [0.0, 0.0, 0.0, g.ang_i[3]];
                    g.misc[1] = 1.0;
                    w.gpu.write_slots(&[(slot, g)]);
                    w.mirror[slot] = g;
                }
                w.bodies[slot].alive = false;
                /* Вернуть цель в исходную позу и сон — та же геометрия для
                 * следующей скорости. Пишем и зеркало, и CPU-тело: `solid()`
                 * следующего прогона читает позу из `w.bodies`. */
                if restore {
                    w.mirror[target] = tgt0;
                    w.gpu.write_slots(&[(target, tgt0)]);
                    w.bodies[target].pos = [
                        tgt0.pos_r[0] as f64,
                        tgt0.pos_r[1] as f64,
                        tgt0.pos_r[2] as f64,
                    ];
                    w.bodies[target].vel = [
                        tgt0.vel_m[0] as f64,
                        tgt0.vel_m[1] as f64,
                        tgt0.vel_m[2] as f64,
                    ];
                    w.bodies[target].quat = [
                        tgt0.quat[0] as f64,
                        tgt0.quat[1] as f64,
                        tgt0.quat[2] as f64,
                        tgt0.quat[3] as f64,
                    ];
                    sync_mirror(&mut w);
                }
            }
        }
    }
}
