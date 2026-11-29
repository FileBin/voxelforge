// Объём и РАСКЛАДКА работы `sdf_contact` — по парам и по потокам.
//
//   VF_PERF=1 PROBE_TARGETS=55,78,104 PROBE_SHOTS=4 PROBE_TICKS=12 \
//     cargo run --release -p voxelforge-refsim --example probe_sdf_work
//
// Сцена — та же, что у `probe_sdf_many` (дробим крупнейшее тело до цели,
// четыре выстрела, шаги 1/20 с). Числа, которые печатаются, СЧИТАЮТСЯ ПО ТОЙ
// ЖЕ АРИФМЕТИКЕ, что в `sdf_contact.comp` (f32, тот же порядок операций): для
// каждой пары-части повторяется её бокс-пересечение и перебор узлов, и
// считается, сколько узлов дошло до какой ветки и сколько выборок поля
// (по 8 узлов на трилинейную выборку) из этого выходит.
//
// Зачем: у стадии нет своего счётчика, а «мс» без разложения не говорит, что
// именно чинить — перебор пустых узлов, градиенты на кандидатах или
// манифест, который делает ОДИН поток пары, пока 63 стоят.
use voxelforge_world::live::{Kind, Live, MIN_TETS};
use voxelforge_world::sim::find_shaders;

fn qrot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let (w, u) = (q[0], [q[1], q[2], q[3]]);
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

fn qinv_rot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    qrot([q[0], -q[1], -q[2], -q[3]], v)
}

#[derive(Default, Clone, Copy)]
struct Work {
    /// узлов в пересечении боксов (сколько потоков × кусков обходит)
    nodes: u64,
    /// выброшено: узел вне сетки партнёра
    out_grid: u64,
    /// выброшено: зазор >= маржи
    far: u64,
    /// «глубокий» узел — только центр пятна, без градиентов
    deep: u64,
    /// кандидатов: сюда пришли градиенты обоих полей (96 выборок)
    cand: u64,
    /// из кандидатов отброшено тестом opp (нормали не навстречу)
    opp_bad: u64,
    /// узлов в сумму перекрытия / в спекулятивные
    in_pts: u64,
    sp_pts: u64,
    /// выборок поля-узлов (at_node), суммарно по паре — СТАРАЯ схема
    loads: u64,
    /// то же по НОВОЙ схеме: предфильтр 1 чтением и градиент из восьми узлов
    loads_new: u64,
    /// кандидатов, найденных перебором ПО СТРОКАМ (клип сетки партнёра)
    clip_cand: u64,
    /// сколько узлов клип вообще посетил
    clip_visits: u64,
    /// максимум выборок на поток (перекос внутри группы)
    lane_max: u64,
    lane_mean: f64,
}

fn scan_work(
    ds: &voxelforge_world::field::NodeField,
    dt: &voxelforge_world::field::NodeField,
    bs: &[f32; 4],
    qs: [f32; 4],
    shs: [f32; 3],
    bt: &[f32; 4],
    qt: [f32; 4],
    sht: [f32; 3],
    plo_s: [f32; 3],
    phi_s: [f32; 3],
    plo_t: [f32; 3],
    phi_t: [f32; 3],
    marg: f32,
    ax: [f32; 3],
    ay: [f32; 3],
    az: [f32; 3],
    ab: [f32; 3],
) -> Work {
    let mut w = Work::default();
    let ds_step = ds.step.min(dt.step);
    let node_to_world_s = |n: [f32; 3]| -> [f32; 3] {
        let p = [
            shs[0] + n[0] * ds.step,
            shs[1] + n[1] * ds.step,
            shs[2] + n[2] * ds.step,
        ];
        let r = qrot(qs, p);
        [r[0] + bs[0], r[1] + bs[1], r[2] + bs[2]]
    };
    let node_to_world_t = |n: [f32; 3]| -> [f32; 3] {
        let p = [
            sht[0] + n[0] * dt.step,
            sht[1] + n[1] * dt.step,
            sht[2] + n[2] * dt.step,
        ];
        let r = qrot(qt, p);
        [r[0] + bt[0], r[1] + bt[1], r[2] + bt[2]]
    };
    let world_to_node_s = |p: [f32; 3]| -> [f32; 3] {
        let r = qinv_rot(qs, [p[0] - bs[0], p[1] - bs[1], p[2] - bs[2]]);
        [
            (r[0] - shs[0]) / ds.step,
            (r[1] - shs[1]) / ds.step,
            (r[2] - shs[2]) / ds.step,
        ]
    };
    let world_to_node_t = |p: [f32; 3]| -> [f32; 3] {
        let r = qinv_rot(qt, [p[0] - bt[0], p[1] - bt[1], p[2] - bt[2]]);
        [
            (r[0] - sht[0]) / dt.step,
            (r[1] - sht[1]) / dt.step,
            (r[2] - sht[2]) / dt.step,
        ]
    };
    let tlo_i = [
        ds.lo[0] as f32,
        ds.lo[1] as f32,
        ds.lo[2] as f32,
    ];
    let thi_i = [
        (ds.lo[0] + ds.dims[0] as i32 - 1) as f32,
        (ds.lo[1] + ds.dims[1] as i32 - 1) as f32,
        (ds.lo[2] + ds.dims[2] as i32 - 1) as f32,
    ];
    let grid_t_lo = [
        dt.lo[0] as f32,
        dt.lo[1] as f32,
        dt.lo[2] as f32,
    ];
    let grid_t_hi = [
        (dt.lo[0] + dt.dims[0] as i32 - 1) as f32,
        (dt.lo[1] + dt.dims[1] as i32 - 1) as f32,
        (dt.lo[2] + dt.dims[2] as i32 - 1) as f32,
    ];
    let in_grid_t = |n: [f32; 3]| -> bool {
        n[0] >= grid_t_lo[0] - 1e-3
            && n[1] >= grid_t_lo[1] - 1e-3
            && n[2] >= grid_t_lo[2] - 1e-3
            && n[0] <= grid_t_hi[0] + 1e-3
            && n[1] <= grid_t_hi[1] + 1e-3
            && n[2] <= grid_t_hi[2] + 1e-3
    };

    /* AABB партнёра в мире — 8 углов его ЧАСТИ */
    let mut tlo = [f32::MAX; 3];
    let mut thi = [f32::MIN; 3];
    for c in 0..8 {
        let n = [
            if c & 1 != 0 { phi_t[0] } else { plo_t[0] },
            if c & 2 != 0 { phi_t[1] } else { plo_t[1] },
            if c & 4 != 0 { phi_t[2] } else { plo_t[2] },
        ];
        let p = node_to_world_t(n);
        for a in 0..3 {
            tlo[a] = tlo[a].min(p[a]);
            thi[a] = thi[a].max(p[a]);
        }
    }
    /* …и в систему узлов затравки */
    let mut slo = [f32::MAX; 3];
    let mut shi = [f32::MIN; 3];
    for c in 0..8 {
        let p = [
            if c & 1 != 0 { thi[0] } else { tlo[0] },
            if c & 2 != 0 { thi[1] } else { tlo[1] },
            if c & 4 != 0 { thi[2] } else { tlo[2] },
        ];
        let n = world_to_node_s(p);
        for a in 0..3 {
            slo[a] = slo[a].min(n[a]);
            shi[a] = shi[a].max(n[a]);
        }
    }
    let flo = [
        tlo_i[0].max(plo_s[0]),
        tlo_i[1].max(plo_s[1]),
        tlo_i[2].max(plo_s[2]),
    ];
    let fhi = [
        thi_i[0].min(phi_s[0]),
        thi_i[1].min(phi_s[1]),
        thi_i[2].min(phi_s[2]),
    ];
    let mp = marg / ds.step;
    let mut lo_i = [0i32; 3];
    let mut hi_i = [0i32; 3];
    for a in 0..3 {
        /* как в шейдере: ceil(max(...)) - 1e-3 и floor(min(...) + 1e-3) */
        lo_i[a] = ((slo[a] - mp).max(flo[a]) - 1e-3).ceil() as i32;
        hi_i[a] = ((shi[a] + mp).min(fhi[a]) + 1e-3).floor() as i32;
    }
    if lo_i[0] > hi_i[0] || lo_i[1] > hi_i[1] || lo_i[2] > hi_i[2] {
        return w;
    }
    let span = [
        (hi_i[0] - lo_i[0] + 1) as u64,
        (hi_i[1] - lo_i[1] + 1) as u64,
        (hi_i[2] - lo_i[2] + 1) as u64,
    ];
    let total = span[0] * span[1] * span[2];
    w.nodes = total;
    let per = ((total + 63) / 64).max(1);
    let mut lane_loads = [0u64; 64];

    for k in 0..total {
        let lane = (k / per).min(63) as usize;
        let mut cost = 1u64;
        let mut cost_new = 1u64;
        let nx = (k % span[0]) as i32 + lo_i[0];
        let ny = ((k / span[0]) % span[1]) as i32 + lo_i[1];
        let nz = (k / (span[0] * span[1])) as i32 + lo_i[2];
        let node = [nx, ny, nz];
        let fs = ds.at(node) * ds.step;
        let wp = node_to_world_s([node[0] as f32, node[1] as f32, node[2] as f32]);
        let nb0 = world_to_node_t(wp);
        if !in_grid_t(nb0) {
            w.out_grid += 1;
            lane_loads[lane] += cost;
            w.loads_new += cost_new;
            continue;
        }
        cost += 8;
        cost_new += 1; /* предфильтр ближайшим узлом */
        let ft = dt.sample(nb0) * dt.step;
        let gap0 = fs + ft;
        if gap0 >= marg || !gap0.is_finite() {
            w.far += 1;
            lane_loads[lane] += cost;
            w.loads_new += cost_new;
            continue;
        }
        if gap0 <= -ds.step {
            w.deep += 1;
            lane_loads[lane] += cost;
            w.loads_new += cost_new + 8; /* value+grad партнёра */
            continue;
        }
        /* кандидат: два градиента (6 выборок × 8 узлов каждый) */
        w.cand += 1;
        cost += 96;
        cost_new += 8 + 8; /* sample_grad партнёра (8) + затравки (8) */
        let g = |f: &voxelforge_world::field::NodeField, p: [f32; 3]| -> [f32; 3] {
            let h = 0.5f32;
            let gx = f.sample([p[0] + h, p[1], p[2]]) - f.sample([p[0] - h, p[1], p[2]]);
            let gy = f.sample([p[0], p[1] + h, p[2]]) - f.sample([p[0], p[1] - h, p[2]]);
            let gz = f.sample([p[0], p[1], p[2] + h]) - f.sample([p[0], p[1], p[2] - h]);
            let len = (gx * gx + gy * gy + gz * gz + 1e-9).sqrt();
            [gx / len, gy / len, gz / len]
        };
        let cga = qrot(qs, g(ds, [node[0] as f32, node[1] as f32, node[2] as f32]));
        let cgb = qrot(qt, g(dt, nb0));
        let opp = -(cga[0] * cgb[0] + cga[1] * cgb[1] + cga[2] * cgb[2]);
        if !(opp > 0.0) || !opp.is_finite() {
            w.opp_bad += 1;
            lane_loads[lane] += cost;
            continue;
        }
        if fs < 0.0 && ft < 0.0 {
            w.in_pts += 1;
        } else if fs.abs() <= ds.step && ft.abs() <= ds.step && gap0 < ds.step {
            w.sp_pts += 1;
        }
        lane_loads[lane] += cost;
        w.loads_new += cost_new;
    }
    /* ПРОВЕРКА КЛИПА СТРОКИ (та же арифметика, что в шейдере): сколько
     * кандидатов находит перебор по строкам против перебора по всему боксу.
     * Если числа расходятся — ошибка в клипе, а не в физике. */
    w.clip_cand = {
        let mut cnt = 0u64;
        let mut visits = 0u64;
        let rows = (hi_i[1] - lo_i[1] + 1) as i64 * (hi_i[2] - lo_i[2] + 1) as i64;
        let glo = [
            dt.lo[0] as f32 - 2e-3,
            dt.lo[1] as f32 - 2e-3,
            dt.lo[2] as f32 - 2e-3,
        ];
        let ghi = [
            (dt.lo[0] + dt.dims[0] as i32 - 1) as f32 + 2e-3,
            (dt.lo[1] + dt.dims[1] as i32 - 1) as f32 + 2e-3,
            (dt.lo[2] + dt.dims[2] as i32 - 1) as f32 + 2e-3,
        ];
        for r in 0..rows {
            let y = (lo_i[1] as i64 + r % (hi_i[1] - lo_i[1] + 1) as i64) as f32;
            let z = (lo_i[2] as i64 + r / (hi_i[1] - lo_i[1] + 1) as i64) as f32;
            let mut xlo = lo_i[0] as f32;
            let mut xhi = hi_i[0] as f32;
            let mut ok = true;
            let _cols = [ax, ay, az];
            let cs = [
                ay[0] * y + az[0] * z + ab[0],
                ay[1] * y + az[1] * z + ab[1],
                ay[2] * y + az[2] * z + ab[2],
            ];
            for k in 0..3 {
                /* коэффициент при x в ограничении оси k — это ax[k] */
                let coef = ax[k];
                if coef.abs() < 1e-9 {
                    if cs[k] < glo[k] || cs[k] > ghi[k] {
                        ok = false;
                    }
                } else {
                    let mut b0 = (glo[k] - cs[k]) / coef;
                    let mut b1 = (ghi[k] - cs[k]) / coef;
                    if coef < 0.0 {
                        std::mem::swap(&mut b0, &mut b1);
                    }
                    xlo = xlo.max(b0);
                    xhi = xhi.min(b1);
                }
            }
            if !ok || xlo > xhi {
                continue;
            }
            let xa = xlo.ceil() as i32;
            let xb = xhi.floor() as i32;
            for x in xa..=xb {
                visits += 1;
                let node = [x, y as i32, z as i32];
                let fs = ds.at(node) * ds.step;
                let nf = [node[0] as f32, node[1] as f32, node[2] as f32];
                let nb0 = [
                    ax[0] * nf[0] + ay[0] * nf[1] + az[0] * nf[2] + ab[0],
                    ax[1] * nf[0] + ay[1] * nf[1] + az[1] * nf[2] + ab[1],
                    ax[2] * nf[0] + ay[2] * nf[1] + az[2] * nf[2] + ab[2],
                ];
                let ft = dt.sample(nb0) * dt.step;
                if fs + ft < marg {
                    cnt += 1;
                }
            }
        }
        w.clip_visits = visits;
        cnt
    };
    let _ = ds_step;
    let mut sum = 0u64;
    let mut mx = 0u64;
    for l in lane_loads.iter() {
        sum += *l;
        mx = mx.max(*l);
    }
    w.loads = sum;
    w.lane_max = mx;
    w.lane_mean = sum as f64 / 64.0;
    w
}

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
            w.step(1.0 / 20.0, 10, 18);
        }
    }
}

/// Позы всех тел плоским массивом (позиция, поворот, скорость, сон, якорь) —
/// ровно то, от чего зависит контакт. Служебные половины строк не трогаем.
fn pose_rows(b: &[voxelforge_world::sim::GpuBody]) -> Vec<[f32; 36]> {
    b.iter()
        .map(|g| {
            let mut r = [0f32; 36];
            let put = |r: &mut [f32; 36], off: usize, v: [f32; 4]| {
                r[off..off + 4].copy_from_slice(&v);
            };
            put(&mut r, 0, g.pos_r);
            put(&mut r, 4, g.vel_m);
            put(&mut r, 8, g.ang_i);
            put(&mut r, 12, g.quat);
            put(&mut r, 16, g.misc);
            put(&mut r, 20, g.anchor);
            put(&mut r, 24, g.half_shape);
            put(&mut r, 28, g.prev_pos_r);
            put(&mut r, 32, g.prev_quat);
            r
        })
        .collect()
}

/// Вернуть позы из снимка на устройство (перед замеряемым тактом).
fn apply_poses(w: &mut Live, rows: &[[f32; 36]]) {
    let mut cur = w.gpu.read_bodies();
    for (i, r) in rows.iter().enumerate() {
        if i >= cur.len() {
            break;
        }
        let take = |off: usize| [r[off], r[off + 1], r[off + 2], r[off + 3]];
        cur[i].pos_r = take(0);
        cur[i].vel_m = take(4);
        cur[i].ang_i = take(8);
        cur[i].quat = take(12);
        cur[i].misc = take(16);
        cur[i].anchor = take(20);
        cur[i].half_shape = take(24);
        cur[i].prev_pos_r = take(28);
        cur[i].prev_quat = take(32);
    }
    w.gpu.write_bodies(&cur);
}

/// Раскладка тел по РЕШЁТКЕ: сцена становится функцией только от числа тел,
/// поэтому «до» и «после» меряются на одной и той же геометрии. Позы и
/// повороты — из фиксированного ГПСЧ (LCG), скорости нулевые, соседи
/// перекрываются (шаг решётки меньше размера тела) — куча плотная.
fn lay_grid(w: &mut Live, n: usize) {
    let mut rows = pose_rows(&w.gpu.read_bodies());
    let side = (n as f32).cbrt().ceil().max(1.0) as usize;
    let step = 0.42f32;
    let mut seed = 0x2545F491u32;
    let mut rnd = |s: &mut u32| -> f32 {
        *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (*s >> 8) as f32 / 16777216.0
    };
    let mut k = 0usize;
    for i in 0..rows.len() {
        if i >= w.bodies.len() || !w.bodies[i].alive {
            continue;
        }
        let (ix, iy, iz) = (k % side, (k / side) % side, k / (side * side));
        let half = (side as f32 - 1.0) * 0.5;
        let pos = [
            (ix as f32 - half) * step,
            0.55 + (iy as f32) * step,
            (iz as f32 - half) * step,
        ];
        /* поворот: ось из ГПСЧ, угол 0..π */
        let (ax, ay, az) = (rnd(&mut seed) - 0.5, rnd(&mut seed) - 0.5, rnd(&mut seed) - 0.5);
        let l = (ax * ax + ay * ay + az * az).sqrt().max(1e-6);
        let ang = rnd(&mut seed) * std::f32::consts::PI;
        let s2 = (ang * 0.5).sin();
        let q = [ (ang * 0.5).cos(), ax / l * s2, ay / l * s2, az / l * s2 ];
        /* масса/инерция и прочая физика остаются как были — меняются только
         * поза, поворот, скорость и якорь */
        let r = rows[i];
        let mut nr = r;
        nr[0..4].copy_from_slice(&[pos[0], pos[1], pos[2], r[3]]);
        nr[4..8].copy_from_slice(&[0.0, 0.0, 0.0, r[7]]);
        nr[8..12].copy_from_slice(&[0.0, 0.0, 0.0, r[11]]);
        nr[12..16].copy_from_slice(&q);
        nr[16..20].copy_from_slice(&[0.0, 0.0, r[18], r[19]]);
        nr[20..24].copy_from_slice(&[pos[0], pos[1], pos[2], 0.0]);
        nr[28..32].copy_from_slice(&[pos[0], pos[1], pos[2], r[31]]);
        nr[32..36].copy_from_slice(&q);
        rows[i] = nr;
        k += 1;
    }
    apply_poses(w, &rows);
    /* CPU-зеркало тоже: раскол и границы мира читают его */
    for b in w.bodies.iter_mut() {
        if b.alive {
            b.vel = [0.0; 3];
        }
    }
    println!("    решётка: {} тел, шаг {step} м, сторона {side}", k);
}

/// Дробить крупнейшее тело, пока не наберётся `target`, БЕЗ шагов физики:
/// результат зависит только от геометрии тетов и разметки компонент.
fn fill_static(w: &mut Live, target: usize) {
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
    }
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let targets: Vec<usize> = std::env::var("PROBE_TARGETS")
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|_| vec![55, 78, 104]);
    let shots: usize = std::env::var("PROBE_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let ticks: usize = std::env::var("PROBE_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let snapdir = std::env::var("PROBE_SNAP").ok();
    for target in targets {
        let mut w = Live::new(&sh);
        /* Приборы — в состояние, которое не зависит от того, что мы меряем:
         * раскол выключен (иначе число тел зависит от контактов, а именно их
         * мы и меняем), сон выключен (иначе часть пар выпадет по флагу). */
        w.set_fracture(false);
        w.set_sleep(false);
        let grid = matches!(std::env::var("PROBE_LAYOUT").as_deref(), Ok("grid"));
        if grid {
            /* Раскол без шагов физики: набор и форма тел зависят только от
             * геометрии тетов, а не от контактов (это и есть измеряемое). */
            fill_static(&mut w, target);
            let alive = w.alive_count();
            lay_grid(&mut w, alive);
            w.gpu.wait_idle();
        } else {
        fill(&mut w, target);
        let p0 = w.bodies[0].pos;
        let from = [p0[0] - 4.0, p0[1] + 1.5, p0[2]];
        for _ in 0..shots {
            w.shoot(from, [1.0, 0.0, 0.0], 30.0);
            for _ in 0..4 {
                w.step(1.0 / 20.0, 10, 18);
            }
        }
        w.gpu.wait_idle();
        }

        /* СНИМОК ПОЗ: одна и та же геометрия для «до» и «после».
         * Первый прогон кладёт позы (pos/quat/vel) всех тел в файл, дальше
         * каждый прогон их ОТТУДА берёт и возвращает перед каждым замеряемым
         * тактом. Без этого сравнение врёт: контакты меняют позы, позы —
         * пары, и «до/после» меряются на разных сценах (уже видели 85 и 82
         * тела на одной цели). Поля и таблица частей от позы не зависят и
         * пересчитываются как обычно — подменяются только позы. */
        let snap = {
            let mut cur = pose_rows(&w.gpu.read_bodies());
            if let Some(dir) = &snapdir {
                let path = std::path::Path::new(dir).join(format!("snap_{target}.bin"));
                if path.exists() {
                    let raw = std::fs::read(&path).unwrap();
                    let mut m = Vec::with_capacity(raw.len() / 4);
                    for c in raw.chunks_exact(4) {
                        m.push(f32::from_le_bytes(c.try_into().unwrap()));
                    }
                    let k = (m.len() / 36).min(cur.len());
                    if m.len() / 36 < cur.len() {
                        println!(
                            "    [!] снимок {target}: в файле {} тел, в сцене {} — лишние без позы",
                            m.len() / 36,
                            cur.len()
                        );
                    }
                    for i in 0..k {
                        cur[i].copy_from_slice(&m[i * 36..i * 36 + 36]);
                    }
                } else {
                    let flat: Vec<f32> = cur.iter().flatten().copied().collect();
                    let bytes: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::create_dir_all(dir).ok();
                    std::fs::write(&path, bytes).unwrap();
                    println!("    снимок поз сохранён: {}", path.display());
                }
            }
            cur
        };
        apply_poses(&mut w, &snap);
        /* Один прогрев: пары и таблица частей пересобираются на первом такте
         * после смены поз, а читать их надо ДО замеров (иначе нули). */
        w.step(1.0 / 20.0, 10, 18);
        w.gpu.wait_idle();
        apply_poses(&mut w, &snap);   /* замер — снова с исходной геометрии */
        w.gpu.wait_idle();

        /* ——— разложение работы по парам ——— */
        let snapb = w.gpu.read_bodies();
        let n = w.gpu.n;
        let pairs = w.gpu.read_sdf_pairs();
        let parts_all = w.gpu.read_parts(n);
        let field_box = |i: usize| -> Option<([f32; 3], [f32; 3])> {
            let f = w.bodies[i].sdf.as_ref()?;
            Some((
                [f.lo[0] as f32, f.lo[1] as f32, f.lo[2] as f32],
                [
                    (f.lo[0] + f.dims[0] as i32 - 1) as f32,
                    (f.lo[1] + f.dims[1] as i32 - 1) as f32,
                    (f.lo[2] + f.dims[2] as i32 - 1) as f32,
                ],
            ))
        };
        let part_box = |i: usize, part: u32| -> Option<([f32; 3], [f32; 3])> {
            let fb = field_box(i)?;
            let (cnt, rows) = &parts_all[i];
            if part == 64 || *cnt == 0 || (part as usize) >= rows.len() {
                return Some(fb);
            }
            let r = rows[part as usize];
            Some((r.0, r.1))
        };
        let mut rows: Vec<(usize, usize, Work)> = Vec::new();
        let mut tot = Work::default();
        for pr in &pairs {
            let ia = (pr[0] >> 7) as usize;
            let ib = (pr[1] >> 7) as usize;
            let (qa, qb) = (pr[0] & 127, pr[1] & 127);
            let (Some(fa), Some(fb)) = (w.bodies[ia].sdf.as_ref(), w.bodies[ib].sdf.as_ref()) else {
                continue;
            };
            let a_seed = fa.step <= fb.step;
            let (dsf, dtf) = if a_seed { (fa, fb) } else { (fb, fa) };
            let (si, ti) = if a_seed { (ia, ib) } else { (ib, ia) };
            let (ss, tt) = if a_seed { (qa, qb) } else { (qb, qa) };
            let (Some(pb_s), Some(pb_t)) = (part_box(si, ss), part_box(ti, tt)) else {
                continue;
            };
            let body = |i: usize| {
                let b = &snapb[i];
                (b.pos_r, b.quat, w.bodies[i].sdf_shift)
            };
            let (bpos_s, bq_s, sh_s) = body(si);
            let (bpos_t, bq_t, sh_t) = body(ti);
            let rel = [
                snapb[si].vel_m[0] - snapb[ti].vel_m[0],
                snapb[si].vel_m[1] - snapb[ti].vel_m[1],
                snapb[si].vel_m[2] - snapb[ti].vel_m[2],
            ];
            let speed = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
            /* pc.prm0.x — длина подшага: dt / substeps */
            let h = 1.0 / 20.0 / 10.0;
            let marg = 3.0 * dsf.step.min(dtf.step) + speed * h;
            /* Переход «узел затравки → узел партнёра» — ровно как в шейдере. */
            let r0 = qinv_rot(bq_t, qrot(bq_s, [1.0, 0.0, 0.0]));
            let r1 = qinv_rot(bq_t, qrot(bq_s, [0.0, 1.0, 0.0]));
            let r2 = qinv_rot(bq_t, qrot(bq_s, [0.0, 0.0, 1.0]));
            let sc = dsf.step / dtf.step;
            let ax = [r0[0] * sc, r0[1] * sc, r0[2] * sc];
            let ay = [r1[0] * sc, r1[1] * sc, r1[2] * sc];
            let az = [r2[0] * sc, r2[1] * sc, r2[2] * sc];
            let vv = qinv_rot(
                bq_t,
                [
                    bpos_s[0] - bpos_t[0],
                    bpos_s[1] - bpos_t[1],
                    bpos_s[2] - bpos_t[2],
                ],
            );
            let ab = [
                (r0[0] * sh_s[0] + r1[0] * sh_s[1] + r2[0] * sh_s[2] + vv[0] - sh_t[0]) / dtf.step,
                (r0[1] * sh_s[0] + r1[1] * sh_s[1] + r2[1] * sh_s[2] + vv[1] - sh_t[1]) / dtf.step,
                (r0[2] * sh_s[0] + r1[2] * sh_s[1] + r2[2] * sh_s[2] + vv[2] - sh_t[2]) / dtf.step,
            ];
            let wk = scan_work(
                dsf,
                dtf,
                &[bpos_s[0], bpos_s[1], bpos_s[2], bpos_s[3]],
                bq_s,
                sh_s,
                &[bpos_t[0], bpos_t[1], bpos_t[2], bpos_t[3]],
                bq_t,
                sh_t,
                pb_s.0,
                pb_s.1,
                pb_t.0,
                pb_t.1,
                marg,
                ax,
                ay,
                az,
                ab,
            );
            tot.nodes += wk.nodes;
            tot.out_grid += wk.out_grid;
            tot.far += wk.far;
            tot.deep += wk.deep;
            tot.cand += wk.cand;
            tot.opp_bad += wk.opp_bad;
            tot.in_pts += wk.in_pts;
            tot.sp_pts += wk.sp_pts;
            tot.loads += wk.loads;
            tot.loads_new += wk.loads_new;
            tot.clip_cand += wk.clip_cand;
            tot.clip_visits += wk.clip_visits;
            tot.lane_max = tot.lane_max.max(wk.lane_max);
            rows.push((ia, ib, wk));
        }
        let npairs = rows.len().max(1);
        println!(
            "[цель {target}] тел {} · пар-частей {} · узлов {:.2} млн · узлов/пару {:.0} · \
             кандидатов {:.2} млн ({:.1}% узлов) · выборок {:.2} млн → {:.2} млн ({:.0} тыс/пару)",
            w.alive_count(),
            rows.len(),
            tot.nodes as f64 / 1e6,
            tot.nodes as f64 / npairs as f64,
            tot.cand as f64 / 1e6,
            100.0 * tot.cand as f64 / tot.nodes.max(1) as f64,
            tot.loads as f64 / 1e6,
            tot.loads_new as f64 / 1e6,
            tot.loads as f64 / npairs as f64 / 1e3
        );
        println!(
            "    узлы: вне сетки партнёра {:.1}% · зазор≥маржи {:.1}% · глубоких {:.1}% · \
             кандидатов {:.1}% · из них opp-отказ {:.1}% · точек в перекрытие {:.1}% / спекулятивных {:.1}%",
            100.0 * tot.out_grid as f64 / tot.nodes.max(1) as f64,
            100.0 * tot.far as f64 / tot.nodes.max(1) as f64,
            100.0 * tot.deep as f64 / tot.nodes.max(1) as f64,
            100.0 * tot.cand as f64 / tot.nodes.max(1) as f64,
            100.0 * tot.opp_bad as f64 / tot.cand.max(1) as f64,
            100.0 * tot.in_pts as f64 / tot.cand.max(1) as f64,
            100.0 * tot.sp_pts as f64 / tot.cand.max(1) as f64,
        );
        println!(
            "    клип строки: узлов {} из {} (в сетке партнёра {}), кандидатов {} из {}",
            tot.clip_visits,
            tot.nodes,
            tot.nodes - tot.out_grid,
            tot.clip_cand,
            tot.cand
        );
        /* перекос: доля выборок самой тяжёлой пары и самой тяжёлого потока */
        rows.sort_by_key(|(_, _, k)| std::cmp::Reverse(k.loads));
        let top = rows.iter().take(5).map(|(a, b, k)| k.loads).sum::<u64>();
        println!(
            "    перекос пар: топ-5 из {} пар дают {:.0}% выборок · худшая пара {} тыс",
            rows.len(),
            100.0 * top as f64 / tot.loads.max(1) as f64,
            rows.first().map(|(_, _, k)| k.loads / 1000).unwrap_or(0)
        );
        for (a, b, k) in rows.iter().take(4) {
            println!(
                "      пара {a}–{b}: узлов {} · кандидатов {} · выборок {} тыс · поток макс/сред {:.1}",
                k.nodes,
                k.cand,
                k.loads / 1000,
                k.lane_max as f64 / k.lane_mean.max(1.0)
            );
        }
        let lane_imbal = rows
            .iter()
            .map(|(_, _, k)| k.lane_max as f64 / k.lane_mean.max(1.0))
            .fold(0.0f64, f64::max);
        println!("    макс перекос потоков внутри пары: {lane_imbal:.2}");

        /* ——— время: позы возвращаются перед каждым тактом ——— */
        let mut tms: Vec<f64> = Vec::new();
        let mut sdf_ms: Vec<f32> = Vec::new();
        let mut contacts = 0usize;
        let mut pen_max = 0.0f32;
        let mut pen_sum = 0.0f64;
        for _ in 0..ticks {
            let t0 = std::time::Instant::now();
            w.step(1.0 / 20.0, 10, 18);
            w.gpu.wait_idle();
            tms.push(t0.elapsed().as_secs_f64() * 1e3);
            if let Some(r) = w
                .gpu
                .perf_rows()
                .iter()
                .find(|r| voxelforge_world::sim::PIPE_NAMES.get(r.stage) == Some(&"sdf_contact"))
            {
                sdf_ms.push(r.mean_ms);
            }
            let cs = w.gpu.read_contacts();
            contacts = cs.iter().map(|v| v.len()).sum();
            pen_max = 0.0;
            pen_sum = 0.0;
            for c in cs.iter().flatten() {
                if c.pen > 0.0 {
                    pen_max = pen_max.max(c.pen);
                    pen_sum += c.pen as f64;
                }
            }
        }
        let med = |v: &[f64]| -> f64 {
            let mut c = v.to_vec();
            c.sort_by(|a, b| a.partial_cmp(b).unwrap());
            c[c.len() / 2]
        };
        let medf = |v: &[f32]| -> f32 {
            let mut c = v.to_vec();
            c.sort_by(|a, b| a.partial_cmp(b).unwrap());
            c[c.len() / 2]
        };
        println!(
            "    такт: мин {:.1} · медиана {:.1} · макс {:.1} мс ({} тактов)",
            tms.iter().cloned().fold(f64::INFINITY, f64::min),
            med(&tms),
            tms.iter().cloned().fold(0.0, f64::max),
            tms.len()
        );
        println!(
            "    [sdf_contact] медиана {:.1} мс (мин {:.1} · макс {:.1}) · доля такта {:.0}%",
            medf(&sdf_ms),
            sdf_ms.iter().cloned().fold(f32::INFINITY, f32::min),
            sdf_ms.iter().cloned().fold(0.0, f32::max),
            100.0 * medf(&sdf_ms) as f64 / med(&tms)
        );
        println!(
            "    контактов {contacts} · глубина: макс {:.4} м · сумма {:.2} м",
            pen_max, pen_sum
        );
    }
}
