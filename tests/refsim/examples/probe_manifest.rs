// Контакты sdf_contact НЕ зависят от раскладки строк по потокам — проверка.
//
//   PROBE_TARGETS=56,82,105 PROBE_TICKS=8 PROBE_SNAP=$PWD/snap \
//   PROBE_SHADERS_LIST="old=…/spv/old,new=…/spv/new,blk=…/spv/blk" \
//     cargo run --release -p voxelforge-refsim --example probe_manifest
//
// Сцена — как у probe_sdf_work: дробим крупнейшее тело БЕЗ шагов физики (только
// геометрия тетов), раскладываем тела по решётке фиксированным ГПСЧ, скорости
// нулевые. Позы снимаются в файл на первом прогоне и возвращаются ПЕРЕД КАЖДЫМ
// тактом, поэтому все варианты шейдеров меряются на одной геометрии.
//
// Сравнение: для каждого слота и партнёра точки сопоставляются по ближайшей
// (список пишется atomicAdd-ом, порядок не определён), плюс сравнивается
// число контактов. Приёмка: число совпадает, позиции в пределах 1 мм. Прогон
// старого шейдера сам с собой — проверка стенда: там обязано быть 0.000.
use std::path::{Path, PathBuf};

use voxelforge_world::live::{Kind, Live, MIN_TETS};
use voxelforge_world::sim::find_shaders;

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

/// Дробить крупнейшее тело, пока не наберётся `target`, БЕЗ шагов физики.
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

/// Раскладка по решётке: поза зависит только от номера тела и фиксированного
/// ГПСЧ, поэтому сцена — функция только от числа тел.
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
        let (ax, ay, az) = (
            rnd(&mut seed) - 0.5,
            rnd(&mut seed) - 0.5,
            rnd(&mut seed) - 0.5,
        );
        let l = (ax * ax + ay * ay + az * az).sqrt().max(1e-6);
        let ang = rnd(&mut seed) * std::f32::consts::PI;
        let s2 = (ang * 0.5).sin();
        let q = [(ang * 0.5).cos(), ax / l * s2, ay / l * s2, az / l * s2];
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
    for b in w.bodies.iter_mut() {
        if b.alive {
            b.vel = [0.0; 3];
        }
    }
    println!("    решётка: {k} тел, шаг {step} м, сторона {side}");
}

fn snapshot(w: &mut Live, dir: &Path, target: usize) -> Vec<[f32; 36]> {
    let path = dir.join(format!("snap_{target}.bin"));
    let mut cur = pose_rows(&w.gpu.read_bodies());
    if path.exists() {
        let raw = std::fs::read(&path).unwrap();
        let mut m = Vec::with_capacity(raw.len() / 4);
        for c in raw.chunks_exact(4) {
            m.push(f32::from_le_bytes(c.try_into().unwrap()));
        }
        let k = (m.len() / 36).min(cur.len());
        if m.len() / 36 != cur.len() {
            println!(
                "    [!] снимок {target}: в файле {} тел, в сцене {}",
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
        println!("    снимок поз: {}", path.display());
    }
    cur
}

struct Run {
    name: String,
    bodies: usize,
    ticks: Vec<Vec<Vec<voxelforge_world::collide::Contact>>>,
    sdf_ms: f32,
    tick_ms: f64,
}

fn run_one(name: &str, dir: &Path, target: usize, snapdir: &Path, ticks: usize) -> Run {
    let sh = find_shaders(Some(dir)).unwrap_or_else(|| panic!("нет SPIR-V в {}", dir.display()));
    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);
    fill_static(&mut w, target);
    let alive = w.alive_count();
    lay_grid(&mut w, alive);
    w.gpu.wait_idle();
    let snap = snapshot(&mut w, snapdir, target);
    apply_poses(&mut w, &snap);
    /* прогрев: пары и таблица частей пересобираются на первом такте */
    w.step(1.0 / 20.0, 10, 18);
    w.gpu.wait_idle();

    let mut out = Vec::new();
    let mut sdfs = Vec::new();
    let mut tms = Vec::new();
    for _ in 0..ticks {
        apply_poses(&mut w, &snap);
        w.gpu.wait_idle();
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
            sdfs.push(r.mean_ms);
        }
        out.push(w.gpu.read_contacts());
    }
    let med = |v: &mut Vec<f32>| {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut t2 = tms.clone();
    t2.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Run {
        name: name.to_string(),
        bodies: w.alive_count(),
        ticks: out,
        sdf_ms: med(&mut sdfs),
        tick_ms: if t2.is_empty() { 0.0 } else { t2[t2.len() / 2] },
    }
}

/// Сравнение списков контактов: число и расстояние до ближайшей неиспользованной
/// точки того же партнёра; порядок точек в списке не определён.
fn compare(a: &Run, b: &Run) -> (usize, usize, f32, f32) {
    let mut ca = 0usize;
    let mut cb = 0usize;
    let mut worst: f32 = 0.0;
    let mut worst_pen: f32 = 0.0;
    for ta in 0..a.ticks.len().min(b.ticks.len()) {
        let (la, lb) = (&a.ticks[ta], &b.ticks[ta]);
        for s in 0..la.len().min(lb.len()) {
            ca += la[s].len();
            cb += lb[s].len();
            let mut used = vec![false; lb[s].len()];
            for x in &la[s] {
                let mut best = f32::INFINITY;
                let mut bi = usize::MAX;
                for (i, y) in lb[s].iter().enumerate() {
                    if used[i] || y.other != x.other {
                        continue;
                    }
                    let d = ((x.p[0] - y.p[0]).powi(2)
                        + (x.p[1] - y.p[1]).powi(2)
                        + (x.p[2] - y.p[2]).powi(2))
                    .sqrt();
                    if d < best {
                        best = d;
                        bi = i;
                    }
                }
                if bi != usize::MAX {
                    used[bi] = true;
                    worst = worst.max(best);
                    worst_pen = worst_pen.max((x.pen - lb[s][bi].pen).abs());
                    if best > 1e-3 && std::env::var("PROBE_VERBOSE").is_ok() {
                        let y = &lb[s][bi];
                        println!(
                            "    [!] такт {ta} слот {s} партнёр {}: A ({:.4},{:.4},{:.4}) pen {:.4} · B ({:.4},{:.4},{:.4}) pen {:.4} · d {:.1} мм",
                            x.other,
                            x.p[0],
                            x.p[1],
                            x.p[2],
                            x.pen,
                            y.p[0],
                            y.p[1],
                            y.p[2],
                            y.pen,
                            best * 1000.0
                        );
                    }
                } else {
                    worst = f32::INFINITY;
                    if std::env::var("PROBE_VERBOSE").is_ok() {
                        println!(
                            "    [!] такт {ta} слот {s}: у A контакт с {} без пары у B",
                            x.other
                        );
                    }
                }
            }
        }
    }
    (ca, cb, worst, worst_pen)
}

fn main() {
    let list = std::env::var("PROBE_SHADERS_LIST").expect("PROBE_SHADERS_LIST=имя=путь,…");
    let variants: Vec<(String, PathBuf)> = list
        .split(',')
        .filter_map(|s| s.split_once('='))
        .map(|(n, p)| (n.trim().to_string(), PathBuf::from(p.trim())))
        .collect();
    assert!(variants.len() >= 2, "нужно хотя бы два варианта шейдеров");
    let targets: Vec<usize> = std::env::var("PROBE_TARGETS")
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|_| vec![56, 82, 105]);
    let ticks: usize = std::env::var("PROBE_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let snapdir = std::env::var("PROBE_SNAP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("vf-manifest-snap"));

    println!("| тел | вариант | контактов | sdf_contact, мс | такт, мс |");
    println!("|---|---|---:|---:|---:|");
    for target in &targets {
        let mut runs: Vec<Run> = Vec::new();
        for (name, dir) in &variants {
            let r = run_one(name, dir, *target, &snapdir, ticks);
            println!(
                "| {} | {} | {} | {:.1} | {:.1} |",
                target,
                r.name,
                r.ticks
                    .iter()
                    .map(|t| t.iter().map(|v| v.len()).sum::<usize>())
                    .sum::<usize>()
                    / r.ticks.len().max(1),
                r.sdf_ms,
                r.tick_ms
            );
            runs.push(r);
        }
        println!();
        println!("| тел | пара | контактов | макс. сдвиг точки, мм | макс. |Δdepth|, мм | итог |");
        println!("|---|---|---:|---:|---:|---|");
        for i in 0..runs.len() {
            for j in (i + 1)..runs.len() {
                let (ca, cb, dp, dpen) = compare(&runs[i], &runs[j]);
                let ok = if ca == cb && dp <= 1e-3 {
                    "OK"
                } else {
                    "РАСХОЖДЕНИЕ"
                };
                println!(
                    "| {} | {} vs {} | {} / {} | {:.3} | {:.3} | {ok}",
                    target,
                    runs[i].name,
                    runs[j].name,
                    ca,
                    cb,
                    dp * 1000.0,
                    dpen * 1000.0
                );
            }
        }
        println!();
    }
}
