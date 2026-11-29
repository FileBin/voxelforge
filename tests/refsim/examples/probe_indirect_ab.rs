// A/B контактов `sdf_contact` ПРИ ОДНОЙ ГЕОМЕТРИИ: индирект по числу пар
// (`VF_INDIRECT=1`) против прямого диспатча `n(n−1)/2` групп (`VF_INDIRECT=0`).
//
//   PROBE_TARGET=105 PROBE_SHOTS=4 PROBE_SNAP=dir PROBE_OUT=file.bin \
//     VF_SHADERS=… probe_indirect_ab
//
// Сцена — та же, что у `probe_sdf_work` (дробим крупнейшее тело до цели,
// выстрелы, шаги 1/20 с): без этого «до/после» меряются на разных телах.
// Позы берутся из снимка (PROBE_SNAP), поэтому оба прогона считают ОДНУ И ТУ
// ЖЕ геометрию, и разница в списках контактов — эффект диспатча, а не сцены.
//
// Вывод — по строке на контакт, отсортированный: тело, партнёр, pen, точка.
// Рядом печатается, у каких тел список УПЁРСЯ в ёмкость CAP (64): у них набор
// зависит от порядка атомарных добавлений (это свойство движка, а не
// диспатча), и сравнивать их точка-в-точку нельзя.
use std::io::Write;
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

/// Дробить крупнейшее тело, пока не наберётся `target` (как в probe_sdf_work).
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
    }
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let target: usize = std::env::var("PROBE_TARGET")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(105);
    let shots: usize = std::env::var("PROBE_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let snapdir = std::env::var("PROBE_SNAP").expect("PROBE_SNAP");
    let out = std::env::var("PROBE_OUT").expect("PROBE_OUT");

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);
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

    let mut snap = pose_rows(&w.gpu.read_bodies());
    let path = std::path::Path::new(&snapdir).join(format!("ab_{target}.bin"));
    if path.exists() {
        let raw = std::fs::read(&path).unwrap();
        let mut m = Vec::with_capacity(raw.len() / 4);
        for c in raw.chunks_exact(4) {
            m.push(f32::from_le_bytes(c.try_into().unwrap()));
        }
        let k = (m.len() / 36).min(snap.len());
        for i in 0..k {
            snap[i].copy_from_slice(&m[i * 36..i * 36 + 36]);
        }
    } else {
        let flat: Vec<f32> = snap.iter().flatten().copied().collect();
        let bytes: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::create_dir_all(&snapdir).ok();
        std::fs::write(&path, bytes).unwrap();
        println!("снимок поз сохранён: {}", path.display());
    }
    apply_poses(&mut w, &snap);
    /* прогрев: пары и таблица частей пересобираются на первом такте */
    w.step(1.0 / 20.0, 10, 18);
    w.gpu.wait_idle();
    apply_poses(&mut w, &snap);
    w.gpu.wait_idle();

    w.step(1.0 / 20.0, 10, 18);
    w.gpu.wait_idle();

    let cs = w.gpu.read_contacts();
    let n = w.gpu.n;
    let pairs = w.gpu.read_sdf_pairs().len();
    let mut lines: Vec<String> = Vec::new();
    let mut full: Vec<usize> = Vec::new();
    let mut total = 0usize;
    for (bi, list) in cs.iter().enumerate() {
        if bi >= n {
            break;
        }
        total += list.len();
        if list.len() >= 24 {
            full.push(bi);
        }
        for c in list {
            lines.push(format!(
                "{bi} {} {:.5} {:.5} {:.5} {:.5}",
                c.other,
                c.pen,
                c.p[0],
                c.p[1],
                c.p[2]
            ));
        }
    }
    lines.sort();
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    writeln!(f, "# тел {n} · пар {pairs} · контактов {total}").unwrap();
    writeln!(f, "# тел с >=24 контактами (усечение KEEP): {}", full.len()).unwrap();
    for l in &lines {
        writeln!(f, "{l}").unwrap();
    }
    println!(
        "тел {n} · пар {pairs} · контактов {total} · усечённых тел {} -> {out}",
        full.len()
    );
}
