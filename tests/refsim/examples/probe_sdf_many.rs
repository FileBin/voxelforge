// Сколько пар-ЧАСТЕЙ хочет широкий проход SDF и сколько влезает в буфер.
//
// Краш живой карты при ~100 телах шёл вместе с 253 мс `sdf_contact`. Здесь
// проверяется, не переполняется ли список пар (ёмкость `MAX_SDF_PAIRS` — это
// пары ТЕЛ 512·511/2, а пар частей у тела с 64 частями в разы больше) и не
// теряются ли пары из-за того, что диспатч контакта считается по парам ТЕЛ.
//
//   PROBE_TARGETS=50,100,150 PROBE_SHOTS=4 PROBE_TICKS=6 \
//     cargo run --release -p voxelforge-refsim --example probe_sdf_many
//
// Печатает по цели: живых тел, сумму частей, пар-частей (в счётчике), из них
// записано в буфер, дропов по лимиту, пар тел (для сравнения), время такта.
use voxelforge_world::live::{Kind, Live, MIN_TETS};
use voxelforge_world::sim::{find_shaders, MAX_SDF_PAIRS};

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
            w.step(1.0 / 20.0, 10, 18);
        }
    }
}

fn scan(w: &mut Live) {
    let alive = w.alive_count();
    let parts: usize = w
        .gpu
        .read_parts(alive.max(1))
        .iter()
        .map(|(c, _)| (*c).max(1) as usize)
        .sum();
    let pairs = w.gpu.read_sdf_pairs();
    let mut part_pairs = 0usize;
    let mut body_pairs = 0usize;
    let mut max_part = 0u32;
    for p in &pairs {
        let (qa, qb) = ((p[0] & 127), (p[1] & 127));
        max_part = max_part.max(qa).max(qb);
        if qa == 64 && qb == 64 {
            body_pairs += 1;
        } else {
            part_pairs += 1;
        }
    }
    println!(
        "  живых {alive} · частей {parts} · пар-частей {part_pairs} + пар-тел {body_pairs} = {} в буфере (ёмкость {MAX_SDF_PAIRS}) · макс номер части {max_part}",
        pairs.len()
    );
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let targets: Vec<usize> = std::env::var("PROBE_TARGETS")
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|_| vec![50, 100, 150]);
    let shots: usize = std::env::var("PROBE_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let ticks: usize = std::env::var("PROBE_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    println!("ёмкость пар: MAX_SDF_PAIRS={MAX_SDF_PAIRS}");
    /* Пределы дескриптора SSBO: окно мешевого пула режется по ним. */
    let (lim, al) = {
        let w0 = Live::new(&sh);
        unsafe {
            (
                voxelforge_world::sim::vf_max_storage_range(w0.ctx()),
                voxelforge_world::sim::vf_storage_offset_align(w0.ctx()),
            )
        }
    };
    println!("maxStorageBufferRange={lim} minStorageBufferOffsetAlignment={al}");
    let per_slot_v = (voxelforge_world::sim::MAX_MESH_VERTS * 6 * 4) as u64;
    println!("слотов вершин в окно: {}", lim / per_slot_v);
    for target in targets {
        let mut w = Live::new(&sh);
        fill(&mut w, target);
        let p0 = w.bodies[0].pos;
        let from = [p0[0] - 4.0, p0[1] + 1.5, p0[2]];
        let mut refused = 0;
        for _ in 0..shots {
            if !w.shoot(from, [1.0, 0.0, 0.0], 30.0) {
                refused += 1;
            }
            for _ in 0..4 {
                w.step(1.0 / 20.0, 10, 18);
            }
        }
        let mut avg = 0.0f32;
        let mut max = 0.0f32;
        for _ in 0..ticks {
            let t = std::time::Instant::now();
            w.step(1.0 / 20.0, 10, 18);
            let ms = t.elapsed().as_secs_f32() * 1e3;
            avg += ms;
            max = max.max(ms);
        }
        println!(
            "[цель {target}] живых {} · отказов выстрела {refused} · такт сред {:.1} мс, макс {:.1} мс",
            w.alive_count(),
            avg / ticks as f32,
            max
        );
        scan(&mut w);
    }
}
