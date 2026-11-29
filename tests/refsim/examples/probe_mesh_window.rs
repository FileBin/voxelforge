// Раскладка пула мешей по НЕСКОЛЬКИМ буферам: слот → (буфер, локальный слот).
//
// Регресс, который здесь проверяется: пул был ОДНИМ буфером, чанковалась только
// ДЛИНА окна дескриптора, а смещение росло линейно — на 112 телах `offset`
// уезжал за `maxStorageBufferRange` (128 МиБ) и `build_meshes` падал
// («окно дескриптора за пределом устройства»). Теперь слоты раскладываются по
// буферам ≤ 96 МиБ, окно всегда начинается с начала буфера.
//
// Что проверяется (числами, без окна):
//   1. мешер: у КАЖДОГО слота из разных буферов меш построен — одинаковый, т.к.
//      поле одно и то же (НАБОР вершин сверяется со слотом 0: порядок
//      треугольников недетерминирован — их дописывает atomicAdd);
//   2. кадр: `mesh_buffers` отдаёт РАЗНЫЕ буферы для слотов из разных буферов и
//      ОДИН И ТОТ ЖЕ внутри буфера;
//   3. indirect-команда: `firstIndex` локальный (слот · MAX_VERTS), иначе кадр
//      прочитал бы индексы за концом своего буфера.
//
//   VF_SHADERS=shaders/spv-out cargo run --release -p voxelforge-refsim \
//     --example probe_mesh_window
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params, MAX_MESH_VERTS};
use voxelforge_world::tet::TetBody;

/// Вершины в каноническом порядке: треугольники дописываются `atomicAdd`'ом,
/// поэтому их ПОРЯДОК между слотами не детерминирован (зависит от того, какой
/// workgroup успел первым). Набор вершин при этом обязан совпадать — его и
/// сравниваем.
fn sorted(v: &[[f32; 6]]) -> Vec<[f32; 6]> {
    let mut c = v.to_vec();
    c.sort_by(|a, b| {
        for k in 0..6 {
            match a[k].total_cmp(&b[k]) {
                std::cmp::Ordering::Equal => {}
                o => return o,
            }
        }
        std::cmp::Ordering::Equal
    });
    c
}

fn gb(c: [f32; 3], r: f32) -> GpuBody {
    let mut g = GpuBody::default();
    g.pos_r = [c[0], c[1], c[2], r];
    g.quat = [1.0, 0.0, 0.0, 0.0];
    g.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
    g.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
    g.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
    g.half_shape = [r, r, r, 1.0];
    g
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let n: usize = std::env::var("PROBE_BODIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(96);

    /* Одно и то же поле во ВСЕ слоты: меши обязаны выйти одинаковыми, поэтому
     * любой сдвиг раскладки (слот пишет в чужой регион) виден сразу. */
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let pf = plate.sdf().clone();
    let bodies: Vec<GpuBody> = (0..n).map(|i| gb([i as f32 * 0.01, 0.6, 0.0], 0.56)).collect();
    let params = Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let mut gpu = GpuSim::new(bodies, &sh, params);
    println!("устройство: {} · тел {n}", gpu.name);

    let fields: Vec<Option<(&voxelforge_world::field::NodeField, [f32; 3])>> =
        (0..n).map(|_| Some((&pf, [0.0, 0.0, 0.0]))).collect();
    gpu.upload_sdf(&fields);
    gpu.wait_idle();
    gpu.build_meshes();
    gpu.wait_idle();

    /* Слоты по разные стороны границ буферов (например 42 слота в буфере на
     * lavapipe: 96 МиБ / 2.25 МиБ на слот). */
    let spb = gpu.mesh_slots_per_buf() as usize;
    let samples: Vec<usize> = [0usize, spb - 1, spb, spb + 1, 2 * spb - 1, 2 * spb, n - 1]
        .into_iter()
        .filter(|s| *s < n)
        .collect();

    let mut bad = Vec::new();
    let mut base: Option<(u32, Vec<[f32; 6]>)> = None;
    let mut rows = Vec::new();
    for &s in &samples {
        let cnt = gpu.mesh_index_count(s);
        let (verts, _) = gpu.read_mesh_debug(s, cnt as usize);
        let (v0, i0, _, _) = gpu.mesh_buffers(s);
        let first = gpu.mesh_first_index(s);
        let local = s % spb;
        let want_first = (local as u32) * MAX_MESH_VERTS as u32;
        rows.push(format!(
            "слот {s:3}: индексов {cnt:6} · буфер {:p} (индексы {:p}) · firstIndex {first} (ожидалось {want_first})",
            v0, i0
        ));
        if cnt == 0 {
            bad.push(format!("слот {s}: меша нет (0 индексов)"));
        }
        if first != want_first {
            bad.push(format!("слот {s}: firstIndex {first} ≠ {want_first} — кадр прочитал бы чужой слот"));
        }
        match &base {
            None => base = Some((cnt, verts)),
            Some((c0, v0)) => {
                if cnt != *c0 {
                    bad.push(format!("слот {s}: индексов {cnt} ≠ {c0} у слота 0"));
                }
                if verts.len() != v0.len() {
                    bad.push(format!("слот {s}: вершин {} ≠ {} у слота 0", verts.len(), v0.len()));
                } else if sorted(&verts) != sorted(v0) {
                    bad.push(format!(
                        "слот {s}: набор вершин разошёлся со слотом 0 — слот лёг не туда"
                    ));
                }
            }
        }
    }

    /* Кадр обязан брать РАЗНЫЕ буферы для разных буферов раскладки и один и тот
     * же — внутри одного. */
    let same_buf = gpu.mesh_buf_of(0) == gpu.mesh_buf_of(spb - 1);
    if !same_buf || (n > spb && gpu.mesh_buf_of(spb - 1) == gpu.mesh_buf_of(spb)) {
        bad.push(format!(
            "раскладка: слоты 0 и {} обязаны быть в одном буфере, {spb} — в следующем",
            spb - 1
        ));
    }
    /* Кадр обязан получать РАЗНЫЕ буферы вершин для разных буферов раскладки и
     * один и тот же — внутри одного. */
    let h = |s: usize| gpu.mesh_buffers(s).0 as usize;
    if h(0) != h(spb - 1) {
        bad.push(format!("слоты 0 и {} в одном буфере, а кадр получил разные", spb - 1));
    }
    if n > spb && h(spb - 1) == h(spb) {
        bad.push(format!("слоты {} и {spb} в РАЗНЫХ буферах, а кадр получил один", spb - 1));
    }

    for r in &rows {
        println!("{r}");
    }
    println!(
        "буферов под пул: {} · слотов в буфере: {} · вершины+индексы: {} МиБ",
        gpu.mesh_pool_buffers(),
        gpu.mesh_slots_per_buf(),
        gpu.mesh_pool_mib()
    );
    if bad.is_empty() {
        println!(
            "РАСКЛАДКА МЕШЕЙ: ок · {} слотов из {n} проверено (наборы вершин слотов от буфера к буферу совпадают)",
            samples.len()
        );
    } else {
        for b in &bad {
            println!("ОШИБКА: {b}");
        }
        std::process::exit(1);
    }
}
