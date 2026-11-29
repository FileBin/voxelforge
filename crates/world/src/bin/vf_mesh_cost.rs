// ЗАМЕР СТОИМОСТИ МАРЧИНГА НА СОБЫТИИ СОСТАВА: 1 / 10 / 50 тел.
//
// Марчинг переехал в кадровую очередь (docs/plan-mesh-on-frame-queue.md):
// такт на событии больше не ждёт fence марчера, но кадр на событии его
// записывает. Владелец принял просадку кадра — здесь она ИЗМЕРЕНА числом.
//
// Что меряется (одна и та же сцена, lavapipe — программный Vulkan, поэтому
// числа завышены относительно RADV, но структура та же):
//
//   * «такт на событии» — то, что осталось такту: заливка тетов, полей SDF,
//     частей и РАСКЛАДКА проходов (`build_mesh_pass`, без submit'а);
//   * «марчинг» — тот же набор проходов, отправленный и дождавшийся fence
//     (`build_meshes`): это то, что теперь платит КАДР на событии;
//   * «было» — старая схема (до переноса): такт на событии сам собирал ОБА
//     банка мешей синхронно, то есть 2 × марчинг ВНУТРИ такта. Считается из
//     измеренного марчинга (не «на глаз») и помечено как вычисленное;
//   * VRAM пула мешей: один набор против двух банков.
//
//   VF_SHADERS=$(nix build .#spirv --print-out-paths --no-link) \
//     cargo run --release --bin vf-mesh-cost
use std::time::Instant;
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;

struct Case {
    bodies: Vec<GpuBody>,
    locals: Vec<Vec<[[f32; 3]; 4]>>,
    fields: Vec<TetBody>,
}

fn scene(n: usize) -> Case {
    /* Раскладка сеткой: тела не пересекаются, поля не слипаются. */
    let side = (n as f64).sqrt().ceil().max(1.0) as usize;
    let mut bodies = Vec::with_capacity(n);
    let mut locals = Vec::with_capacity(n);
    let mut fields = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i % side) as f32 * 0.9 + 0.5;
        let z = (i / side) as f32 * 0.9 + 0.5;
        let mut g = GpuBody::default();
        g.pos_r = [x, 0.6, z, 0.35];
        g.quat = [1.0, 0.0, 0.0, 0.0];
        g.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
        g.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
        g.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
        g.half_shape = [0.35, 0.35, 0.35, 1.0];
        bodies.push(g);
        /* Тело как у осколка: 4 ячейки по стороне — тот же порядок размера,
         * что у живой сцены (плита крупнее, осколки мельче). */
        let tb = TetBody::cube([x, 0.0, z], 4, 1);
        locals.push(tb.local_tets().clone());
        fields.push(tb);
    }
    Case { bodies, locals, fields }
}

fn main() {
    let sh = find_shaders(None).expect("шейдеры: VF_SHADERS или shaders/spv-out");
    let params = Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    println!("шейдеры: {}", sh.display());
    println!(
        "{:>6} | {:>10} | {:>10} | {:>10} | {:>10} | {:>6} | {:>9}",
        "тел", "такт, мс", "марчинг, мс", "было, мс", "шагов", "буферов", "VRAM меш"
    );
    println!("{}", "-".repeat(82));
    for n in [1usize, 10, 50] {
        let case = scene(n);
        let mut gpu = GpuSim::new(case.bodies.clone(), &sh, params);
        let items: Vec<Option<(&voxelforge_world::field::NodeField, [f32; 3])>> = case
            .fields
            .iter()
            .map(|f| Some((f.sdf(), [0.0, 0.0, 0.0])))
            .collect();
        gpu.upload_geometry(&case.locals);
        gpu.upload_sdf(&items);
        gpu.bake_parts(&items);
        gpu.wait_idle();

        const RUNS: usize = 5;
        /* Такт на событии: то, что осталось такту (без марчинга и без fence
         * марчера). `build_mesh_pass` только раскладывает проходы. */
        let mut t_tick = 0.0f64;
        let mut steps = 0usize;
        for _ in 0..RUNS {
            let t = Instant::now();
            gpu.upload_geometry(&case.locals);
            gpu.upload_sdf(&items);
            gpu.bake_parts(&items);
            let pass = gpu.build_mesh_pass();
            steps = pass.len();
            gpu.wait_idle();
            t_tick += t.elapsed().as_secs_f64() * 1e3;
        }
        /* Марчинг: отправка проходов + fence. Это цена КАДРА на событии. */
        let mut t_march = 0.0f64;
        for _ in 0..RUNS {
            let t = Instant::now();
            gpu.build_meshes();
            gpu.wait_idle();
            t_march += t.elapsed().as_secs_f64() * 1e3;
        }
        println!(
            "{:>6} | {:>10.2} | {:>10.2} | {:>10.2} | {:>10} | {:>6} | {:>7} МиБ",
            n,
            t_tick / RUNS as f64,
            t_march / RUNS as f64,
            /* Старая схема: тот же такт, но марчинг двух банков внутри него. */
            t_tick / RUNS as f64 + 2.0 * t_march / RUNS as f64,
            steps,
            gpu.mesh_pool_buffers(),
            gpu.mesh_pool_mib(),
        );
    }
    println!(
        "\nVRAM пула мешей на ёмкости 64 тела: было 2 банка = {} МиБ, стало 1 набор = {} МиБ",
        2 * 64u64 * (voxelforge_world::sim::MESH_SLOT_VERTS
            + voxelforge_world::sim::MESH_SLOT_IDX
            + 20)
            >> 20,
        64u64 * (voxelforge_world::sim::MESH_SLOT_VERTS
            + voxelforge_world::sim::MESH_SLOT_IDX
            + 20)
            >> 20
    );
    println!(
        "Примечание: «такт, мс» — то, что платит тактовая очередь на событии состава \
         (заливка + раскладка проходов); «марчинг, мс» — то, что платит кадр в тот же \
         момент (submit + fence); «было, мс» — ВЫЧИСЛЕНО из старой схемы \
         (два синхронных марча в такте). lavapipe: программный марчинг, на RADV доля \
         марчинга меньше."
    );
}
