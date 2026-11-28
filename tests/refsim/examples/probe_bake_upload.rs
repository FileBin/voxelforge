// Почему запекание осколка возвращает «в боксе нет занятой области»:
// проверяем по шагам заливку ПОЛЯ РОДИТЕЛЯ в слот (`upload_sdf_one`) и сам
// шейдер. Тот же раскол, что в probe_shard_field, но родитель залит так, как
// это делает `Live::split`.
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};
use voxelforge_world::tet::TetBody;

fn main() {
    let sh = find_shaders(None).unwrap();
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let parent = plate.sdf().clone();
    println!("поле плиты: lo {:?} dims {:?} шаг {:.4} узлов {}", parent.lo, parent.dims, parent.step, parent.val.len());
    let params = Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    };
    let mut gb = GpuBody::default();
    gb.pos_r = [0.0, 0.6, 0.0, 0.5];
    gb.quat = [1.0, 0.0, 0.0, 0.0];
    gb.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
    gb.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
    gb.ang_i = [0.0, 0.0, 0.0, 1.0 / 60.0];
    gb.half_shape = [0.56, 0.56, 0.56, 1.0];
    let mut gpu = GpuSim::new(vec![gb], &sh, params);
    println!("устройство: {}", gpu.name);
    /* ровно то, что делает Live::split перед запеканием */
    gpu.upload_sdf_one(0, &parent, [0.0; 3]);

    let pts = plate.shatter_pts(6, 0xABCD_1234, [0.0, 0.0, 0.0]);
    let bakes = plate.shatter_bakes(&pts);
    let refs: Vec<(usize, usize, &voxelforge_world::tet::ShardBake)> = bakes
        .iter()
        .enumerate()
        .map(|(k, b)| (0usize, k + 1, b))
        .collect();
    let vals = gpu.bake_shard_fields(&refs, true);
    for (k, v) in vals.iter().enumerate() {
        match v {
            Ok(b) => {
                let neg = b.vals.iter().filter(|x| **x < 0.0).count();
                println!("осколок {k}: узлов {} · минусов {neg} · lo {:?} dims {:?} шаг {:.4}", b.vals.len(), b.lo, b.dims, b.step);
            }
            Err(e) => println!("осколок {k}: ОТКАЗ — {}", e.text()),
        }
    }
}
