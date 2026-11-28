// Сверка запекания осколков с ЛЕГАСИ-CPU (`TetBody::shatter_fields`) на одних
// и тех же затравках: объём меша и число отрицательных узлов. Нужна, чтобы
// поймать расхождение ЕДИНИЦ в плоскости среза (узлы поля против метров).
use voxelforge_world::sim::{find_shaders, GpuBody, GpuSim, Params};
use voxelforge_world::tet::{Mesh, Tet, TetBody};

fn mesh_volume(m: &Mesh) -> f32 {
    let mut v = 0.0f64;
    for t in m.indices.chunks(3) {
        let a = m.positions[t[0] as usize];
        let b = m.positions[t[1] as usize];
        let c = m.positions[t[2] as usize];
        v += (a[0] as f64 * (b[1] as f64 * c[2] as f64 - b[2] as f64 * c[1] as f64)
            - a[1] as f64 * (b[0] as f64 * c[2] as f64 - b[2] as f64 * c[0] as f64)
            + a[2] as f64 * (b[0] as f64 * c[1] as f64 - b[1] as f64 * c[0] as f64))
            / 6.0;
    }
    v.abs() as f32
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let plate = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let parent = plate.sdf().clone();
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
    gpu.upload_sdf_one(0, &parent, [0.0; 3]);

    let pts = plate.shatter_pts(6, 0xABCD_1234, [0.0, 0.0, 0.0]);
    let bakes = plate.shatter_bakes(&pts);
    println!("шаг поля родителя {:.4} м · затравки {:?}", parent.step, &pts[..2.min(pts.len())]);
    for (k, b) in bakes.iter().enumerate().take(3) {
        println!("  плоскости {k}: {:?}", b.planes.first());
    }
    let refs: Vec<(usize, usize, &voxelforge_world::tet::ShardBake)> = bakes
        .iter()
        .enumerate()
        .map(|(k, b)| (0usize, k + 1, b))
        .collect();
    let vals = gpu.bake_shard_fields(&refs, true);
    let cpu = plate.shatter_fields(&pts);
    let (mut gpu_tot, mut cpu_tot, mut tet_tot) = (0.0f32, 0.0f32, 0.0f32);
    for (k, v) in vals.iter().enumerate() {
        let tet_tets: f32 = bakes[k].tets.iter().map(Tet::volume).sum();
        let g = match v {
            Ok(b) => {
                let mut tb = TetBody {
                    tets: bakes[k].tets.clone(),
                    level_cap: 3,
                    origin: plate.origin,
                    sdf: Default::default(),
                };
                let _ = tb.sdf.set(voxelforge_world::field::NodeField {
                    lo: b.lo,
                    dims: b.dims,
                    val: b.vals.clone(),
                    step: b.step,
                });
                let neg = b.vals.iter().filter(|x| **x < 0.0).count();
                let vol = mesh_volume(&tb.surface());
                println!("GPU {k}: минусов {neg:6} · меш {vol:.4} · теты {tet_tets:.4}");
                vol
            }
            Err(e) => {
                println!("GPU {k}: ОТКАЗ — {}", e.text());
                0.0
            }
        };
        let c = cpu.get(k);
        let cm = c.map(|s| mesh_volume(&s.surface())).unwrap_or(0.0);
        let cneg = c
            .map(|s| s.sdf().val.iter().filter(|x| **x < 0.0).count())
            .unwrap_or(0);
        println!("CPU {k}: минусов {cneg:6} · меш {cm:.4}");
        gpu_tot += g;
        cpu_tot += cm;
        tet_tot += tet_tets;
    }
    println!("итог: GPU {gpu_tot:.4} · CPU {cpu_tot:.4} · теты {tet_tot:.4}");
}
