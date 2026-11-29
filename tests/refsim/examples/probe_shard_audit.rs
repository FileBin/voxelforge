// Аудит запекания полей осколков на ЖИВОМ пути раскола.
//
//   probe_shard_audit                — 40 выстрелов
//   VF_SHOTS=200 probe_shard_audit   — приёмочный прогон регрессии
//   VF_AUDIT_VOL=1 probe_shard_audit — плюс объём меша против объёма тетов
//                                      (дорого: марчинг на CPU по каждому сколу)
//
// Плиту колем выстрелами. Когда очередной выстрел перестаёт её колоть (куча
// распалась на мелочь), сцена СБРАСЫВАЕТСЯ и колется снова — поэтому каждый
// выстрел даёт расколы, а не «стрельбу по пустоте».
//
// По каждому рождённому осколку: есть ли у тела поле, сколько занятых узлов;
// при VF_AUDIT_VOL — объём меша против объёма тетов (у осколка это ОДИН кусок
// тела: расхождение в разы значит, что срез Вороного в поле не применился).
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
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
    let sh = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv");
    let shots: usize = std::env::var("VF_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let speed: f64 = std::env::var("VF_SPEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(26.0);
    let vol_check = std::env::var("VF_AUDIT_VOL").is_ok();
    let dt = 1.0f32 / 20.0;
    let mut w = Live::new(&sh);
    println!("устройство: {}", w.gpu.name);
    for _ in 0..6 {
        w.step(dt, 10, 18);
    }

    let mut seen: std::collections::HashSet<u64> = w.bodies.iter().map(|b| b.id).collect();
    let (mut made, mut no_field, mut cracks_all, mut resets) = (0usize, 0usize, 0usize, 0usize);
    let mut worst_ratio = 0.0f32;
    let mut worst_id = 0u64;

    for k in 0..shots {
        /* прицел — по центру плиты, немного вбок, чтобы осколки ложились кучей */
        let p = w.bodies[0].pos;
        let z = p[2] + 0.22 * ((k % 3) as f64 - 1.0);
        w.shoot([p[0] - 4.0, p[1] + 0.18, z], [1.0, 0.0, 0.0], speed);
        let before = w.cracks;
        for _ in 0..14 {
            w.step(dt, 10, 18);
            if w.cracks != before {
                break;
            }
        }
        let got_crack = w.cracks != before;
        cracks_all += w.cracks - before;
        for _ in 0..2 {
            w.step(dt, 10, 18);
        }
        w.gpu.wait_idle();

        let mut new_here = 0usize;
        for i in 0..w.bodies.len() {
            let b = &w.bodies[i];
            if !b.alive || !seen.insert(b.id) || !matches!(b.kind, Kind::Shard) {
                continue;
            }
            new_here += 1;
            made += 1;
            let vol_tets: f32 = b.tets.iter().map(Tet::volume).sum();
            match &b.sdf {
                None => {
                    no_field += 1;
                    println!(
                        "  осколок id {}: поля НЕТ (тетов {}, объём тетов {:.4})",
                        b.id,
                        b.tets.len(),
                        vol_tets
                    );
                }
                Some(f) => {
                    let neg = f.val.iter().filter(|v| **v < 0.0).count();
                    if neg == 0 {
                        no_field += 1;
                        println!("  осколок id {}: поле есть, но занятых узлов 0", b.id);
                        continue;
                    }
                    if vol_check {
                        let mut tb = TetBody {
                            tets: b.tets.clone(),
                            level_cap: b.level_cap,
                            origin: b.origin,
                            sdf: Default::default(),
                        };
                        let _ = tb.sdf.set(f.clone());
                        let vm = mesh_volume(&tb.surface());
                        let ratio = vm / vol_tets.max(1e-9);
                        if ratio > worst_ratio {
                            worst_ratio = ratio;
                            worst_id = b.id;
                        }
                        if ratio > 1.5 || ratio < 0.6 {
                            println!(
                                "  осколок id {}: узлов {}, шаг {:.4}, объём меш/теты {:.2} ({:.4} / {:.4})",
                                b.id,
                                f.val.len(),
                                f.step,
                                ratio,
                                vm,
                                vol_tets
                            );
                        }
                    }
                }
            }
        }
        let _ = new_here;

        /* Выстрел не расколол плиту — сцена отработана, начинаем заново. */
        if !got_crack {
            resets += 1;
            w.reset();
            for _ in 0..3 {
                w.step(dt, 10, 18);
            }
            seen = w.bodies.iter().map(|b| b.id).collect();
        }
        if (k + 1) % 25 == 0 {
            println!(
                "… выстрелов {} · трещин {cracks_all} · осколков {made} · без поля {no_field} · сбросов {resets}",
                k + 1
            );
        }
    }
    let ratio_text = if vol_check {
        format!("{worst_ratio:.2} (id {worst_id})")
    } else {
        "не мерили (VF_AUDIT_VOL=1)".to_string()
    };
    println!(
        "итог: выстрелов {shots} · трещин {cracks_all} · осколков {made} · БЕЗ ПОЛЯ {no_field} · сбросов {resets} · объём меш/теты {ratio_text} · тел в конце {}",
        w.bodies.iter().filter(|b| b.alive).count()
    );
}
