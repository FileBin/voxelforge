// УГЛОВОЙ УДАР В ПОЛ ЧЕРЕЗ ВЫСТРЕЛ: «батут» или нет.
//
// Стреляем снарядом в пол под углом (как владелец: «выстрелить в пол под
// определённым углом»). e = VF_RESTITUTION (по умолчанию 0).
// Мерим по тактам: низ шара над полом (просадка), v_y, |v|, E.
// Признак «батута»: v_y > 0 после касания или рост |v| выше входной.
//
//   VF_ANGLE=30 VF_SPEED=26 VF_RESTITUTION=0 probe_angle_floor
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;

fn env_f64(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn env_u32(n: &str, d: u32) -> u32 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: соберите nix build .#spirv");
    let ticks = env_u32("VF_TICKS", 80) as usize;
    let sub = env_u32("VF_SUB", 2);
    let it = env_u32("VF_IT", 120);
    let angle = env_f64("VF_ANGLE", 30.0).to_radians();
    let yaw = env_f64("VF_YAW", 0.0).to_radians();
    let speed = env_f64("VF_SPEED", 26.0);
    let r = 0.14f64;
    let e: f64 = std::env::var("VF_RESTITUTION")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);

    let mut w = Live::new(&sh);
    w.set_sleep(false);
    w.set_fracture(false);

    /* Стреляем с 3 м по горизонтали, с 1.0 м высоты, вниз под углом. */
    let from = [3.0f64, 1.0, 0.0];
    let dir = [
        angle.cos() * yaw.cos(),
        -angle.sin(),
        angle.cos() * yaw.sin(),
    ];
    if !w.shoot(from, dir, speed) {
        println!("выстрел отклонён");
        return;
    }
    w.gpu.wait_idle();
    w.refresh_poses();
    let slot = match w
        .bodies
        .iter()
        .enumerate()
        .rev()
        .find(|(_, b)| b.alive && b.kind == Kind::Bullet)
        .map(|(i, _)| i)
    {
        Some(i) => i,
        None => {
            println!("снаряд не найден");
            return;
        }
    };
    let m = w.bodies[slot].mass;
    /* ТРАССА ПО ФАЗАМ (VF_TRACE_PHASE=<слот>): после каждой стадии такта хост
     * читает позу/скорость/контакт выбранного тела. Это единственный способ
     * увидеть, НА КАКОЙ стадии появляется скорость вверх, а не догадываться. */
    let trace_to = env_u32("VF_TRACE_TO", 0) as usize;
    let trace_on = std::env::var("VF_TRACE_PHASE").is_ok();
    if trace_on {
        let id = env_u32("VF_TRACE_PHASE", slot as u32);
        w.gpu.trace_phase = Some(id);
        println!("[трасса] тело {id}, такты 0..{trace_to}");
    }

    println!(
        "=== e={e:.2} · угол {:.0}° · |v|={speed:.1} м/с · SUB={sub} IT={it} · r={r:.2} · масса {m:.2}",
        angle.to_degrees()
    );
    println!("  {:>4} {:>10} {:>9} {:>9} {:>8}", "такт", "низ, мм", "v_y", "|v|", "E, Дж");

    let dt = 1.0f32 / 20.0;
    let mut min_low = f64::MAX;
    let mut worst_up = 0.0f64;
    let mut worst_gain = 0.0f64;
    let mut touched = false;

    for t in 0..ticks {
        w.step(dt, sub, it);
        w.gpu.wait_idle();
        w.refresh_poses();
        let b = &w.bodies[slot];
        let low = b.pos[1] - r;
        let vy = b.vel[1];
        let v = (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt();
        if low < 0.001 {
            touched = true;
        }
        if low < min_low {
            min_low = low;
        }
        if touched {
            if vy > worst_up {
                worst_up = vy;
            }
            if v - speed > worst_gain {
                worst_gain = v - speed;
            }
        }
        println!(
            "  {:>4} {:>10.2} {:>9.2} {:>9.2} {:>8.2}  x={:>6.2} z={:>6.2} vx={:>6.2} vz={:>6.2}",
            t,
            low * 1000.0,
            vy,
            v,
            0.5 * m * v * v,
            b.pos[0],
            b.pos[2],
            b.vel[0],
            b.vel[2]
        );
        if touched && low > 0.5 {
            break; // улетел — дальше неинтересно
        }
        if std::env::var("VF_CCD_TRACE").is_ok() && t <= trace_to {
            let recs = w.gpu.read_ccd_trace();
            for r in &recs {
                if r[0] as u32 == slot as u32 || r[1] as u32 == slot as u32 {
                    println!(
                        "   [ccd] такт {t} стадия {} тело {} партнёр {} | {:?}",
                        r[2] as u32,
                        r[0] as u32,
                        r[1] as u32,
                        &r[3..14]
                    );
                }
            }
        }

        if trace_on && t <= trace_to {
            let recs = w.gpu.trace_read();
            println!("  --- трасса такта {t}: {} записей", recs.len());
            for r in &recs {
                let v = (r.vel[0] * r.vel[0] + r.vel[1] * r.vel[1] + r.vel[2] * r.vel[2])
                    .sqrt();
                println!(
                    "   п{} {:>18}  niz={:8.2} v_y={:7.3} |v|={:7.3} lc={} im={:8.4} w=({:7.2},{:7.2},{:7.2}) py={:7.3} | глуб: n=({:5.2},{:5.2},{:5.2}) pen={:8.2} ln={:8.3} pt.pen={:8.2} j={} pt.y={:7.3} | k0: n.y={:5.2} pen={:8.2} ln={:8.3}",
                    r.sub,
                    voxelforge_world::sim::trace_stage_name(r.stage),
                    r.low() * 1000.0,
                    r.vel[1],
                    v,
                    r.lc,
                    r.im,
                    r.ang[0],
                    r.ang[1],
                    r.ang[2],
                    r.pos[1],
                    r.cd_n[0],
                    r.cd_n[1],
                    r.cd_n[2],
                    r.cd_pen * 1000.0,
                    r.cd_ln,
                    r.cd_point_pen * 1000.0,
                    r.cd_j,
                    r.cd_point[1],
                    r.c0_n[1],
                    r.c0_pen * 1000.0,
                    r.c0_ln,
                );
            }
        }
    }
    println!(
        "\nИТОГ: просадка {:.1} мм · v_y вверх после касания макс {:.2} м/с · прирост |v| {:.2} м/с",
        -min_low * 1000.0,
        worst_up,
        worst_gain
    );
    if e == 0.0 {
        let ok = worst_up <= 0.05 && worst_gain <= 0.05;
        println!(
            "ВЕРДИКТ: {}",
            if ok { "ЧИСТО (нет батута)" } else { "БАТУТ: выталкивание даёт ускорение" }
        );
    }
}
