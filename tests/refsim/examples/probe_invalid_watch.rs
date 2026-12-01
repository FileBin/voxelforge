// СТОРОЖ ПРОТИВ NaN: «лучше потерять одно тело, чем весь мир».
//
// Политика владельца, проверяемая этой пробой:
//   * тело с NaN/inf в позе или скорости УНИЧТОЖАЕТСЯ СРАЗУ (слот
//     освобождается, как при деспавне), а мир продолжает считать;
//   * в лог уходит ОДНА строка `[invalid] tick N · body ID · kind · NaN: ...`
//     (красная только в терминале — см. `invalid_color`);
//   * счётчик уничтоженных виден в F3 как `!! INVALID n`.
//
// Порча вносится ИСКУССТВЕННО (запись NaN в позу тела на устройстве): так
// проверяется САМ СТОРОЖ, независимо от того, есть ли на текущем коммите
// источник нечисел. Иначе тест «проходит» просто потому, что NaN не случился.
//
//   VF_SHADERS=… VF_TICKS=60 ./target/release/examples/probe_invalid_watch
//
// Приёмка (печатается в ИТОГе):
//   убито 1 · живой мир да · тела после 8 (или сколько было) · NaN 0
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

fn env_u32(n: &str, d: u32) -> u32 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn finite(x: f32) -> bool {
    x.is_finite()
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS");
    let ticks = env_u32("VF_TICKS", 60) as usize;
    let dt = 1.0f32 / 20.0;
    let (sub, it) = (2u32, 50u32);

    let mut w = Live::new(&sh);
    w.set_fracture(true);
    /* Немного тел: цель на полу и два осколка рядом. Мир обязан пережить
     * потерю одного из них. */
    let cube = TetBody::cube([0.0, 0.0, 0.0], 4, 1);
    let (lo, hi) = cube.bounds();
    let half = (0.5 * (hi[1] - lo[1])) as f64;
    let target = w
        .spawn_tet(&cube, [0.0, half + 0.001, 0.0], [0.0; 3], Kind::Target)
        .expect("цель не создана");
    let shard = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
    let s1 = w.spawn_tet(&shard, [0.6, 0.20, 0.0], [0.0; 3], Kind::Shard);
    let s2 = w.spawn_tet(&shard, [-0.6, 0.20, 0.0], [0.0; 3], Kind::Shard);
    for _ in 0..10 {
        w.step(dt, sub, it);
    }
    let alive_before = w.alive_count();
    println!(
        "  тела: цель {target} · осколки {s1:?}/{s2:?} · живых {alive_before} · тактов {ticks}"
    );

    /* ПОРЧА: пишем NaN в ПОЗУ цели прямо на устройстве. Поза в `GpuBody`
     * лежит первым vec4 (`pos_r`), поэтому биты NaN кладём в его xyz. */
    let mut bad = w.gpu.read_bodies();
    if target >= bad.len() {
        println!("  ИТОГ: цель вне буфера тел — проба не имеет смысла");
        return;
    }
    bad[target].pos_r[0] = f32::NAN;
    bad[target].vel_m[1] = f32::NAN;
    w.gpu.write_slots(&[(target, bad[target])]);
    w.gpu.wait_idle();
    {
        let back = w.gpu.read_bodies();
        println!(
            "  порча: цель {target} на устройстве pos({:?},{:?},{:?}) vel.y {:?}",
            back[target].pos_r[0], back[target].pos_r[1], back[target].pos_r[2],
            back[target].vel_m[1]
        );
    }

    /* ТАКТЫ ПОСЛЕ ПОРЧИ: сторож смотрит тела в конце такта, хост решает в
     * начале следующего — одного-двух тактов хватает. */
    let mut killed_at: Option<usize> = None;
    for t in 0..ticks {
        w.step(dt, sub, it);
        if killed_at.is_none() && w.despawn_invalid > 0 {
            killed_at = Some(t + 1);
        }
    }
    let snap = w.gpu.read_bodies();
    let mut nan = 0usize;
    let mut live_bad = 0usize;
    for i in 0..w.bodies.len() {
        if !w.bodies[i].alive || i >= snap.len() {
            continue;
        }
        live_bad += 1;
        let p = snap[i].pos_r;
        let v = snap[i].vel_m;
        if !(finite(p[0]) && finite(p[1]) && finite(p[2]))
            || !(finite(v[0]) && finite(v[1]) && finite(v[2]))
        {
            nan += 1;
        }
    }
    let alive_after = w.alive_count();
    let ok = w.despawn_invalid == 1 && killed_at.is_some() && nan == 0 && alive_after >= 1;
    println!(
        "ИТОГ сторож: убито {} · такт {:?} · живой мир {} · тел было {} стало {} · NaN в позах {} · {}",
        w.despawn_invalid,
        killed_at,
        if alive_after >= 1 { "да" } else { "НЕТ" },
        alive_before,
        alive_after,
        nan,
        if ok { "OK" } else { "ПРОВАЛ" }
    );
    let _ = live_bad;
}
