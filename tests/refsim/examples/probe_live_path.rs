// ЖИВОЙ ПУТЬ: выстрел в куб + РАСКОЛ + 200 тактов, с проверкой на мусор.
//
// ЗАЧЕМ. В игре владелец видел: шар не летит, куб раскалывается, и ВСЁ
// схлопывается в одну точку в центре с мерцанием. Ни одна из проб этого не
// ловила, потому что ни одна не делала того, что делает игра: ВЫСТРЕЛ в тело
// и РАСКОЛ, то есть рождение НОВЫХ тел в рантайме.
//
// ЧТО ПРОВЕРЯЕТСЯ после каждого такта, для каждого живого тела:
//   * pos / quat / vel / ω — конечные числа (NaN/Inf — сразу провал);
//   * |v| ≤ VMAX и |ω| ≤ WMAX (взрыв скорости — провал);
//   * «телепорт в центр»: тело было дальше 0.5 м от начала координат, а стало
//     ближе 0.05 м за один такт — провал (это и есть «стянуло в центр»).
//
//   cargo run --release -p voxelforge-refsim --example probe_live_path
//   VF_TICKS=200 VF_SPEED=26 VF_FRACTURE=1 — параметры
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

const VMAX: f64 = 120.0;
const WMAX: f64 = 300.0;

fn env_u32(n: &str, d: u32) -> u32 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn env_f64(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn finite(x: f64) -> bool {
    x.is_finite()
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let ticks = env_u32("VF_TICKS", 200) as usize;
    let speed = env_f64("VF_SPEED", 26.0);
    let dt = 1.0f32 / 20.0;
    let (sub, it) = (2u32, 50u32);

    let mut w = Live::new(&sh);
    w.set_fracture(true);

    /* ЦЕЛЬ: куб 0.56 в центре, стоит на полу. */
    let size = env_u32("VF_SIZE", 4).max(2) as i32;
    let cube = TetBody::cube([0.0, 0.0, 0.0], size, 1);
    let (lo, hi) = cube.bounds();
    let half = (0.5 * (hi[1] - lo[1])) as f64;
    let Some(target) = w.spawn_tet(&cube, [0.0, half + 0.001, 0.0], [0.0; 3], Kind::Shard) else {
        println!("куб не создан");
        return;
    };
    /* ПОЛЕ ЦЕЛИ: у крупного тела оно может упираться в бюджет узлов.
     * Печатаем факт (dims, шаг, толщина), а не догадку. */
    if let Some(f) = w.bodies[target].sdf.as_ref() {
        let dims = f.dims;
        let nodes = dims[0] as usize * dims[1] as usize * dims[2] as usize;
        println!(
            "  поле цели: dims {dims:?} · узлов {nodes} · шаг {:.4} м · габарит сцены {:.3}",
            f.step as f64,
            (dims[0] as f64 - 1.0) * f.step as f64
        );
        /* САНИТАРНЫЙ ОСМОТР ПОЛЯ — ДО физики. Значения поля — расстояния в
         * метрах; всё, что вне [−габарит, +габарит], это мусор заливки (не
         * записано / не тот индекс), а не геометрия. Печатаем ФАКТ, потому
         * что «NaN только у 39³» одинаково объясняется и мусором в поле, и
         * вырожденной арифметикой контакта. */
        let n = f.val.len();
        let bad = f.val.iter().filter(|v| !v.is_finite()).count();
        let big = f
            .val
            .iter()
            .filter(|v| v.is_finite() && v.abs() > 5.0 * f.step)
            .count();
        let mx = f.val.iter().fold(0.0f32, |m, v| if v.is_finite() { m.max(v.abs()) } else { m });
        println!(
            "  поле цели: значений {n} · NaN {bad} · |v| > 5·шаг: {big} · max|v| {mx:.4} м"
        );
    } else {
        println!("  поле цели: НЕТ");
    }
    for _ in 0..10 {
        w.step(dt, sub, it);
    }

    /* ВЫСТРЕЛ с 1.2 м в сторону куба. */
    if !w.shoot([-1.2, half + 0.05, 0.0], [1.0, 0.0, 0.0], speed) {
        println!("выстрел отклонён");
        return;
    }
    println!(
        "цель {target} · куб ({size} узлов) в центре · выстрел {speed:.0} м/с · тактов {ticks} · \
         подшагов {sub} · итераций {it}"
    );

    let mut fail = 0usize;
    let mut maxv = 0.0f64;
    let mut maxw = 0.0f64;
    for t in 0..ticks {
        let before: Vec<[f64; 3]> = w.bodies.iter().map(|b| b.pos).collect();
        w.step(dt, sub, it);
        /* угловая скорость живёт только на устройстве */
        let snap = w.gpu.read_bodies();

        for i in 0..w.bodies.len() {
            let b = &w.bodies[i];
            if !b.alive {
                continue;
            }
            let p = b.pos;
            let q = b.quat;
            let v = b.vel;
            let om = if i < snap.len() {
                [snap[i].ang_i[0] as f64, snap[i].ang_i[1] as f64, snap[i].ang_i[2] as f64]
            } else {
                [0.0; 3]
            };
            let vn = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let wn = (om[0] * om[0] + om[1] * om[1] + om[2] * om[2]).sqrt();
            maxv = maxv.max(vn);
            maxw = maxw.max(wn);

            let mut bad = Vec::new();
            if !(finite(p[0]) && finite(p[1]) && finite(p[2])) {
                bad.push(format!("pos=({},{},{})", p[0], p[1], p[2]));
            }
            if !(finite(q[0]) && finite(q[1]) && finite(q[2]) && finite(q[3])) {
                bad.push("quat".into());
            }
            if !finite(vn) {
                bad.push("vel".into());
            }
            if !finite(wn) {
                bad.push("ang".into());
            }
            if vn > VMAX {
                bad.push(format!("|v|={vn:.0}"));
            }
            if wn > WMAX {
                bad.push(format!("|ω|={wn:.0}"));
            }
            /* телепорт в центр */
            if i < before.len() {
                let b0 = before[i];
                let d0 = (b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2]).sqrt();
                let d1 = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                if d0 > 0.5 && d1 < 0.05 {
                    bad.push(format!("ТЕЛЕПОРТ в центр: {d0:.2} м → {d1:.3} м"));
                }
            }
            if !bad.is_empty() {
                fail += 1;
                let kind = if b.kind == Kind::Bullet { "снаряд" } else { "тело" };
                println!(
                    "  ТАКТ {} · {kind} {i} ({:.2},{:.2},{:.2}) · {}",
                    t + 1,
                    p[0],
                    p[1],
                    p[2],
                    bad.join(" · ")
                );
                if fail >= 10 {
                    println!("  ... (дальше не печатаю)");
                    break;
                }
            }
        }
        if fail >= 10 {
            break;
        }
    }

    let alive = w.bodies.iter().filter(|b| b.alive).count();
    let shards = w.bodies.iter().filter(|b| b.alive && b.kind != Kind::Bullet).count();
    println!("ИТОГ живой путь: тел {alive} (без снарядов {shards}) · max|v| {maxv:.1} · max|ω| {maxw:.1} · нарушений {fail}");
    if fail > 0 {
        std::process::exit(1);
    }
}
