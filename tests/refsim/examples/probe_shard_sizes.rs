// Замер РАСПРЕДЕЛЕНИЯ размеров осколков: тот же выстрел, что в
// `tests/live.rs::first_shot_breaks_the_whole_plate` (плита, попадание в центр,
// 90 кадров). Служит обоснованием порога «крупнейший осколок» в этом тесте:
// там стоит 75% плиты, и число взято отсюда.
//
//   VF_SHADERS=shaders/spv-out RUNS=10 \
//     cargo run --release --example probe_shard_sizes
//
// Печатает размеры осколков по прогонам и сводку (min/median/p95/max).
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS / shaders/spv-out)");
    let runs: usize = std::env::var("RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let mut maxima: Vec<usize> = Vec::new();
    let mut plate = 0usize;
    for r in 0..runs {
        let mut w = Live::new(&sh);
        plate = w.bodies[0].tets.len();
        let p = w.bodies[0].pos;
        assert!(w.shoot([p[0] - 4.0, p[1], p[2]], [1.0, 0.0, 0.0], 26.0));
        for _ in 0..90 {
            w.step(1.0 / 60.0, 4, 10);
        }
        let mut sizes: Vec<usize> = w
            .bodies
            .iter()
            .filter(|b| b.alive && b.kind != Kind::Bullet)
            .map(|b| b.tets.len())
            .collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let big = sizes.first().copied().unwrap_or(0);
        maxima.push(big);
        println!(
            "run {r}: плита {plate} тетов, трещин {}, тел {}, крупнейший {big} ({:.1}% плиты)",
            w.cracks,
            sizes.len(),
            100.0 * big as f64 / plate as f64
        );
        println!("  размеры: {:?}", sizes);
    }
    maxima.sort_unstable();
    let n = maxima.len();
    let at = |q: f64| maxima[((n as f64 - 1.0) * q).round() as usize];
    println!("\nкрупнейшие осколки: {:?}", maxima);
    println!(
        "плита {plate} тетов · min {} · медиана {} · p95 {} · max {}",
        maxima[0],
        at(0.5),
        at(0.95),
        maxima[n - 1]
    );
}
