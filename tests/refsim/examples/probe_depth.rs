// Глубина контакта на плоских телах — числами.
//
//   probe_depth   — таблица «фактическое / CPU-оракул / GPU» для куба 0.28 на
//                   плите при заглублениях 0.01/0.03/0.05/0.09, шара r=0.14 с
//                   частичным перекрытием и осколка с плоской наклонной гранью;
//                   плюс расхождение CPU↔GPU в миллиметрах.
//
// «Фактическое» меряется НЕЗАВИСИМО от оракула: по запечённым полям ищется
// ноль поля каждой поверхности вдоль вертикали (шаг + бисекция), заглубление =
// верх плиты минус низ тела.
//
// Сцена — как в движке (Live: плита 1.12 м на полу), тело кладётся spawn_tet.
// GPU считает контакты в одном коротком такте; CPU-оракул считается на тех же
// позах. На каждый случай — СВЕЖИЙ мир: тела из прошлой строки иначе влезают в
// пары и портят замер.
use std::sync::OnceLock;

use voxelforge_world::field::NodeField;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sdf_contact::contacts;
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

/// Мировой y первого нуля поля вдоль вертикали от `y0` в сторону `dir` (±1).
fn cross_y(f: &NodeField, o: [f32; 3], x: f32, z: f32, y0: f32, dir: f32) -> f32 {
    let at = |y: f32| f.sample_m([(x - o[0]) / f.step, (y - o[1]) / f.step, (z - o[2]) / f.step]);
    let s0 = at(y0);
    let (mut a, mut y) = (y0, y0);
    for _ in 0..20000 {
        y += dir * 0.0005;
        if at(y) * s0 <= 0.0 {
            break;
        }
        a = y;
    }
    let mut b = y;
    for _ in 0..40 {
        let m = 0.5 * (a + b);
        if at(m) * s0 > 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

/// Тело с наклонной ПЛОСКОЙ гранью снизу (срез полупространством).
fn cut(tb: &TetBody, n: [f32; 3], d_nodes: f32) -> TetBody {
    let mut out = tb.clone();
    out.sdf = OnceLock::new();
    let f = voxelforge_world::field::intersect_plane(tb.sdf(), n, d_nodes);
    let _ = out.sdf.set(f);
    out
}

struct Row {
    name: String,
    fact: Option<f32>,
    cpu: f32,
    gpu: f32,
    cpu_n: usize,
    gpu_n: usize,
}

/// Один случай: свежий мир, тело кладётся низом на `plate_top - want`.
/// `low` — локальный (в системе поля) y низшей точки тела.
fn run(name: &str, body: &TetBody, low: f32, want: f64) -> Row {
    let sh = find_shaders(None).unwrap();
    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);
    w.step(0.01, 1, 4);
    w.gpu.wait_idle();

    let pf = w.bodies[0].sdf.as_ref().unwrap().clone();
    let ppos = w.bodies[0].pos;
    /* НАЧАЛО ПОЛЯ В МИРЕ = pos + sdf_shift, а не pos: у тела из BCC-тетов
     * центроид смещён от центра куба на 4/3 узла (0.0467 м при шаге 0.035), и
     * движок сдвигает поле на эту величину (node_to_world в sdf_contact.comp).
     * Пренебречь нельзя: у шара сдвиг нулевой, у плиты — 4.67 см, и пара
     * «шар на плите» мерилась бы на 4.67 см глубже, чем есть. */
    let psh = w.bodies[0].sdf_shift;
    let po = [ppos[0] as f32 + psh[0], ppos[1] as f32 + psh[1], ppos[2] as f32 + psh[2]];
    let plate_top = cross_y(&pf, po, 0.0, 0.0, po[1], 1.0);

    /* тот же сдвиг у нового тела (считается так же, как в Live) */
    let c = body.world_centroid();
    let bsh = [
        body.origin[0] - c[0] as f32,
        body.origin[1] - c[1] as f32,
        body.origin[2] - c[2] as f32,
    ];
    let y = plate_top as f64 - low as f64 - want - bsh[1] as f64;
    let slot = w
        .spawn_tet(body, [0.0, y, 0.0], [0.0; 3], Kind::Target)
        .expect("нет слота под тело");
    let o = [bsh[0], y as f32 + bsh[1], bsh[2]];

    /* факт — по полям, независимо от оракула */
    let fact = plate_top - cross_y(body.sdf(), o, 0.0, 0.0, o[1], -1.0);
    let cpu_cs = contacts(&pf, po, body.sdf(), o, 24);
    let cpu = cpu_cs.iter().fold(f32::MIN, |m, c| m.max(c.depth));

    w.step(0.0004, 1, 1);
    w.gpu.wait_idle();
    if std::env::var("VF_VERBOSE").is_ok() {
        let pr = w.gpu.read_sdf_pairs();
        println!(
            "  {name}: тел {} · пар SDF {} · слоты {:?}",
            w.bodies.len(),
            pr.len(),
            w.bodies
                .iter()
                .map(|b| (b.id as i32, b.alive, b.kind as u8))
                .collect::<Vec<_>>()
        );
        println!("  {name}: пары {:?}", pr);
    }
    if std::env::var("VF_VERBOSE").is_ok() {
        println!("  {name}: сдвиг тела расчёт {bsh:?} · в мире {:?}", w.bodies[slot].sdf_shift);
    }
    let cs = w.gpu.read_contacts();
    let gpu_cs: Vec<_> = cs[slot].iter().filter(|c| c.other == 0).copied().collect();
    let gpu = gpu_cs.iter().fold(f32::MIN, |m, c| m.max(c.pen));
    if std::env::var("VF_VERBOSE").is_ok() {
        println!(
            "  {name}: CPU {} контактов: {:?}",
            cpu_cs.len(),
            cpu_cs
                .iter()
                .map(|c| (
                    (c.depth * 1000.0).round() / 1000.0,
                    (c.n[1] * 100.0).round() / 100.0
                ))
                .collect::<Vec<_>>()
        );
        println!(
            "  {name}: GPU {} контактов: {:?}",
            gpu_cs.len(),
            gpu_cs
                .iter()
                .map(|c| ((c.pen * 1000.0).round() / 1000.0, (c.n[1] * 100.0).round() / 100.0))
                .collect::<Vec<_>>()
        );
    }
    Row {
        name: name.to_string(),
        fact: Some(fact),
        cpu,
        gpu,
        cpu_n: cpu_cs.len(),
        gpu_n: gpu_cs.len(),
    }
}

fn main() {
    let mut rows: Vec<Row> = Vec::new();

    /* ---------- куб 0.28 на плите ---------- */
    for want in [0.01f64, 0.03, 0.05, 0.09] {
        let probe = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
        let low = cross_y(probe.sdf(), [0.0; 3], 0.0, 0.0, 0.0, -1.0);
        let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
        rows.push(run(&format!("куб 0.28, d={want:.2}"), &cube, low, want));
    }

    /* ---------- шар r=0.14, низ на 0.05 ниже верха плиты ---------- */
    {
        let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
        let low = cross_y(ball.sdf(), ball.origin, 0.0, 0.0, 0.0, -1.0);
        rows.push(run("шар r=0.14, d=0.05", &ball, low, 0.05));
    }

    /* ---------- осколок с плоской наклонной гранью ---------- */
    {
        let base = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
        let m = [0.35f32, 1.0, 0.15];
        let ml = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
        let n = [m[0] / ml, m[1] / ml, m[2] / ml];
        /* держим часть куба ВЫШЕ плоскости через (0,-0.05,0) с нормалью n:
         * intersect_plane держит n·p <= d, значит нормаль -n и d = -n·p0 */
        let p0 = [0.0f32, -0.05, 0.0];
        let d_nodes = (n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2]) / base.sdf().step;
        let shard = cut(&base, [-n[0], -n[1], -n[2]], -d_nodes);
        let low = cross_y(shard.sdf(), shard.origin, 0.0, 0.0, 0.0, -1.0);
        rows.push(run("осколок, наклонная грань", &shard, low, 0.05));
    }

    println!();
    println!(
        "| тело | факт, м | CPU, м | GPU, м | CPU−факт | GPU−факт | CPU−GPU | точек CPU/GPU |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut worst = 0.0f32;
    for r in &rows {
        let (cf, gf) = match r.fact {
            Some(f) => (
                format!("{:+.1} мм", (r.cpu - f) * 1000.0),
                format!("{:+.1} мм", (r.gpu - f) * 1000.0),
            ),
            None => ("—".into(), "—".into()),
        };
        worst = worst.max((r.cpu - r.gpu).abs());
        println!(
            "| {} | {} | {:.4} | {:.4} | {} | {} | {:+.1} мм | {}/{} |",
            r.name,
            r.fact
                .map(|f| format!("{f:.4}"))
                .unwrap_or_else(|| "—".into()),
            r.cpu,
            r.gpu,
            cf,
            gf,
            (r.cpu - r.gpu) * 1000.0,
            r.cpu_n,
            r.gpu_n
        );
    }
    println!();
    println!("худшее расхождение CPU↔GPU: {:.1} мм", worst * 1000.0);
}
