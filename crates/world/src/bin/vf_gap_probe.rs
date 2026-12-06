// ПРОБА «щель контакта со статикой»: почему тело теряет контакт с полом.
//
// Печатает НА ТАКТ (или на ПОДШАГ) по одному телу: позу, скорость, сдвиг
// позиционной коррекции (`dep[]`), минимум по вершинам тетов и КОНТАКТЫ
// ПОСЛЕДНЕГО ПОДШАГА (число, глубина, нормаль, точка). По этим числам видно,
// ЧЕМ измерена глубина и что сделала коррекция — без догадок.
//
// Режимы:
//   vf-gap-probe snap  <снимок> <id> <подшагов> <итераций> <тактов>
//       сцена из снимка как есть (симптом владельца: тело дрожит и не спит);
//   vf-gap-probe trace <снимок> <id> <y0_мм> <подшагов> <dt_мс> <итераций>
//       тело поставлено на высоту y0 с нулевой скоростью, шаг = ОДИН подшаг
//       (видно, что происходит ВНУТРИ такта с N подшагами);
//   vf-gap-probe hold  <снимок> <id> <y0_мм> <шаг_мм> <n> <подшагов> <итераций>
//       скан по высоте: где контакт ещё ставится и какая глубина читается;
//   vf-gap-probe place <cube|ball> <y0_мм> <подшагов> <итераций> <тактов>
//       тело поставлено на пол с заданной высоты и отпущено (проверка «контакт
//       не теряется после первого касания»).
//
// Переменные: VF_PROBE_CONTACTS=1 — печатать все контакты, VF_PROBE_DT —
// переопределить dt в режиме hold (по умолчанию dt снимка).
use std::path::Path;
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::snapshot::{Scene, SleepRec};
use voxelforge_world::tet::TetBody;

const G: f32 = 9.81;

struct BodyTick {
    y: f32,
    vy: f32,
    cy: f32,
    gap_tet: f32,
    n: usize,
    pen: f32,
    ny: f32,
    ptop: [f32; 3],
    quat: [f64; 4],
    px: f32,
    pz: f32,
    wmag: f32,
    all: Vec<(i32, [f32; 3], f32, [f32; 3])>,
}

/// Минимум по вершинам тетов в мире. `rotated_tets()` даёт теты вокруг ЦЕНТРА
/// тела, позицию прибавляет вызывающий.
fn gap_tet(lb: &LiveBody, pos_y: f32) -> f32 {
    let mut lo = f32::MAX;
    for t in lb.rotated_tets() {
        for v in t {
            lo = lo.min(v[1]);
        }
    }
    lo + pos_y
}

/// Снимок состояния одного тела: ПОЗА И СКОРОСТЬ — С УСТРОЙСТВА (CPU-зеркало
/// живой путь обновляет только на событиях, и рядом со свежей скоростью стояла
/// бы старая поза), сдвиг коррекции — из `dep[]`, контакты — из списка.
fn sample(w: &mut Live, id: u64, _h: f32) -> Option<BodyTick> {
    w.gpu.wait_idle();
    let dep = w.gpu.read_dep_shift();
    let cons = w.gpu.read_contacts();
    let snap = w.gpu.read_bodies();
    let slot = w.bodies.iter().position(|b| b.alive && b.id == id)?;
    let lb = &w.bodies[slot];
    let (px, py, pz, vy, quat, wmag) = match snap.get(slot) {
        Some(g) => (
            g.pos_r[0],
            g.pos_r[1],
            g.pos_r[2],
            g.vel_m[1],
            [
                g.quat[0] as f64,
                g.quat[1] as f64,
                g.quat[2] as f64,
                g.quat[3] as f64,
            ],
            (g.ang_i[0] * g.ang_i[0] + g.ang_i[1] * g.ang_i[1] + g.ang_i[2] * g.ang_i[2]).sqrt(),
        ),
        None => (
            lb.pos[0] as f32,
            lb.pos[1] as f32,
            lb.pos[2] as f32,
            lb.vel[1] as f32,
            lb.quat,
            0.0,
        ),
    };
    let (mut n, mut pen, mut ny) = (0usize, f32::MIN, 0.0f32);
    let mut ptop = [0.0f32; 3];
    for c in &cons[slot] {
        n += 1;
        if c.pen > pen {
            pen = c.pen;
            ny = c.n[1];
            ptop = c.p;
        }
    }
    Some(BodyTick {
        y: py,
        vy,
        cy: dep[slot][1],
        gap_tet: gap_tet(lb, py),
        n,
        pen,
        ny,
        ptop,
        quat,
        px,
        pz,
        wmag,
        all: cons[slot].iter().map(|c| (c.other, c.n, c.pen, c.p)).collect(),
    })
}

fn header() {
    println!(
        "{:>5} {:>10} {:>9} {:>8} {:>9} {:>3} {:>9} {:>6} {:>9}",
        "T", "y", "vy", "c_y", "gap_tet", "n", "pen", "n_y", "p_y"
    );
}

fn row(t: u64, s: &BodyTick) {
    println!(
        "{:5} {:10.5} {:9.5} {:8.3} {:9.3} {:3} {:9.3} {:6.2} {:9.2}",
        t,
        s.y,
        s.vy,
        s.cy * 1000.0,
        s.gap_tet * 1000.0,
        s.n,
        if s.pen == f32::MIN { 0.0 } else { s.pen * 1000.0 },
        s.ny,
        s.ptop[1] * 1000.0
    );
    if std::env::var("VF_PROBE_CONTACTS").is_ok() {
        println!(
            "      p({:.4},{:.4},{:.4}) q({:.5},{:.5},{:.5},{:.5}) w{:.3}",
            s.px, s.y, s.pz, s.quat[0], s.quat[1], s.quat[2], s.quat[3], s.wmag
        );
        for (o, n, pen, p) in &s.all {
            println!(
                "      c: other {o:3} n({:6.3},{:6.3},{:6.3}) pen {:8.3} p_y {:8.3}",
                n[0],
                n[1],
                n[2],
                pen * 1000.0,
                p[1] * 1000.0
            );
        }
    }
}

fn shaders() -> std::path::PathBuf {
    std::env::var("VF_SHADERS")
        .map(Into::into)
        .unwrap_or_else(|_| Path::new("shaders/spv-out").to_path_buf())
}

fn load(path: &str) -> Scene {
    let text = std::fs::read_to_string(path).expect("снимок не читается");
    Scene::from_json(&text).expect("снимок не разобран")
}

fn place_pose(sc: &Scene, id: u64, y_mm: f32) -> Scene {
    let mut s = sc.clone();
    for b in s.bodies.iter_mut() {
        if b.id == id {
            b.pos[1] = y_mm as f64 / 1000.0;
            b.vel = [0.0; 3];
            b.omega = [0.0; 3];
            b.sleep = SleepRec {
                timer: 0.0,
                asleep: false,
                anchor: b.sleep.anchor,
            };
        }
    }
    s
}

/// Такты с ПОЛНЫМ свободным падением после первого касания: `v_y` ушёл ниже
/// `−0.9·g·dt`. Это и есть «контакт потерян на такт».
fn losses(rows: &[BodyTick], dt: f32) -> (usize, f32) {
    let mut touched = false;
    let (mut n, mut worst) = (0usize, 0.0f32);
    for s in rows {
        if s.n > 0 {
            touched = true;
        }
        if touched && s.vy < -0.9 * G * dt {
            n += 1;
            worst = worst.max(-s.vy);
        }
    }
    (n, worst)
}

fn run_snapshot(a: &[String]) {
    let (snap, id) = (&a[0], a[1].parse().expect("id"));
    let (sub, it, ticks): (u32, u32, u64) = (
        a[2].parse().expect("sub"),
        a[3].parse().expect("it"),
        a[4].parse().expect("ticks"),
    );
    let sc = load(snap);
    let mut w = Live::new(&shaders());
    w.restore_snapshot(&sc).expect("снимок не восстановлен");
    header();
    let mut rows = Vec::new();
    for t in 0..ticks {
        w.step(sc.dt, sub, it);
        match sample(&mut w, id, sc.dt) {
            Some(s) => {
                row(t + 1, &s);
                rows.push(s);
            }
            None => {
                println!("{t:5} тело id{id} исчезло");
                break;
            }
        }
    }
    let (l, worst) = losses(&rows, sc.dt);
    let yl: Vec<f32> = rows.iter().map(|s| s.y).collect();
    let rng = 1000.0
        * (yl.iter().cloned().fold(f32::MIN, f32::max)
            - yl.iter().cloned().fold(f32::MAX, f32::min));
    println!(
        "# ИТОГ: размах y {rng:.2} мм за {} тактов, тактов с полным падением после касания {l} (max|vy| {worst:.3})",
        rows.len()
    );
}

fn run_trace(a: &[String]) {
    let (snap, id) = (&a[0], a[1].parse().expect("id"));
    let y0: f32 = a[2].parse().expect("y0");
    let n: usize = a[3].parse().expect("n");
    let dt_ms: f32 = a[4].parse().expect("dt_ms");
    let it: u32 = a[5].parse().expect("it");
    let sc = load(snap);
    let mut w = Live::new(&shaders());
    w.restore_snapshot(&place_pose(&sc, id, y0))
        .expect("снимок не восстановлен");
    let dt = dt_ms / 1000.0;
    header();
    let mut rows = Vec::new();
    for k in 0..n {
        w.step(dt, 1, it);
        match sample(&mut w, id, dt) {
            Some(s) => {
                row(k as u64 + 1, &s);
                rows.push(s);
            }
            None => {
                println!("тело исчезло");
                break;
            }
        }
    }
    let (l, worst) = losses(&rows, dt);
    println!("# ИТОГ: подшагов с полным падением после касания {l} (max|vy| {worst:.3})");
}

fn run_hold(a: &[String]) {
    let (snap, id) = (&a[0], a[1].parse().expect("id"));
    let y0: f32 = a[2].parse().expect("y0");
    let dy: f32 = a[3].parse().expect("dy");
    let n: usize = a[4].parse().expect("n");
    let (sub, it): (u32, u32) = (a[5].parse().expect("sub"), a[6].parse().expect("it"));
    let sc = load(snap);
    let dt: f32 = std::env::var("VF_PROBE_DT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(sc.dt);
    let mut w = Live::new(&shaders());
    println!("# hold: dt {dt}");
    header();
    for k in 0..n {
        let y = y0 + dy * k as f32;
        w.restore_snapshot(&place_pose(&sc, id, y))
            .expect("снимок не восстановлен");
        w.step(dt, sub, it);
        match sample(&mut w, id, dt / sub as f32) {
            Some(s) => {
                println!("# y0 {y:8.2} мм");
                row(k as u64 + 1, &s);
            }
            None => println!("# y0 {y:8.2} тело исчезло"),
        }
    }
}

fn run_place(a: &[String]) {
    let shape = a[0].as_str();
    let y0: f32 = a[1].parse().expect("y0");
    let (sub, it, ticks): (u32, u32, u64) = (
        a[2].parse().expect("sub"),
        a[3].parse().expect("it"),
        a[4].parse().expect("ticks"),
    );
    let tb = match shape {
        "cube" => TetBody::cube([0.0, 0.0, 0.0], 4, 2),
        "ball" => TetBody::ball([0.0, 0.0, 0.0], 0.14, 2),
        other => panic!("форма {other} не знаю"),
    };
    let mut w = Live::new(&shaders());
    /* В стороне от плиты дефолтной сцены (центр мира занят ею). */
    let id = match w.spawn_tet(&tb, [3.0, y0 as f64 / 1000.0, 0.0], [0.0; 3], Kind::Shard) {
        Some(slot) => w.bodies[slot].id,
        None => {
            println!("тело не создано");
            return;
        }
    };
    let dt = 0.05f32;
    println!("# place {shape} y0 {y0} мм, подшагов {sub}, итераций {it}, id {id}");
    header();
    let mut rows = Vec::new();
    for t in 0..ticks {
        w.step(dt, sub, it);
        match sample(&mut w, id, dt / sub as f32) {
            Some(s) => {
                row(t + 1, &s);
                rows.push(s);
            }
            None => {
                println!("тело исчезло");
                break;
            }
        }
    }
    let (l, worst) = losses(&rows, dt);
    let last: Vec<f32> = rows.iter().rev().take(10).map(|s| s.y).collect();
    let y_end = last.iter().cloned().sum::<f32>() / last.len().max(1) as f32;
    println!(
        "# ИТОГ: y_конца {:.2} мм, тактов с полным падением после касания {l} (max|vy| {worst:.3})",
        y_end * 1000.0
    );
}


/// КЛАДКА/СТОЛБ/КУЧА: N кубов 0.3 м на полу. Число — МАКСИМАЛЬНОЕ
/// проникновение по всем контактам в конце прогона (мм) и макс |v|: по ним
/// видно, не стал ли контакт мягче/жёстче после правки.
fn run_pile(a: &[String]) {
    let mode = a[0].as_str();
    let n: usize = a[1].parse().expect("n");
    let (sub, it, ticks): (u32, u32, u64) = (
        a[2].parse().expect("sub"),
        a[3].parse().expect("it"),
        a[4].parse().expect("ticks"),
    );
    let mut w = Live::new(&shaders());
    let edge = 0.30f64;
    let mut placed = 0usize;
    for k in 0..n {
        let (x, y, z) = match mode {
            "stack" => (3.0, 0.0 + edge * 0.5 + edge * 1.01 * k as f64, 0.0),
            "wall" => {
                let row = k / 3;
                let col = k % 3;
                (3.0 + (col as f64 - 1.0) * edge + (row % 2) as f64 * edge * 0.5,
                 edge * 0.5 + edge * 1.01 * row as f64,
                 0.0)
            }
            _ => {
                let i = k % 4;
                let j = k / 4;
                (3.0 + (i as f64 - 1.5) * edge * 1.02,
                 edge * 0.5 + edge * 1.01 * j as f64,
                 (i as f64 - 1.5) * edge * 0.3)
            }
        };
        let tb = TetBody::cube([0.0, 0.0, 0.0], 4, 2);
        if w.spawn_tet(&tb, [x, y, z], [0.0; 3], Kind::Shard).is_some() {
            placed += 1;
        }
    }
    let dt = 0.05f32;
    println!("# pile {mode} {placed} тел, подшагов {sub}, итераций {it}, тактов {ticks}");
    for _ in 0..ticks {
        w.step(dt, sub, it);
    }
    w.gpu.wait_idle();
    let dep = w.gpu.read_dep_shift();
    let cons = w.gpu.read_contacts();
    let snap = w.gpu.read_bodies();
    let (mut maxpen, mut maxv, mut awake) = (0.0f32, 0.0f32, 0usize);
    for slot in 0..w.bodies.len() {
        if !w.bodies[slot].alive {
            continue;
        }
        for c in &cons[slot] {
            maxpen = maxpen.max(c.pen);
        }
        if let Some(g) = snap.get(slot) {
            let v = (g.vel_m[0] * g.vel_m[0] + g.vel_m[1] * g.vel_m[1] + g.vel_m[2] * g.vel_m[2]).sqrt();
            maxv = maxv.max(v);
            if g.misc[1] < 0.5 {
                awake += 1;
            }
            if dep[slot][3] > 0.0 {
                awake += 0;
            }
        }
    }
    println!(
        "# ИТОГ: макс проникновение {:.2} мм, макс |v| {:.3} м/с, бодрствуют {awake}",
        maxpen * 1000.0,
        maxv
    );
}

/// ПЛОТНАЯ КУЧА + ИСХОД ПАР: сколько пар прошло оболочку, сколько из них дало
/// настоящий SDF-контакт, сколько «пустых» (оболочка пропустила, контакта нет)
/// и сколько пар вообще не проверялось тестом плоскостями (прошли сферой).
///
/// Дебаггер включается ДО старта (`VF_DBG=1`): тогда кольцо хранит запись
/// каждого такта, и все числа берутся из неё — те же счётчики, что видит HUD.
///   vf-gap-probe pairs <n> <sub> <it> <ticks>
fn run_pairs(a: &[String]) {
    unsafe { std::env::set_var("VF_DBG", "1") };
    let n: usize = a[0].parse().expect("n");
    let (sub, it, ticks): (u32, u32, u64) = (
        a[1].parse().expect("sub"),
        a[2].parse().expect("it"),
        a[3].parse().expect("ticks"),
    );
    let mut w = Live::new(&shaders());
    /* Плотная укладка: куб 0.3 м, шаг 0.31 — тела стоят стенкой друг на друге
     * и садятся в кучу за десяток тактов. Это не «столб»: соседей по всем трём
     * осям столько же, сколько на экране владельца. */
    let edge = 0.30f64;
    let gap = 0.31f64;
    let mut placed = 0usize;
    for k in 0..n {
        let (i, j, l) = ((k % 5) as f64, ((k / 5) % 4) as f64, (k / 20) as f64);
        let (x, y, z) = (
            3.0 + (i - 2.0) * gap,
            edge * 0.5 + l * gap,
            (j - 1.5) * gap,
        );
        let tb = TetBody::cube([0.0, 0.0, 0.0], 4, 2);
        if w.spawn_tet(&tb, [x, y, z], [0.0; 3], Kind::Shard).is_some() {
            placed += 1;
        }
    }
    let dt = 0.05f32;
    println!(
        "# pairs: {placed} тел (плотная куча), подшагов {sub}, итераций {it}, тактов {ticks}"
    );
    let (mut shell, mut contact, mut empty, mut skip, mut sphere, mut stale) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut pn, mut vn) = (0u64, 0u64);
    let mut peak = 0u64;
    for t in 0..ticks {
        w.step(dt, sub, it);
        let Some(rec) = w.dbg.last() else { continue };
        shell += rec.pairs_shell as u64;
        contact += rec.pairs_contact as u64;
        empty += rec.pairs_nocontact as u64;
        skip += rec.pairs_support_skip as u64;
        sphere += rec.pairs_sphere_ok as u64;
        stale += rec.pairs_stale as u64;
        pn += rec.pairs_parts_none as u64;
        vn += rec.pairs_verts_none as u64;
        peak = peak.max(rec.pairs_shell as u64);
        if std::env::var_os("VF_PAIRS_LOG").is_some() {
            println!(
                "[pairs] такт {t}: оболочка {} · контакт {} · пустых {} · PAIR_VIOL {} · PAIR_STALE {}",
                rec.pairs_shell,
                rec.pairs_contact,
                rec.pairs_nocontact,
                rec.pairs_sphere_ok,
                rec.pairs_stale
            );
        }
    }
    let pct = |v: u64| {
        if shell == 0 {
            0.0
        } else {
            100.0 * v as f64 / shell as f64
        }
    };
    println!(
        "# ИТОГ за {ticks} тактов: оболочка {shell} · SDF-контакт {contact} · пустых {empty} ({:.1}%) · без теста плоскостями {sphere} ({:.1}%; whole {pn} · нет вершин {vn}, скип пар частей {skip}) · PAIR_VIOL {sphere} · PAIR_STALE {stale} · пик оболочки за такт {peak}",
        pct(empty),
        pct(sphere)
    );
}

fn main() {
    if voxelforge_world::config::print_config_requested() {
        voxelforge_world::config::print_all();
        return;
    }
    voxelforge_world::config::load();
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        eprintln!("usage: vf-gap-probe snap|trace|hold|place|pairs ... (см. шапку файла)");
        std::process::exit(2);
    }
    match a[0].as_str() {
        "snap" => run_snapshot(&a[1..]),
        "trace" => run_trace(&a[1..]),
        "hold" => run_hold(&a[1..]),
        "place" => run_place(&a[1..]),
        "pile" => run_pile(&a[1..]),
        "pairs" => run_pairs(&a[1..]),
        other => eprintln!("режим {other} не знаю"),
    }
}
