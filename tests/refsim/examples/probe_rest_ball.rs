// ПОКОЙ И УДАР ОДНОГО ТЕЛА на полу — ОДНИ И ТЕ ЖЕ числа для ВСЕХ форм.
//
// Сцена — как у probe_under_shard/roll: мир с плитой, пол — плоскость y = 0
// (нижняя грань ящика). Тело ставится так, что его САМАЯ НИЖНЯЯ ТОЧКА
// ИЗОПОВЕРХНОСТИ на 1 мм выше пола, без скорости (или с ударной скоростью).
//
// Форма выбирается флагом `VF_SHAPE`:
//   ball   — шар r=0.14 (по умолчанию; числа совпадают с прежней пробой)
//   cube   — куб 0.28
//   plate  — тонкая пластина 1.75 см (5 узлов поля по толщине)
//   shard  — плоский осколок ~3.5 см с косым срезом
//   wedge  — клин (куб, срезанный наклонной плоскостью)
//
// Меряется НЕ по центру тела, а по САМОЙ НИЖНЕЙ ТОЧКЕ ПОВЕРХНОСТИ: она
// считается на CPU тем же спуском по полю тела (шаг |f| + бисекция), что и в
// шейдере. Поэтому «в полу» = −min_y поверхности, «выброс» = max(min_y), и эти
// числа сравнимы между формами с разной высотой центра.
//
//   VF_SHAPE=ball|cube|plate|shard|wedge
//   VF_TICKS=120 VF_EVERY=10 VF_SUB=2 VF_IT=50
//   VF_SPIN=4         — начальная угловая скорость, рад/с (ось VF_SPIN_AXIS)
//   VF_SPIN_AXIS=y|x|z
//   VF_MODE=rest|impact|both   (impact — удар о пол: VF_SPEEDS=10,26)
//   VF_DROP_H=0.05    — высота низа поверхности над полом в начале удара
//
// Числа отчёта (одинаковый набор на каждую форму):
//   покой  — макс проникновение, макс выброс, ω по тактам и спад за 50,
//            монотонность спада ω, макс |Δv| за такт, сдвиг центра;
//   удар   — макс проникновение, провал (низ поверхности ниже пола), ω после
//            удара в долях физической оценки |J|·r/I (r = √(I/m), J = m·v).
use voxelforge_world::field::NodeField;
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{Tet, TetBody};

fn env_u32(name: &str, def: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
fn env_f64(name: &str, def: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

/// Значение поля тела в МИРОВОЙ точке, метры (внутри отрицательно).
/// Формула — как в `tests/live.rs::penetration` и в шейдере `static_emit`.
fn field_world(
    f: &NodeField,
    shift: [f32; 3],
    q: [f64; 4],
    pos: [f64; 3],
    p: [f64; 3],
) -> Option<f32> {
    let rel = [p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]];
    let l = rot_inv(q, rel);
    let node = [
        (l[0] as f32 - shift[0]) / f.step,
        (l[1] as f32 - shift[1]) / f.step,
        (l[2] as f32 - shift[2]) / f.step,
    ];
    if (0..3).any(|k| {
        node[k] < f.lo[k] as f32 - 0.5
            || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5
    }) {
        return None;
    }
    Some(f.sample(node) * f.step)
}

/// ОПОРА по полю вдоль мирового направления `dir`: расстояние от центра тела
/// до изоповерхности. Скан с шагом четверть узла (тонкое тело нельзя
/// проскочить), внутри тела — спуск по |f|, в конце бисекция.
fn support(
    f: &NodeField,
    shift: [f32; 3],
    q: [f64; 4],
    pos: [f64; 3],
    dir: [f64; 3],
) -> Option<f64> {
    let half = (0..3)
        .map(|k| 0.5 * (f.dims[k] as f32 - 1.0) * f.step)
        .fold(0.0f32, f32::max) as f64;
    let span = 1.9 * half + 8.0 * f.step as f64;
    let ds = (0.25 * f.step as f64).max(2e-4);
    let at = |t: f64| {
        field_world(f, shift, q, pos, [
            pos[0] + dir[0] * t,
            pos[1] + dir[1] * t,
            pos[2] + dir[2] * t,
        ])
    };
    let mut prev_t = 0.0;
    let mut prev = at(0.0);
    let mut t = 0.0;
    while t <= span {
        let cur = at(t);
        if let (Some(a), Some(b)) = (prev, cur) {
            if a < 0.0 && b >= 0.0 {
                let (mut lo, mut hi) = (prev_t, t);
                for _ in 0..40 {
                    let m = 0.5 * (lo + hi);
                    match at(m) {
                        Some(v) if v < 0.0 => lo = m,
                        _ => hi = m,
                    }
                }
                return Some(0.5 * (lo + hi));
            }
            if a >= 0.0 && b < 0.0 {
                /* вошли в тело: спуск по |f| до выхода — это и есть опора */
                prev_t = t;
                loop {
                    let v = at(t);
                    match v {
                        Some(fv) if fv < 0.0 => {
                            let step = (-fv as f64).max(0.2 * f.step as f64);
                            prev_t = t;
                            t += step;
                            if t > span {
                                return None;
                            }
                        }
                        _ => {
                            let (mut lo, mut hi) = (prev_t, t.min(span));
                            for _ in 0..40 {
                                let m = 0.5 * (lo + hi);
                                match at(m) {
                                    Some(v) if v < 0.0 => lo = m,
                                    _ => hi = m,
                                }
                            }
                            return Some(0.5 * (lo + hi));
                        }
                    }
                }
            }
            prev_t = t;
            prev = cur;
        }
        t += ds;
    }
    None
}

/// Высота самой нижней точки изоповерхности в мировых координатах.
fn lowest_y(b: &LiveBody, pos: [f64; 3], q: [f64; 4]) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return pos[1] };
    match support(f, b.sdf_shift, q, pos, [0.0, -1.0, 0.0]) {
        Some(t) => pos[1] - t,
        None => pos[1],
    }
}

/// Кватернион поворота на `deg_z` вокруг Z и `deg_x` вокруг X (градусы).
fn tilt_quat(deg_z: f64, deg_x: f64) -> [f64; 4] {
    let (a, b) = (0.5 * deg_z.to_radians(), 0.5 * deg_x.to_radians());
    let qz = [a.cos(), 0.0, 0.0, a.sin()];
    let qx = [b.cos(), b.sin(), 0.0, 0.0];
    /* q = qx ⊗ qz, (w,x,y,z) */
    let (w1, x1, y1, z1) = (qx[0], qx[1], qx[2], qx[3]);
    let (w2, x2, y2, z2) = (qz[0], qz[1], qz[2], qz[3]);
    [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
}

fn cut<F: Fn(&Tet) -> bool>(body: &TetBody, keep: F) -> TetBody {
    TetBody {
        tets: body.tets.iter().filter(|t| keep(t)).copied().collect(),
        level_cap: body.level_cap,
        origin: body.origin,
        sdf: Default::default(),
    }
}

/// Толщина поля нового тела (минимальный полуразмер габарита), м.
fn thickness_m(tb: &TetBody) -> f32 {
    let f = tb.sdf();
    (0..3)
        .map(|k| 0.5 * (f.dims[k] as f32 - 1.0) * f.step)
        .fold(f32::MAX, f32::min)
}

fn shape(name: &str) -> (TetBody, &'static str) {
    match name {
        "cube" => (TetBody::cube([0.0; 3], 2, 1), "куб 0.28"),
        /* Пластина: куб уровня 4 (узел 8.75 мм), оставлены слои |y| <= 1 →
         * толщина 1.75 см и 3–5 узлов поля по толщине. */
        "plate" => (
            cut(&TetBody::cube([0.0; 3], 8, 4), |t| t.v.iter().all(|n| n.1.abs() <= 1)),
            "пластина 1.75 см",
        ),
        /* Осколок: плита 3.5 см, срезанная косой плоскостью x + z/2 <= 3
         * (в узлах) — плоский кусок неправильной формы, как скол плиты. */
        "shard" => (
            cut(&TetBody::cube([0.0; 3], 8, 3), |t| {
                t.v.iter().all(|n| n.1.abs() <= 1 && (n.0 as f32 + 0.5 * n.2 as f32) <= 3.0)
            }),
            "осколок ~3.5 см (косой срез)",
        ),
        /* Клин: половина куба под плоскостью x + 2y <= 0 (в узлах уровня 1). */
        "wedge" => (
            cut(&TetBody::cube([0.0; 3], 2, 1), |t| {
                t.v.iter().all(|n| n.0 as f32 + 2.0 * n.1 as f32 <= 0.0)
            }),
            "клин (куб 0.28 под наклонной плоскостью)",
        ),
        /* Настоящий осколок: поле родителя, отсечённое плоскостями Вороного
         * (`shatter_fields`) — тот же путь, что в расколе. */
        "rdshard" => {
            let full = TetBody::cube([0.0; 3], 4, 1);
            let pts = full.shatter_pts(5, 1234, [0.0; 3]);
            let mut v = full.shatter_fields(&pts);
            (v.remove(0), "осколок из shatter_fields (поле-срез)")
        }
        _ => (TetBody::ball([0.0; 3], 0.14, 0), "шар r=0.14"),
    }
}

/// Мир с плитой, прокрученный до тишины, + тело в слоте `slot`.
fn world_with(
    sh: &std::path::Path,
    tb: &TetBody,
    y_low: f64,
    vel: [f64; 3],
    quat: [f64; 4],
    sub: u32,
    it: u32,
    kind: Kind,
) -> (Live, usize) {
    let mut w = Live::new(sh);
    w.set_fracture(false);
    /* Сон ВЫКЛЮЧЕН: спящее тело обнуляет ω (оно «статика» для соседей), и
     * «распад ω» мерился бы не демпфированием, а засыпанием. */
    w.set_sleep(false);
    for _ in 0..8 {
        w.step(0.05, sub, it);
    }
    let slot = w
        .spawn_tet(tb, [0.9, 1.0, 0.0], [0.0; 3], kind)
        .expect("тело не создано");
    /* низ поверхности — на `y_low`; поза берётся с устройства (у нового тела
     * центр совпадает с аргументом, но не полагаемся на это) */
    let mut m = w.gpu.read_bodies();
    let mut g = m[slot];
    g.quat = [quat[0] as f32, quat[1] as f32, quat[2] as f32, quat[3] as f32];
    w.bodies[slot].quat = quat;
    let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    let q = quat;
    let ly = lowest_y(&w.bodies[slot], pos, q);
    let dy = (y_low - ly) as f32;
    g.pos_r[1] += dy;
    g.prev_pos_r = [g.pos_r[0], g.pos_r[1], g.pos_r[2], g.prev_pos_r[3]];
    g.vel_m = [vel[0] as f32, vel[1] as f32, vel[2] as f32, g.vel_m[3]];
    g.misc[1] = 0.0;
    g.anchor = [g.pos_r[0], g.pos_r[1], g.pos_r[2], 0.0];
    m[slot] = g;
    w.gpu.write_bodies(&m);
    w.gpu.wait_idle();
    w.bodies[slot].pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
    w.bodies[slot].vel = vel;
    (w, slot)
}



fn header(name: &str, label: &str, tb: &TetBody, sub: u32, it: u32) {
    let (lo, hi) = tb.bounds();
    let f = tb.sdf();
    println!(
        "ФОРМА {name} ({label}) · тетов {} · толщина {:.4} м · габарит {:.3}×{:.3}×{:.3} · \
         узел {:.4} · dims {:?} · подшагов {sub} · итераций {it}",
        tb.tets.len(),
        thickness_m(tb),
        hi[0] - lo[0],
        hi[1] - lo[1],
        hi[2] - lo[2],
        f.step,
        f.dims
    );
}

fn scene_rest(
    sh: &std::path::Path,
    name: &str,
    tb: &TetBody,
    sub: u32,
    it: u32,
    ticks: usize,
    every: usize,
    spin: f64,
    axis: &str,
    quat: [f64; 4],
    kind: Kind,
) {
    let (mut w, slot) = world_with(sh, tb, 0.001, [0.0; 3], quat, sub, it, kind);
    if spin > 0.0 {
        let mut m = w.gpu.read_bodies();
        let mut g = m[slot];
        g.ang_i = match axis {
            "x" => [spin as f32, 0.0, 0.0, g.ang_i[3]],
            "z" => [0.0, 0.0, spin as f32, g.ang_i[3]],
            _ => [0.0, spin as f32, 0.0, g.ang_i[3]],
        };
        m[slot] = g;
        w.gpu.write_bodies(&m);
    }
    let (mut worst_pen, mut worst_over) = (0.0f64, 0.0f64);
    /* ХВОСТ — с какого такта мерить «после успокоения» (`VF_TAIL`, дефолт 50;
     * приёмка «после 100-го» меряется VF_TAIL=100). */
    let tail_start = env_u32("VF_TAIL", 50) as usize;
    let (mut prev_v, mut worst_jerk, mut off_iso) = (0.0f64, 0.0f64, 0.0f64);
    /* ХВОСТ (после 50-го такта): амплитуда низа, |v| и |ω| — то, чем
     * меряется «не трясётся» и «не тонет→прыгает». */
    let (mut tail_lo, mut tail_hi, mut tail_v, mut tail_w) = (f64::MAX, f64::MIN, 0.0f64, 0.0f64);
    let mut om: Vec<f64> = Vec::new();
    let mut cmax = 0usize;
    let mut p0 = [0.0f64; 3];
    let mut drift = 0.0f64;
    for t in 0..ticks {
        w.step(0.05, sub, it);
        let g = w.gpu.read_bodies()[slot];
        let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
        let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
        let ly = lowest_y(&w.bodies[slot], pos, q);
        worst_pen = worst_pen.max(-ly);
        worst_over = worst_over.max(ly);
        let v = (g.vel_m[0] * g.vel_m[0] + g.vel_m[1] * g.vel_m[1] + g.vel_m[2] * g.vel_m[2])
            .sqrt() as f64;
        if t > 2 {
            worst_jerk = worst_jerk.max((v - prev_v).abs());
        }
        prev_v = v;
        let omg = (g.ang_i[0] * g.ang_i[0] + g.ang_i[1] * g.ang_i[1] + g.ang_i[2] * g.ang_i[2])
            .sqrt() as f64;
        om.push(omg);
        if t >= tail_start {
            tail_lo = tail_lo.min(ly);
            tail_hi = tail_hi.max(ly);
            tail_v = tail_v.max(v);
            tail_w = tail_w.max(omg);
        }
        let cs = w.gpu.read_contacts();
        let list = cs.get(slot).cloned().unwrap_or_default();
        cmax = cmax.max(list.len());
        /* ТОЧКА КОНТАКТА ДОЛЖНА ЛЕЖАТЬ НА ИЗОПОВЕРХНОСТИ: |f(p)| в метрах.
         * У шейдера это проверяется по построению, здесь — по факту. */
        if let Some(f) = w.bodies[slot].sdf.as_ref() {
            for c in list.iter() {
                if let Some(v) = field_world(
                    f,
                    w.bodies[slot].sdf_shift,
                    q,
                    pos,
                    [c.p[0] as f64, c.p[1] as f64, c.p[2] as f64],
                ) {
                    off_iso = off_iso.max(v.abs() as f64);
                }
            }
        }
        if t == 2 {
            p0 = pos;
        }
        if t + 1 == ticks {
            drift = ((pos[0] - p0[0]).powi(2) + (pos[1] - p0[1]).powi(2) + (pos[2] - p0[2]).powi(2))
                .sqrt();
        }
        if t % every == every - 1 || t + 1 == ticks {
            println!(
                "  такт {:3} · низ {:+.4} · |v| {:.4} · |ω| {:.3} · контактов {} · спит {:.0}",
                t + 1,
                ly,
                v,
                omg,
                list.len(),
                g.misc[1]
            );
            if every >= 20 || std::env::var("VF_DETAIL").is_ok() {
                for c in list.iter().take(8) {
                    println!(
                        "      контакт → {:>3} · n ({:+.2},{:+.2},{:+.2}) · pen {:+.5} · pen точки {:+.5} · p ({:+.3},{:+.3},{:+.3})",
                        c.other, c.n[0], c.n[1], c.n[2], c.pen, c.pen_pt, c.p[0], c.p[1], c.p[2]
                    );
                }
            }
        }
    }
    let w50 = om.get(49).copied().unwrap_or(0.0);
    let w0 = om.get(2).copied().unwrap_or(0.0).max(1e-9);
    let mut mono = 0usize;
    for k in 3..om.len().min(52) {
        if om[k] > om[k - 1] + 1e-4 {
            mono += 1;
        }
    }
    println!(
        "  ИТОГ покой [{name}]: проникновение макс {:.4} м · выброс макс {:.4} м · \
         ω 3/25/50 такт {:.3}/{:.3}/{:.3} · спад за 50 {:.1} % · выбросов ω {mono} · \
         макс |Δv| {:.4} м/с · контактов макс {cmax} · |f(p_контакта)| макс {:.4} м · сдвиг {:.4} м",
        worst_pen,
        worst_over,
        w0,
        om.get(24).copied().unwrap_or(0.0),
        w50,
        (1.0 - w50 / w0) * 100.0,
        worst_jerk,
        off_iso,
        drift
    );
    println!(
        "  ХВОСТ [{name}] после 50: низ {:.4}..{:.4} → амплитуда {:.4} м · |v| макс {:.4} м/с · |ω| макс {:.3} 1/с",
        tail_lo,
        tail_hi,
        if tail_hi >= tail_lo { tail_hi - tail_lo } else { f64::NAN },
        tail_v,
        tail_w
    );
}

fn scene_impact(
    sh: &std::path::Path,
    name: &str,
    tb: &TetBody,
    sub: u32,
    it: u32,
    h: f64,
    speeds: &[f64],
    quat: [f64; 4],
    kind: Kind,
) {
    for &s in speeds {
        let (mut w, slot) = world_with(sh, tb, h, [0.0, -s, 0.0], quat, sub, it, kind);
        let (mut worst_pen, mut lowest, mut highest) = (0.0f64, f64::MAX, f64::MIN);
        for _ in 0..40 {
            w.step(0.05, sub, it);
            let g = w.gpu.read_bodies()[slot];
            let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
            let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
            let ly = lowest_y(&w.bodies[slot], pos, q);
            lowest = lowest.min(ly);
            highest = highest.max(ly);
            worst_pen = worst_pen.max(-ly);
        }
        let g = w.gpu.read_bodies()[slot];
        let pos = [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64];
        let q = [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64];
        let ly = lowest_y(&w.bodies[slot], pos, q);
        let omg = (g.ang_i[0] * g.ang_i[0] + g.ang_i[1] * g.ang_i[1] + g.ang_i[2] * g.ang_i[2])
            .sqrt() as f64;
        let im = g.vel_m[3] as f64;
        let ii = g.ang_i[3] as f64;
        /* физическая оценка: J = m·v (гасим весь нормальный импульс),
         * плечо r = √(I/m) — эквивалентный радиус инерции. */
        let om_phys = if im > 0.0 && ii > 0.0 { s * (ii / im).sqrt() } else { f64::NAN };
        println!(
            "  ИТОГ удар [{name}] {s:5.1} м/с с {h:.3} м: проникновение макс {:.4} м · \
             низ ниже пола {:.4} м · выброс макс {:+.4} м · ω после {:.2} рад/с · физ. оценка {:.2} · доля {:.2} · \
             низ в конце {:+.4}",
            worst_pen,
            (-lowest).max(0.0),
            highest,
            omg,
            om_phys,
            omg / om_phys,
            ly
        );
    }
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V (VF_SHADERS)");
    let name = std::env::var("VF_SHAPE").unwrap_or_else(|_| "ball".into());
    let ticks = env_u32("VF_TICKS", 120) as usize;
    let every = env_u32("VF_EVERY", 10) as usize;
    let sub = env_u32("VF_SUB", 2);
    let it = env_u32("VF_IT", voxelforge_world::live::DEFAULT_ITERATIONS);
    let mode = std::env::var("VF_MODE").unwrap_or_else(|_| "rest".into());
    let spin = env_f64("VF_SPIN", 0.0);
    let axis = std::env::var("VF_SPIN_AXIS").unwrap_or_else(|_| "y".into());
    let speeds: Vec<f64> = std::env::var("VF_SPEEDS")
        .unwrap_or_else(|_| "10,26".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let h = env_f64("VF_DROP_H", 0.05);
    let quat = tilt_quat(env_f64("VF_TILT", 0.0), env_f64("VF_TILTX", 0.0));
    /* СНАРЯД ЖИВЁТ 160 ТАКТОВ (BULLET_TTL_TICKS) — на 200-тактовой приёмке
     * он деспавнится, и «низ −400» это парковочная поза, а не физика. */
    let kind = match std::env::var("VF_KIND").as_deref() {
        Ok("bullet") => Kind::Bullet,
        _ => Kind::Shard,
    };

    let (tb, label) = shape(&name);
    header(&name, label, &tb, sub, it);
    if mode.contains("rest") {
        scene_rest(&sh, &name, &tb, sub, it, ticks, every, spin, &axis, quat, kind);
    }
    if mode.contains("impact") {
        scene_impact(&sh, &name, &tb, sub, it, h, &speeds, quat, kind);
    }
}
