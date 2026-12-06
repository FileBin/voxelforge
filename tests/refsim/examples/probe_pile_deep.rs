// Глубокая куча: почему перекрытие 100 тел не рассасывается, и не артефакт ли
// это дискретизации поля.
//
//   probe_pile_deep                     — собрать кучу 100, прокрутить 80 тактов
//   VF_TICKS=40 VF_N=100 probe_pile_deep
//   VF_NOSLEEP=1 probe_pile_deep        — то же без сна (A/B «сон заморозил»)
//   VF_SCENE=heap probe_pile_deep       — детерминированная кладка кубов
//
// Печатает: сколько пар пересекается, у скольких из них ЕСТЬ контакт, спят ли
// тела, сколько контактов на тело, и перекрытие по полям, пересчитанное на
// сетке в 2 и 4 раза мельче (трилинейный ресемпл того же поля — проверка
// чувствительности меры к шагу сетки), плюс протяжённость пятна перекрытия
// вдоль отрезка центров (линза против одиночного выброса).
use voxelforge_world::live::{Kind, Live, MIN_TETS};

const WALL_XZ: f64 = 2.2;

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn field_bound(b: &voxelforge_world::live::LiveBody) -> f64 {
    let Some(f) = b.sdf.as_ref() else { return 0.0 };
    let mut r2 = 0.0f64;
    for k in 0..3 {
        let a = f.lo[k] as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        let c = (f.lo[k] + f.dims[k] as i32 - 1) as f64 * f.step as f64 + b.sdf_shift[k] as f64;
        r2 += a.abs().max(c.abs()).powi(2);
    }
    r2.sqrt()
}

/// Трилинейный ресемпл поля на сетку в `r` раз мельче (r=2,4). Геометрия та
/// же (значения берутся из того же поля), меняется только шаг выборки —
/// так видно, сколько перекрытия даёт квантование меры, а не форма.
fn refine(f: &voxelforge_world::field::NodeField, r: i32) -> voxelforge_world::field::NodeField {
    use voxelforge_world::field::NodeField;
    let lo = [f.lo[0] * r, f.lo[1] * r, f.lo[2] * r];
    let dims = [
        (f.dims[0] - 1) * r as usize + 1,
        (f.dims[1] - 1) * r as usize + 1,
        (f.dims[2] - 1) * r as usize + 1,
    ];
    let mut val = vec![0.0f32; dims[0] * dims[1] * dims[2]];
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let p = [
                    f.lo[0] as f32 + x as f32 / r as f32,
                    f.lo[1] as f32 + y as f32 / r as f32,
                    f.lo[2] as f32 + z as f32 / r as f32,
                ];
                /* Значения живут в шагах узла СВОЕГО поля: на сетке в r раз
                 * мельче тот же метр — это в r раз больше узлов. Без множителя
                 * x2 «перекрытие» ровно вдвое меньше — проверено, это была
                 * арифметика, а не геометрия. */
                val[(z * dims[1] + y) * dims[0] + x] = f.sample(p) * r as f32;
            }
        }
    }
    NodeField { lo, dims, val, step: f.step / r as f32 }
}

struct View<'a> {
    pos: [f64; 3],
    quat: [f64; 4],
    f: &'a voxelforge_world::field::NodeField,
    shift: [f32; 3],
}

impl<'a> View<'a> {
    fn at(&self, p: [f64; 3]) -> Option<f32> {
        let rel = [p[0] - self.pos[0], p[1] - self.pos[1], p[2] - self.pos[2]];
        let q = rot_inv(self.quat, rel);
        let node = [
            (q[0] as f32 - self.shift[0]) / self.f.step,
            (q[1] as f32 - self.shift[1]) / self.f.step,
            (q[2] as f32 - self.shift[2]) / self.f.step,
        ];
        if (0..3).any(|k| {
            node[k] < self.f.lo[k] as f32 - 0.5
                || node[k] > (self.f.lo[k] + self.f.dims[k] as i32 - 1) as f32 + 0.5
        }) {
            return None;
        }
        Some(self.f.sample(node) * self.f.step)
    }
}

/// (макс глубина, доля отрезка с перекрытием > 2 мм, t максимума)
fn penetration(a: &View, b: &View, samples: usize) -> (f32, f32, f32) {
    let n = samples;
    let mut worst = 0.0f32;
    let mut wt = 0.0f32;
    let mut span = 0usize;
    for k in 0..=n {
        let t = k as f64 / n as f64;
        let p = [
            a.pos[0] + (b.pos[0] - a.pos[0]) * t,
            a.pos[1] + (b.pos[1] - a.pos[1]) * t,
            a.pos[2] + (b.pos[2] - a.pos[2]) * t,
        ];
        let (Some(fa), Some(fb)) = (a.at(p), b.at(p)) else { continue };
        let d = (-fa).max(0.0).min((-fb).max(0.0));
        if d > 0.002 {
            span += 1;
        }
        if d > worst {
            worst = d;
            wt = t as f32;
        }
    }
    (worst, span as f32 / (n + 1) as f32, wt)
}

fn confine(w: &mut Live) {
    for b in w.bodies.iter_mut() {
        if !b.alive {
            continue;
        }
        for k in 0..3 {
            let lim = if k == 1 { 6.0 } else { WALL_XZ };
            if b.pos[k] > lim {
                b.pos[k] = lim;
                if b.vel[k] > 0.0 {
                    b.vel[k] = -0.25 * b.vel[k];
                }
            } else if b.pos[k] < -lim {
                b.pos[k] = -lim;
                if b.vel[k] < 0.0 {
                    b.vel[k] = -0.25 * b.vel[k];
                }
            }
        }
        if b.pos[1] < 0.05 {
            b.pos[1] = 0.05;
            if b.vel[1] < 0.0 {
                b.vel[1] = 0.0;
            }
        }
    }
}

fn fill(w: &mut Live, target: usize) {
    let mut guard = 0;
    while w.alive_count() < target && guard < 4000 {
        guard += 1;
        let mut best: Option<usize> = None;
        let mut best_t = 0usize;
        for (i, b) in w.bodies.iter().enumerate() {
            if b.alive && b.kind != Kind::Bullet && b.tets.len() > best_t {
                best_t = b.tets.len();
                best = Some(i);
            }
        }
        let Some(i) = best else { break };
        if best_t < 2 * MIN_TETS {
            break;
        }
        let p = w.bodies[i].pos;
        let before = w.alive_count();
        w.split(i, [p[0] as f32, p[1] as f32, p[2] as f32], 4000.0, 8);
        if w.alive_count() == before {
            break;
        }
        if guard % 4 == 0 {
            w.step(1.0 / 20.0, 10, 18);
        }
    }
}

fn scene_heap(w: &mut Live, n: usize) {
    use voxelforge_world::tet::TetBody;
    let plate_top = w.bodies[0].pos[1] + 0.58;
    let (cols, rows) = (4usize, 4usize);
    let mut made = 0usize;
    let mut k = 0usize;
    'outer: for layer in 0..8usize {
        for iy in 0..rows {
            for ix in 0..cols {
                if made >= n {
                    break 'outer;
                }
                let cube = TetBody::cube([0.0, 0.0, 0.0], 2, 1);
                let jx = 0.012 * (((k * 37) % 5) as f64 - 2.0);
                let jz = 0.012 * (((k * 53) % 5) as f64 - 2.0);
                let x = (ix as f64 - (cols as f64 - 1.0) * 0.5) * 0.33 + jx;
                let z = (iy as f64 - (rows as f64 - 1.0) * 0.5) * 0.33 + jz;
                let y = plate_top + 0.30 + layer as f64 * 0.34;
                if w.spawn_tet(&cube, [x, y, z], [0.0, -3.0, 0.0], Kind::Shard).is_none() {
                    break 'outer;
                }
                made += 1;
                k += 1;
            }
        }
    }
}

fn main() {
    let sh = voxelforge_world::sim::find_shaders(None).expect("нет SPIR-V");
    let ticks: usize = std::env::var("VF_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(80);
    let n: usize = std::env::var("VF_N").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    let nosleep = std::env::var("VF_NOSLEEP").map(|v| v != "0").unwrap_or(false);
    let scene = std::env::var("VF_SCENE").unwrap_or_else(|_| "pile".into());
    let mut w = Live::new(&sh);
    if nosleep {
        w.set_sleep(false);
    }
    if scene == "heap" {
        scene_heap(&mut w, n);
    } else {
        fill(&mut w, n);
    }
    println!(
        "сцена {scene} · тел {} · тактов {ticks} · сон {} · устройство {}",
        w.alive_count(),
        if nosleep { "ВЫКЛ" } else { "вкл" },
        w.gpu.name
    );
    let dt = 1.0f32 / 20.0;
    /* Медиа́ны цены стадии `body_aabb` и такта: вопрос «двухступенчатый
     * body_aabb что дал» обязан сниматься этой же пробой. Таймстемпы нужны
     * включённые ДО создания мира (`VF_PERF=1` — делает shell). */
    let mut aabb_ms: Vec<f32> = Vec::with_capacity(ticks);
    let mut tick_ms: Vec<f32> = Vec::with_capacity(ticks);
    /* ЗАМЕР СТАДИЙ (VF_STAGE=1): медианы по тактам — пары, контакты,
     * sdf_pairs_parts и sdf_contact. Включается только флагом: обычный прогон
     * не платит чтениями. Числа нужны приёмке «пад от сближения». */
    let stage_on = std::env::var("VF_STAGE").is_ok();
    let (mut v_pairs, mut v_cont, mut v_parts, mut v_contact) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for t in 0..ticks {
        let t0 = std::time::Instant::now();
        w.step(dt, 10, 18);
        tick_ms.push(t0.elapsed().as_secs_f32() * 1e3);
        aabb_ms.push(w.gpu.stage_ms_last("body_aabb"));
        confine(&mut w);
        if stage_on {
            w.gpu.wait_idle();
            v_pairs.push(w.gpu.read_sdf_pairs().len() as f32);
            v_cont.push(w.gpu.contact_count() as f32);
            v_parts.push(w.gpu.stage_ms_last("sdf_pairs_parts"));
            v_contact.push(w.gpu.stage_ms_last("sdf_contact"));
        }
        if (t + 1) % 20 == 0 || t + 1 == ticks {
            let ncont = w.gpu.contact_count();
            println!("  такт {:3} · контактов всего {}", t + 1, ncont);
        }
    }
    let med = |v: &mut Vec<f32>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    println!(
        "  медиана такта {:.2} мс · медиана стадии body_aabb {:.3} мс (VF_PERF=1 — иначе 0)",
        med(&mut tick_ms),
        med(&mut aabb_ms)
    );
    w.gpu.wait_idle();
    if stage_on {
        fn med(v: &[f32], drop_zero: bool) -> f32 {
            let mut s: Vec<f32> = v.iter().copied().filter(|x| !drop_zero || *x > 0.0).collect();
            if s.is_empty() {
                return 0.0;
            }
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[s.len() / 2]
        }
        println!(
            "STAGE| pile_deep · N={} · пар {:.0} · контактов {:.0} · sdf_pairs_parts {:.2} мс · sdf_contact {:.2} мс",
            n,
            med(&v_pairs, false),
            med(&v_cont, false),
            med(&v_parts, true),
            med(&v_contact, true)
        );
        let f = w.gpu.pair_funnel();
        println!(
            "FUNNEL| вошло {} · опора тела {} · пар частей {} · плоскости {} · точное {} · пусто {} · запись {} · контакт {}",
            f.entered, f.body, f.part_in, f.planes, f.exact, f.empty, f.write, f.contact
        );
    }
    let bodies = w.gpu.read_bodies();
    let contacts = w.gpu.read_contacts();
    let counts = w.gpu.contact_counts();
    let alive: Vec<usize> = (0..w.bodies.len()).filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some()).collect();

    /* Шаги полей. */
    let mut steps: Vec<f32> = alive.iter().map(|&i| w.bodies[i].sdf.as_ref().unwrap().step).collect();
    steps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |q: f32| steps[((steps.len() - 1) as f32 * q) as usize];
    println!(
        "  шаг поля (м): мин {:.4} · мед {:.4} · макс {:.4}",
        steps[0],
        pct(0.5),
        steps[steps.len() - 1]
    );

    /* Сон и контакты. */
    let asleep = alive.iter().filter(|&&i| bodies[i].misc[1] > 0.5).count();
    let over24 = counts.iter().filter(|&&c| c > 24).count();
    let maxc = counts.iter().copied().max().unwrap_or(0);
    let zero_c = alive.iter().filter(|&&i| counts[i] == 0).count();
    println!(
        "  спят {asleep}/{} · контактов на тело: макс {maxc} · >24 у {over24} · без контактов {zero_c}",
        alive.len()
    );

    /* Все пары. Сначала — по позам CPU (как меряют probe_pen_scenes и
     * probe_settle_pen: в GPU-пути `bodies[i].pos` в такте НЕ обновляется),
     * затем — по позам с устройства. Разница между ними и есть цена ошибки
     * меры. */
    type Pose = ([f64; 3], [f64; 4]);
    let stale: Vec<Pose> = w.bodies.iter().map(|b| (b.pos, b.quat)).collect();
    let fresh: Vec<Pose> = bodies
        .iter()
        .map(|g| {
            (
                [g.pos_r[0] as f64, g.pos_r[1] as f64, g.pos_r[2] as f64],
                [g.quat[0] as f64, g.quat[1] as f64, g.quat[2] as f64, g.quat[3] as f64],
            )
        })
        .collect();
    let pairs_of = |poses: &[Pose]| -> Vec<(f32, f32, f32, usize, usize)> {
        let mut out = Vec::new();
        for (x, &a) in alive.iter().enumerate() {
            for &b in alive.iter().skip(x + 1) {
                let va = View { pos: poses[a].0, quat: poses[a].1, f: w.bodies[a].sdf.as_ref().unwrap(), shift: w.bodies[a].sdf_shift };
                let vb = View { pos: poses[b].0, quat: poses[b].1, f: w.bodies[b].sdf.as_ref().unwrap(), shift: w.bodies[b].sdf_shift };
                let (d, span, wt) = penetration(&va, &vb, 400);
                if d > 0.0 {
                    out.push((d, span, wt, a, b));
                }
            }
        }
        out.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        out
    };
    let tell = |tag: &str, p: &[(f32, f32, f32, usize, usize)]| {
        let gt1 = p.iter().filter(|q| q.0 > 0.01).count();
        let gt5 = p.iter().filter(|q| q.0 > 0.05).count();
        println!(
            "  {tag}: пар {} · макс {:.1} мм · >1 см {gt1} · >5 см {gt5}",
            p.len(),
            p.first().map(|q| q.0 * 1e3).unwrap_or(0.0)
        );
    };
    let p_stale = pairs_of(&stale);
    tell("позы CPU без refresh_poses (как в старых пробах)", &p_stale);
    let drift = alive
        .iter()
        .map(|&i| {
            ((stale[i].0[0] - fresh[i].0[0]).powi(2)
                + (stale[i].0[1] - fresh[i].0[1]).powi(2)
                + (stale[i].0[2] - fresh[i].0[2]).powi(2))
            .sqrt()
        })
        .fold(0.0f64, f64::max);
    println!("  расхождение поз CPU↔устройство: макс {:.3} м", drift);
    let ymin = alive.iter().map(|&i| fresh[i].0[1]).fold(f64::MAX, f64::min);
    let ymax = alive.iter().map(|&i| fresh[i].0[1]).fold(f64::MIN, f64::max);
    println!("  высота тел: от {ymin:.3} до {ymax:.3} м");
    let pairs = pairs_of(&fresh);
    tell("позы с устройства", &pairs);
    let gt1 = pairs.iter().filter(|p| p.0 > 0.01).count();
    let gt5 = pairs.iter().filter(|p| p.0 > 0.05).count();

    /* Есть ли контакт между парой (в любом из двух списков, по слоту). */
    let has_contact = |a: usize, b: usize| -> (usize, usize) {
        let ca = contacts
            .get(a)
            .map(|v| v.iter().filter(|c| c.other == b as i32).count())
            .unwrap_or(0);
        let cb = contacts
            .get(b)
            .map(|v| v.iter().filter(|c| c.other == a as i32).count())
            .unwrap_or(0);
        (ca, cb)
    };
    let with_contact = pairs.iter().filter(|p| has_contact(p.3, p.4) != (0, 0)).count();
    let deep_with = pairs.iter().filter(|p| p.0 > 0.01 && has_contact(p.3, p.4) != (0, 0)).count();
    let deep_no = pairs.iter().filter(|p| p.0 > 0.01 && has_contact(p.3, p.4) == (0, 0)).count();
    println!(
        "  пар с перекрытием {} · >1 см {gt1} · >5 см {gt5} · пар с контактом {with_contact} · глубоких (>1 см) с контактом {deep_with}, без {deep_no}",
        pairs.len()
    );
    println!("мусор в шапке: {}", w.alive_count());

    /* Топ-12 пар с деталями. */
    for (d, span, wt, a, b) in pairs.iter().take(12) {
        let (ca, cb) = has_contact(*a, *b);
        let sa = w.bodies[*a].sdf.as_ref().unwrap().step;
        let sb = w.bodies[*b].sdf.as_ref().unwrap().step;
        let na = bodies[*a].misc[1] > 0.5;
        let nb = bodies[*b].misc[1] > 0.5;
        let dist = ((fresh[*a].0[0] - fresh[*b].0[0]).powi(2)
            + (fresh[*a].0[1] - fresh[*b].0[1]).powi(2)
            + (fresh[*a].0[2] - fresh[*b].0[2]).powi(2))
        .sqrt();
        /* Пересчёт на сетке в 2 и 4 раза мельче. */
        let fa = refine(w.bodies[*a].sdf.as_ref().unwrap(), 2);
        let fb = refine(w.bodies[*b].sdf.as_ref().unwrap(), 2);
        let va = View { pos: fresh[*a].0, quat: fresh[*a].1, f: &fa, shift: w.bodies[*a].sdf_shift };
        let vb = View { pos: fresh[*b].0, quat: fresh[*b].1, f: &fb, shift: w.bodies[*b].sdf_shift };
        let (d2, _, _) = penetration(&va, &vb, 400);
        let fa4 = refine(&fa, 2);
        let fb4 = refine(&fb, 2);
        let va4 = View { pos: fresh[*a].0, quat: fresh[*a].1, f: &fa4, shift: w.bodies[*a].sdf_shift };
        let vb4 = View { pos: fresh[*b].0, quat: fresh[*b].1, f: &fb4, shift: w.bodies[*b].sdf_shift };
        let (d4, _, _) = penetration(&va4, &vb4, 400);
        println!(
            "  {:3}↔{:<3} pen {:6.1} мм · x2 {:6.1} · x4 {:6.1} · шаг {:.3}/{:.3} · дистанция {:.3} · сон {}{} · контактов {:?} · пятно {:.1}% отрезка",
            a, b, d * 1e3, d2 * 1e3, d4 * 1e3, sa, sb, dist,
            if na { "A" } else { "-" }, if nb { "B" } else { "-" },
            (ca, cb),
            span * 100.0
        );
        let fa0 = w.bodies[*a].sdf.as_ref().unwrap();
        let fb0 = w.bodies[*b].sdf.as_ref().unwrap();
        let va0 = View { pos: fresh[*a].0, quat: fresh[*a].1, f: fa0, shift: w.bodies[*a].sdf_shift };
        let vb0 = View { pos: fresh[*b].0, quat: fresh[*b].1, f: fb0, shift: w.bodies[*b].sdf_shift };
        let ca_p = fresh[*a].0;
        let cb_p = fresh[*b].0;
        let pens: Vec<f32> = contacts[*a]
            .iter()
            .filter(|c| c.other == *b as i32)
            .map(|c| c.pen * 1e3)
            .collect();
        println!(
            "        id {}↔{} · тетов {}↔{} · поле {}x{}x{} ({:.3} м) ↔ {}x{}x{} ({:.3} м) · fA(A) {:+.3} fB(A) {:+.3} · fA(B) {:+.3} fB(B) {:+.3} · pen контакта {pens:?}",
            w.bodies[*a].id, w.bodies[*b].id,
            w.bodies[*a].tets.len(), w.bodies[*b].tets.len(),
            fa0.dims[0], fa0.dims[1], fa0.dims[2], fa0.dims[0] as f32 * fa0.step,
            fb0.dims[0], fb0.dims[1], fb0.dims[2], fb0.dims[0] as f32 * fb0.step,
            va0.at(ca_p).unwrap_or(f32::NAN), vb0.at(ca_p).unwrap_or(f32::NAN),
            va0.at(cb_p).unwrap_or(f32::NAN), vb0.at(cb_p).unwrap_or(f32::NAN),
        );
        /* Профиль вдоль отрезка: 9 точек, мм. */
        let mut prof = String::new();
        for k in 0..=8 {
            let t = k as f64 / 8.0;
            let p = [ca_p[0] + (cb_p[0] - ca_p[0]) * t, ca_p[1] + (cb_p[1] - ca_p[1]) * t, ca_p[2] + (cb_p[2] - ca_p[2]) * t];
            let fa_v = va0.at(p).map(|v| -v * 1e3).unwrap_or(f32::NAN);
            let fb_v = vb0.at(p).map(|v| -v * 1e3).unwrap_or(f32::NAN);
            prof.push_str(&format!(" {fa_v:.0}/{fb_v:.0}"));
        }
        println!("        профиль A/B (мм внутрь):{prof}");
        let _ = wt;
    }
    println!("мусор в хвосте: {}", pairs.len());
}
