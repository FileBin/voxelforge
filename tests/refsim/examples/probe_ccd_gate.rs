// ЦЕНА CCD ПРИ РАЗНЫХ ПОРОГАХ ВКЛЮЧЕНИЯ.
//
// Вопрос: порог `CCD_GATE_K` (во сколько раз смещение пары за такт должно
// превышать ТОЛЩИНУ, минимальный полуразмер габарита поля) — насколько дороже
// становится такт, если сделать его чувствительнее. Меряется на двух сценах:
//
//   VF_SCENE=pile   куча осколков (несколько последовательных расколов)
//   VF_SCENE=spam   плита + выстрел каждый такт (поток спавнов и снарядов)
//
// Числа «тел в CCD / пар» считаются на CPU по ТОЙ ЖЕ формуле, что в
// `shaders/ccd.comp` (порог по относительному смещению + коридор по
// относительному движению), по позам, прочитанным С УСТРОЙСТВА: сколько тел
// реально строят пробные точки и сколько пар доходит до поиска касания.
// Время — стадия `ccd` таблицы перфа (`ccd_stage_ms`, нужен VF_PERF=1).
//
//   VF_K=0.5        какой порог СОБРАН в шейдере (для подписи; считается отдельно)
//   VF_KS=2,1,0.5,0.25  какие пороги пересчитать по позам
//   VF_TICKS=40     сколько тактов мерить
//   VF_BODIES=50    до скольких тел дробить кучу
use voxelforge_world::live::{Kind, Live, LiveBody};
use voxelforge_world::sim::find_shaders;

fn env_usize(name: &str, def: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}

/// Габарит поля: (полуразмер max, толщина min, узлов).
fn box_of(d: &([i32; 4], [i32; 4], [f32; 4], [f32; 4])) -> (f32, f32, usize) {
    let dm = [d.0[3], d.1[0], d.1[1]];
    let st = d.2[0];
    let h = [
        (dm[0] as f32 - 1.0) * st * 0.5,
        (dm[1] as f32 - 1.0) * st * 0.5,
        (dm[2] as f32 - 1.0) * st * 0.5,
    ];
    let nodes = (dm[0] as usize) * (dm[1] as usize) * (dm[2] as usize);
    (h[0].max(h[1]).max(h[2]), h[0].min(h[1]).min(h[2]), nodes)
}

fn has_field(d: &([i32; 4], [i32; 4], [f32; 4], [f32; 4])) -> bool {
    d.0[3] > 0 && d.1[0] > 0 && d.1[1] > 0
}

fn sync(w: &mut Live) {
    let snap = w.gpu.read_bodies();
    for (i, g) in snap.iter().enumerate() {
        if i < w.mirror.len() {
            w.mirror[i] = *g;
        }
    }
}

/// Сколько тел строят пробы и сколько пар доходит до поиска при пороге `k`.
fn counts_one(w: &mut Live, k: f32, dt: f32) -> (usize, usize) {
    sync(w);
    let n = w.bodies.len().min(w.mirror.len());
    let descs = w.gpu.read_sdf_descs(w.bodies.len().max(64).min(512));
    let mut owner_hit = vec![false; n];
    let (mut pairs, mut bodies) = (0usize, 0usize);
    for i in 0..n {
        if !w.bodies[i].alive || !has_field(&descs[i]) {
            continue;
        }
        let (hi_i, th_i, ni) = box_of(&descs[i]);
        if hi_i <= 0.0 || th_i <= 0.0 {
            continue;
        }
        let bi = &w.mirror[i];
        for j in 0..n {
            if j == i || !w.bodies[j].alive || !has_field(&descs[j]) {
                continue;
            }
            let (hi_j, th_j, nj) = box_of(&descs[j]);
            /* пару рассматривает тело с МЕНЬШИМ полем (ccd.comp: `nj < ni`) */
            if nj < ni {
                continue;
            }
            let bj = &w.mirror[j];
            if bi.misc[1] > 0.5 && bj.misc[1] > 0.5 {
                continue;
            }
            let rel = [bj.vel_m[0] - bi.vel_m[0], bj.vel_m[1] - bi.vel_m[1], bj.vel_m[2] - bi.vel_m[2]];
            let rs = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
            if rs * dt <= k * th_i.min(th_j) {
                continue;
            }
            /* коридор — по относительному движению (как в шейдере) */
            let vd = [-rel[0] * dt, -rel[1] * dt, -rel[2] * dt];
            let wp = [
                bj.pos_r[0] - bi.pos_r[0],
                bj.pos_r[1] - bi.pos_r[1],
                bj.pos_r[2] - bi.pos_r[2],
            ];
            let dd = vd[0] * vd[0] + vd[1] * vd[1] + vd[2] * vd[2];
            let tt = if dd > 1e-12 {
                ((wp[0] * vd[0] + wp[1] * vd[1] + wp[2] * vd[2]) / dd).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d = [
                wp[0] - vd[0] * tt,
                wp[1] - vd[1] * tt,
                wp[2] - vd[2] * tt,
            ];
            let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if dl > (hi_i + hi_j) * 1.5 + 0.05 {
                continue;
            }
            pairs += 1;
            owner_hit[i] = true;
        }
    }
    bodies = owner_hit.iter().filter(|v| **v).count();
    (bodies, pairs)
}

/// Счёт по списку порогов: тела и пары, доходящие до CCD.
fn counts(w: &mut Live, ks: &[f32], dt: f32) -> Vec<(usize, usize)> {
    ks.iter().map(|&k| counts_one(w, k, dt)).collect()
}

fn count_alive(w: &Live) -> usize {
    w.bodies.iter().filter(|b: &&LiveBody| b.alive).count()
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let scene = std::env::var("VF_SCENE").unwrap_or_else(|_| "pile".into());
    let want = env_usize("VF_BODIES", 50);
    let ticks = env_usize("VF_TICKS", 40);
    let dt = 1.0 / 20.0f32;
    let k_built: f32 = std::env::var("VF_K").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
    let ks: Vec<f32> = std::env::var("VF_KS")
        .unwrap_or_else(|_| "2,1,0.5,0.25".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    println!(
        "цена CCD · сцена {scene} · цель по телам {want} · тактов {ticks} · шейдер собран с K={k_built}"
    );
    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.params.gravity = 0.0;
    w.gpu.params.gravity = 0.0;

    if scene == "spam" {
        /* Плита и выстрел каждый такт: поток снарядов и спавнов — тот самый
         * случай, где порог continuous решает, сколько групп строят пробы. */
        for _ in 0..3 {
            w.step(dt, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
            w.gpu.wait_idle();
        }
    } else {
        /* Куча: последовательные расколы, пока тел не станет `want`. */
        sync(&mut w);
        let p = w.bodies[0].pos;
        w.split(0, [p[0] as f32 + 0.2, p[1] as f32 + 0.3, p[2] as f32], 9000.0, 6);
        sync(&mut w);
        let mut guard = 0;
        while count_alive(&w) < want && guard < 12 {
            guard += 1;
            let mut big: Vec<usize> = (0..w.bodies.len())
                .filter(|&i| w.bodies[i].alive && w.bodies[i].kind == Kind::Shard)
                .collect();
            big.sort_by_key(|&i| std::cmp::Reverse(w.bodies[i].tets.len()));
            for &bi in big.iter().take(3) {
                let p = w.bodies[bi].pos;
                w.split(bi, [p[0] as f32 + 0.05, p[1] as f32 + 0.05, p[2] as f32], 4000.0, 4);
                sync(&mut w);
            }
        }
        w.gpu.wait_idle();
    }
    println!("тел живых {}", count_alive(&w));

    let mut best: Vec<(usize, usize)> = vec![(0, 0); ks.len()];

    /* Время: такт целиком + стадия ccd (при VF_PERF=1). */
    let (mut ms_sum, mut ms_max, mut n_ticks) = (0.0f32, 0.0f32, 0usize);
    let (mut tick_sum, mut ccd_events, mut max_bodies) = (0.0f32, 0usize, 0usize);
    for t in 0..ticks {
        if scene == "spam" && t < 12 {
            /* Выстрел КАЖДЫЙ такт первые 12 тактов: пул MAX_BULLETS = 12, в полёте
             * одновременно до десятка быстрых снарядов — поток спавнов. */
            w.shoot([-2.0, 0.0, 0.0], [1.0, 0.0, 0.0], 20.0);
        }
        /* Счёт по порогам — на КАЖДОМ такте, берём максимум: в сцене со
         * спамом снаряд живёт один-два такта, и «в середине прогона» его уже
         * нет — таблица вышла бы нулевой (проверено). */
        let c = counts(&mut w, &ks, dt);
        for q in 0..ks.len() {
            if c[q].1 > best[q].1 {
                best[q] = c[q];
            }
        }
        let t0 = std::time::Instant::now();
        w.step(dt, voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);
        w.gpu.wait_idle();
        tick_sum += t0.elapsed().as_secs_f32() * 1e3;
        let ms = w.gpu.ccd_stage_ms();
        if ms > 0.0 {
            ms_sum += ms;
            ms_max = ms_max.max(ms);
            n_ticks += 1;
        }
        /* события CCD читаем из кольца напрямую: `last_ccd` заполняется только
         * при включённом расколе (live.rs:1231). */
        let ev = w.gpu.read_impact_events();
        ccd_events += ev.iter().filter(|e| e[3] > 0.0).count();
        max_bodies = max_bodies.max(count_alive(&w));
    }
    println!(
        "такт целиком {:.2} мс · CCD-стадия: средн {:.2} (по {} тактам с меткой) · макс {:.2} мс · событий CCD {} · тел макс {}",
        tick_sum / ticks as f32,
        if n_ticks > 0 { ms_sum / n_ticks as f32 } else { 0.0 },
        n_ticks,
        ms_max,
        ccd_events,
        max_bodies
    );
    println!("\nпорог K · тел в CCD · пар в CCD (максимум за прогон)");
    for (q, &k) in ks.iter().enumerate() {
        println!("{k:8.2} · {:9} · {:9}", best[q].0, best[q].1);
    }
}
