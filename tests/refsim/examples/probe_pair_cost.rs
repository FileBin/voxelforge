// ЦЕНА СПИСКА ПАР SDF ОТ СКОРОСТИ — «куча в стороне + шар летит В СТОРОНУ».
//
//   VF_PERF=1 PROBE_SPEEDS=0,26,120,240 PROBE_TICKS=8 \
//     cargo run --release -p voxelforge-refsim --example probe_pair_cost
//
// Сцены (`PROBE_SCENE`):
//   fly      куча осколков в центре + шар, который КАЖДЫЙ такт возвращается в
//            одну и ту же точку (7.9, 9.9, 0) со скоростью S В СТОРОНУ от кучи
//            (по −x, НАД кучей). Точка выбрана так, чтобы путь за такт
//            (`S·dt` = 12 м при 240 м/с) целиком остался в ящике мира: тело,
//            вылетевшее за ящик, снимается `cull`, и такт теряет метки стадий. Позы кучи от этого не меняются, поэтому все скорости
//            меряются на ОДНОЙ геометрии, а разница — только в раздутии AABB.
//   impact   шар летит В кучу с `PROBE_SPEED`; считается раскол (трещины,
//            осколки), проникновение и что стало со скоростью шара.
//   rest     куча стоит 200 тактов с включённым расколом: самоколется ли и
//            ползут ли осколки (|v| на 20-м и 200-м такте).
//   boundary шар-мишень (толщина th) и шар-снаряд на 0.4/0.5/0.6 порога CCD
//            (`|v_отн|·h = 0.5·min(th)`): ниже порога пару обязан найти обычный
//            AABB, выше — CCD; ни там, ни там пролёта быть не должно.
//
// Числа пар: `пар/такт` — СУММА по подшагам за такт (`SDF_PAIR_SUM`). В
// варианте «список один на такт» это ровно прежнее число пар за такт.
//
// `PROBE_SUBSTEPS=N` (8 по умолчанию) — сколько подшагов на такт. Этим же
// флагом снимается таблица «цена/физика от числа подшагов»: сцены не меняются,
// меняется только дробление такта. `PROBE_SUBSTEPS` также виден в шапке.
use std::time::Instant;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

const DT: f32 = 1.0 / 20.0;
/// Подшагов по умолчанию — как у живого мира (`live::DEFAULT_SUBSTEPS`).
/// `PROBE_SUBSTEPS=N` переопределяет: тем же сценам даётся другое число
/// подшагов, и все столбцы таблицы сравнимы.
use voxelforge_world::live::DEFAULT_SUBSTEPS;
const ITERS: u32 = voxelforge_world::live::DEFAULT_ITERATIONS;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn env_f32(name: &str, def: f32) -> f32 {
    env(name).and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn alive(w: &Live) -> usize {
    w.bodies.iter().filter(|b| b.alive).count()
}

fn sync(w: &mut Live) {
    let snap = w.gpu.read_bodies();
    for (i, g) in snap.iter().enumerate() {
        if i < w.mirror.len() {
            w.mirror[i] = *g;
        }
    }
}

/// Поставить тело в позу и скорость — БЕЗ submit'а в тактовый поток.
///
/// `write_slots` (путь «событие изменения») добавляет в тактовый поток свой
/// submit, и кольцо таймстемпов съезжает: `vf_perf_read` читает слот с другим
/// id и отдаёт пустые метки — таблица стадий становится «0.00 мс». Поэтому
/// здесь: читаем позы, правим нужный слот, пишем буфер тел целиком (это
/// обычная запись в mapped-память, submit'ов не добавляет).
fn pin(w: &mut Live, i: usize, pos: [f32; 3], vel: [f32; 3]) {
    if i < w.bodies.len() {
        w.bodies[i].pos = [pos[0] as f64, pos[1] as f64, pos[2] as f64];
        w.bodies[i].vel = [vel[0] as f64, vel[1] as f64, vel[2] as f64];
    }
    let mut m = w.gpu.read_bodies();
    if i < m.len() {
        m[i].pos_r = [pos[0], pos[1], pos[2], m[i].pos_r[3]];
        m[i].prev_pos_r = [pos[0], pos[1], pos[2], m[i].prev_pos_r[3]];
        m[i].vel_m = [vel[0], vel[1], vel[2], m[i].vel_m[3]];
        m[i].misc[1] = 0.0;
        m[i].anchor = [pos[0], pos[1], pos[2], 0.0];
    }
    w.gpu.write_bodies(&m);
    for (k, g) in m.iter().enumerate() {
        if k < w.mirror.len() {
            w.mirror[k] = *g;
        }
    }
}

/// Плита → куча из `want` тел (дробим крупнейшее, пока не наберём).
fn pile(w: &mut Live, want: usize, substeps: u32) {
    let mut guard = 0;
    while alive(w) < want && guard < 200 {
        guard += 1;
        let mut big: Vec<usize> = (0..w.bodies.len()).filter(|&i| w.bodies[i].alive).collect();
        big.sort_by_key(|&i| std::cmp::Reverse(w.bodies[i].tets.len()));
        let Some(&bi) = big.first() else { break };
        if w.bodies[bi].tets.len() < 64 {
            break;
        }
        let p = w.bodies[bi].pos;
        let before = alive(w);
        w.split(bi, [p[0] as f32 + 0.03, p[1] as f32 + 0.05, p[2] as f32 + 0.02], 9000.0, 3);
        sync(w);
        if alive(w) == before {
            break;
        }
    }
    w.gpu.wait_idle();
    /* Осадка: куча должна стоять, а не падать в кадре замера. */
    for _ in 0..40 {
        w.step(DT, substeps, ITERS);
    }
    w.gpu.wait_idle();
}

/// Медиана периода стадий по именам пайплайнов (мс, сумма по стадиям).
fn stage_ms(g: &voxelforge_world::sim::GpuSim, names: &[&str]) -> f32 {
    let rows = g.perf_rows();
    let mut s = 0.0;
    for r in rows {
        if let Some(n) = voxelforge_world::sim::PIPE_NAMES.get(r.stage) {
            if names.contains(n) {
                s += r.mean_ms;
            }
        }
    }
    s
}

/// Медиана. НУЛИ выбрасываются: `vf_perf_read` на такте, где CCD сделал
/// дополнительный submit, отдаёт пустой набор меток, и «0.00 мс» в таблице —
/// это «метки не дошли», а не «стадия бесплатна». Настоящий ноль у стадии
/// бывает только у выключенного прохода, а он тут всегда включён.
fn median(v: &mut Vec<f32>) -> f32 {
    v.retain(|x| *x > 0.0);
    med(v)
}

/// Медиана БЕЗ выбрасывания нулей (для счётчиков: 0 пар — законное число).
fn med(v: &mut Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let scene = env("PROBE_SCENE").unwrap_or_else(|| "fly".into());
    let speeds: Vec<f32> = env("PROBE_SPEEDS")
        .unwrap_or_else(|| "0,26,120,240".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let ticks: usize = env("PROBE_TICKS").and_then(|v| v.parse().ok()).unwrap_or(8);
    let want: usize = env("PROBE_BODIES").and_then(|v| v.parse().ok()).unwrap_or(24);
    let substeps: u32 = env("PROBE_SUBSTEPS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_SUBSTEPS);

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    /* Сон ВЫКЛЮЧЕН: спящая пара пропускается широкой фазой, и цена списка
     * «на всякий случай» спряталась бы. Меряем худший случай. */
    w.set_sleep(false);
    pile(&mut w, want, substeps);
    let n0 = alive(&w);
    println!(
        "PC| сцена {scene} · тел {n0} · подшагов {substeps} · тактов {ticks} · \
         перф {} · VF_PAIR_UNION={:?}",
        if w.gpu.perf_rows().is_empty() { "выкл" } else { "вкл" },
        env("VF_PAIR_UNION")
    );

    match scene.as_str() {
        /* ---------------- fly: куча в стороне, шар летит В СТОРОНУ --------- */
        "fly" => {
            println!("PC|\nскорость · пар/такт · мс sdf_pairs · мс sdf_contact · мин sdf_contact · мин такт мс · ccd/такт · мс ccd");
            for &s in &speeds {
                let tb = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
                let slot = w
                    .spawn_tet(&tb, [7.9, 9.9, 0.0], [0.0; 3], Kind::Target)
                    .expect("шар не создан");
                /* снаряд как у выстрела: 8 кг */
                let mut gb = w.gpu.read_bodies()[slot];
                gb.vel_m[3] = 1.0 / 8.0;
                gb.misc[2] = 1.0 / 8.0;
                w.gpu.write_slots(&[(slot, gb)]);
                w.bodies[slot].mass = 8.0;
                w.gpu.wait_idle();
                let (mut pairs, mut pr, mut ct, mut tk) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let (mut cc, mut ccms) = (Vec::new(), Vec::new());
                for _ in 0..ticks {
                    w.gpu.wait_idle();
                    pin(&mut w, slot, [7.9, 9.9, 0.0], [-s, 0.0, 0.0]);
                    let t0 = Instant::now();
                    w.step(DT, substeps, ITERS);
                    w.gpu.wait_idle();
                    tk.push(t0.elapsed().as_secs_f32() * 1e3);
                    /* События CCD за такт: раскол выключен, поэтому читаем кольцо
                     * сами. Ненулевой ev0.w — это CCD-событие (см. live.rs). */
                    let ev = w.gpu.read_impact_events();
                    cc.push(ev.iter().filter(|e| e[3] > 0.0).count() as f32);
                    ccms.push(stage_ms(&w.gpu, &["ccd", "sdf_ccd_pairs"]));
                    if env("PROBE_DBG").is_some() {
                        let rows = w.gpu.perf_rows();
                        let rows: f32 = rows.iter().map(|r| r.mean_ms).sum();
                        println!(
                            "PC| dbg: такт мс {:.1} · submits {} · строк перфа {} · сумма стадий {:.2} · last_tick {:.2}",
                            tk[tk.len() - 1],
                            w.gpu.tick_submits(),
                            w.gpu.perf_rows().len(),
                            rows,
                            w.gpu.perf_last_tick_ms()
                        );
                    }
                    pairs.push(w.gpu.read_sdf_pair_sum() as f32);
                    pr.push(stage_ms(&w.gpu, &["sdf_pairs", "sdf_pairs_parts"]));
                    ct.push(stage_ms(&w.gpu, &["sdf_contact"]));
                }
                println!(
                    "PC| {s:6.0} · {:8.1} · {:6.2} · {:7.2} · {:7.2} · {:6.2} · {:8.1} · {:6.2}",
                    med(&mut pairs),
                    median(&mut pr),
                    median(&mut ct.clone()),
                    ct.iter().copied().filter(|x| *x > 0.0).fold(f32::MAX, f32::min),
                    tk.iter().copied().filter(|x| *x > 0.0).fold(f32::MAX, f32::min),
                    med(&mut cc),
                    median(&mut ccms)
                );
                w.despawn_manual(slot);
                w.gpu.wait_idle();
            }
        }
        /* ---------------- impact: шар летит В кучу -------------------------- */
        "impact" => {
            w.set_fracture(env("VF_FRACTURE").as_deref() != Some("0"));
            for &s in &speeds {
                let cracks0 = w.cracks;
                let alive0 = alive(&w);
                let tb = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
                let slot = w
                    .spawn_tet(&tb, [-2.5, 0.7, 0.0], [s as f64, 0.0, 0.0], Kind::Target)
                    .expect("шар не создан");
                w.gpu.wait_idle();
                let (mut pen, mut hits, mut pairs) = (0.0f32, 0usize, 0.0f32);
                let (mut ccd, mut ccms, mut tk) = (0usize, Vec::new(), Vec::new());
                for k in 0..14 {
                    let t0 = Instant::now();
                    w.step(DT, substeps, ITERS);
                    w.gpu.wait_idle();
                    tk.push(t0.elapsed().as_secs_f32() * 1e3);
                    ccd += w.gpu.read_impact_events().iter().filter(|e| e[3] > 0.0).count();
                    ccms.push(stage_ms(&w.gpu, &["ccd", "sdf_ccd_pairs"]));
                    if env("PROBE_DBG").is_some() {
                        let b = w.gpu.read_bodies();
                        let ev = w.gpu.read_impact_events();
                        let pc = w.gpu.read_sdf_paircnt();
                        println!(
                            "PC|   такт {k:2}: шар x {:6.3} vx {:7.2} · пар/подшаг {} · сумм {} · событий {}",
                            b[slot].pos_r[0], b[slot].vel_m[0], pc[0], w.gpu.read_sdf_pair_sum(),
                            ev.iter().filter(|e| e[3] > 0.0).count()
                        );
                    }
                    let cs = w.gpu.read_contacts();
                    for c in cs.iter().flatten() {
                        pen = pen.max(c.pen);
                    }
                    hits = hits.max(cs.get(slot).map(|v| v.len()).unwrap_or(0));
                    pairs = pairs.max(w.gpu.read_sdf_pair_sum() as f32);
                }
                /* Раскол решается по событиям ПРОШЛОГО такта — даём время. */
                for _ in 0..3 {
                    w.step(DT, substeps, ITERS);
                    w.gpu.wait_idle();
                }
                let snap = w.gpu.read_bodies();
                let vx = snap[slot].vel_m[0];
                let px = snap[slot].pos_r[0];
                println!(
                    "PC| {s:6.0} · трещин {:2} · тел {:+3} · pen {:.4} м · контактов у шара {:2} · пар/такт {:6.0} · ccd {ccd:2} · мс ccd {:5.2} · такт мс {:6.1} · vx_шар {vx:7.2} · x {px:6.2} · жив {}",
                    w.cracks - cracks0,
                    alive(&w) as i64 - alive0 as i64,
                    pen,
                    hits,
                    pairs,
                    median(&mut ccms),
                    median(&mut tk),
                    w.bodies[slot].alive
                );
                w.despawn_manual(slot);
                w.gpu.wait_idle();
            }
        }
        /* ---------------- rest: куча стоит 200 тактов ----------------------- */
        "rest" => {
            w.set_fracture(true);
            let cracks0 = w.cracks;
            let a0 = alive(&w);
            let (mut v20, mut v40, mut v200) = (0.0f64, 0.0f64, 0.0f64);
            let (mut ccd, mut tk) = (0usize, Vec::new());
            let mut min_y = f32::MAX;
            /* ПОКОЙ — ЭТО НЕ ТОЛЬКО |v|max. «Не ползёт ли» проверяется двумя
             * разностями между снимками: смена скоростей за 20 тактов
             * (|Δv| 20→40) и смещение поз за 180 (дрейф 20→200). Толчок,
             * который контакт не поймал, виден именно в них, а |v|max в одной
             * точке — только в момент попадания. */
            let snap_at = |w: &mut Live| -> (f32, f32, Vec<[f32; 6]>) {
                w.gpu.wait_idle();
                let snap = w.gpu.read_bodies();
                let mut vmax = 0.0f32;
                let mut ymin = f32::MAX;
                let mut rows = Vec::new();
                for g in snap.iter().take(w.gpu.n) {
                    let v = (g.vel_m[0] * g.vel_m[0]
                        + g.vel_m[1] * g.vel_m[1]
                        + g.vel_m[2] * g.vel_m[2])
                        .sqrt();
                    vmax = vmax.max(v);
                    ymin = ymin.min(g.pos_r[1]);
                    rows.push([
                        g.pos_r[0], g.pos_r[1], g.pos_r[2],
                        g.vel_m[0], g.vel_m[1], g.vel_m[2],
                    ]);
                }
                (vmax, ymin, rows)
            };
            let mut s20: Option<Vec<[f32; 6]>> = None;
            let mut s100: Option<Vec<[f32; 6]>> = None;
            let (mut dv40, mut drift, mut drift_late, mut dv_late) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut drift_body = usize::MAX;
            for t in 0..200 {
                let t0 = Instant::now();
                w.step(DT, substeps, ITERS);
                tk.push(t0.elapsed().as_secs_f32() * 1e3);
                if env("PROBE_DBG").is_some() && t % 5 == 0 {
                    let (vm, ym, _) = snap_at(&mut w);
                    let cs = w.gpu.read_contacts();
                    let nc: usize = cs.iter().map(|v| v.len()).sum();
                    println!("PC| такт {t:3}: |v|max {vm:.4} · min y {ym:+.4} · контактов {nc}");
                }
                ccd += w.last_ccd as usize;
                if t == 19 || t == 39 || t == 99 || t == 199 {
                    let (vmax, ymin, rows) = snap_at(&mut w);
                    min_y = min_y.min(ymin);
                    match t {
                        19 => {
                            v20 = vmax as f64;
                            s20 = Some(rows);
                        }
                        99 => {
                            s100 = Some(rows.clone());
                        }
                        39 => {
                            v40 = vmax as f64;
                            if let Some(a) = &s20 {
                                for (k, r) in rows.iter().enumerate() {
                                    if k >= a.len() {
                                        break;
                                    }
                                    let d = [
                                        r[3] - a[k][3],
                                        r[4] - a[k][4],
                                        r[5] - a[k][5],
                                    ];
                                    dv40 = dv40.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
                                }
                            }
                        }
                        _ => {
                            v200 = vmax as f64;
                            for (src, out) in [(&s20, &mut drift), (&s100, &mut drift_late)] {
                                if let Some(a) = src {
                                    for (k, r) in rows.iter().enumerate() {
                                        if k >= a.len() {
                                            break;
                                        }
                                        let d = [r[0] - a[k][0], r[1] - a[k][1], r[2] - a[k][2]];
                                        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                                        if std::ptr::eq(src as *const _, &s100 as *const _) {
                                            let e = [r[3] - a[k][3], r[4] - a[k][4], r[5] - a[k][5]];
                                            dv_late = dv_late.max((e[0]*e[0]+e[1]*e[1]+e[2]*e[2]).sqrt());
                                        }
                                        if dist > *out {
                                            *out = dist;
                                            if std::ptr::eq(src as *const _, &s20 as *const _) {
                                                drift_body = k;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            w.gpu.wait_idle();
            let mut tkm = tk.clone();
            println!(
                "PC| самоколется ли куча: трещин {} за 200 тактов · тел {a0} → {} · |v|max такт 20 = {v20:.4} · 40 = {v40:.4} · 200 = {v200:.4} м/с · max|Δv| 20→40 = {dv40:.4} м/с · дрейф 20→200 = {drift:.4} м (тело #{drift_body}) · 100→200 = {drift_late:.4} м · max|Δv| 100→200 = {dv_late:.4} · min y {min_y:.3} · ccd {ccd} · такт мс {:.1}",
                w.cracks - cracks0,
                alive(&w),
                median(&mut tkm)
            );
            println!(
                "PC| пар последнего подшага {:?} · пар/такт {}",
                w.gpu.read_sdf_paircnt(),
                w.gpu.read_sdf_pair_sum()
            );
        }
        /* ---------------- boundary: порог CCD по толщине --------------------- */
        "boundary" => {
            /* Мишень — шар радиуса `PROBE_TARGET_R` (толщина = 2r), снаряд —
             * шар r=0.14. Порог CCD по подшагу: |v_отн|·h = 0.5·min(толщин). */
            let tr = env_f32("PROBE_TARGET_R", 0.07);
            let th = 2.0 * tr;
            let h = DT / substeps as f32;
            let v_star = (0.5 * th.min(0.28) / h) as f64;
            println!(
                "PC| порог: толщина мишени {th:.3} м · h {h:.5} с · v* = 0.5·th/h = {v_star:.2} м/с"
            );
            for frac in [0.4f64, 0.5, 0.6] {
                let v = v_star * frac;
                let tgt = TetBody::ball([0.0, 0.0, 0.0], tr, 0);
                let ts = w
                    .spawn_tet(&tgt, [0.0, 4.0, 0.0], [0.0; 3], Kind::Target)
                    .expect("мишень не создана");
                let mut gb = w.gpu.read_bodies()[ts];
                gb.vel_m[3] = 1.0 / 8.0;
                gb.misc[2] = 1.0 / 8.0;
                w.gpu.write_slots(&[(ts, gb)]);
                w.bodies[ts].mass = 8.0;
                let pr = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
                let ps = w
                    .spawn_tet(&pr, [-0.8, 4.0, 0.0], [v, 0.0, 0.0], Kind::Target)
                    .expect("снаряд не создан");
                let mut gb = w.gpu.read_bodies()[ps];
                gb.vel_m[3] = 1.0 / 8.0;
                gb.misc[2] = 1.0 / 8.0;
                w.gpu.write_slots(&[(ps, gb)]);
                w.bodies[ps].mass = 8.0;
                w.gpu.wait_idle();
                let (mut ccd, mut dv_target, mut pass_through) = (0usize, 0.0f32, true);
                let t0 = w.gpu.read_bodies()[ts].vel_m;
                for _ in 0..10 {
                    w.step(DT, substeps, ITERS);
                    w.gpu.wait_idle();
                    let ev = w.gpu.read_impact_events();
                    ccd += ev.iter().filter(|e| e[3] > 0.0).count();
                    let now = w.gpu.read_bodies();
                    let d = [
                        now[ts].vel_m[0] - t0[0],
                        now[ts].vel_m[1] - t0[1],
                        now[ts].vel_m[2] - t0[2],
                    ];
                    dv_target = dv_target.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
                    /* пролёт: снаряд ушёл ДАЛЬШЕ мишени с сохранённой скоростью */
                    if now[ps].pos_r[0] < 0.0 && (now[ps].vel_m[0] as f64) > 0.9 * v {
                        pass_through = true;
                    } else if now[ps].pos_r[0] > 0.0 {
                        pass_through = false;
                    }
                }
                let now = w.gpu.read_bodies();
                println!(
                    "PC|   {frac:3.1}·v* = {v:6.2} м/с · событий CCD {ccd:2} · Δv мишени {dv_target:6.2} м/с · \
                     снаряд vx {:.2} (было {v:.2}) · x {:.3} · пролёт {}",
                    now[ps].vel_m[0], now[ps].pos_r[0],
                    if pass_through { "ДА" } else { "нет" }
                );
                for s in [ps, ts] {
                    w.despawn_manual(s);
                }
                w.gpu.wait_idle();
            }
        }
        other => println!("PC| неизвестная сцена {other}"),
    }
}
