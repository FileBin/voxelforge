// ЦЕНА стадии `sdf_contact` на сцене «шар в кучу» и СВЕРКА физики.
//
//   VF_PERF=1 PROBE_SCENE=impact PROBE_BODIES=45 PROBE_SPEED=26 PROBE_TICKS=12 \
//     cargo run --release -p voxelforge-refsim --example probe_sdf_contact_perf
//
// Сцены (`PROBE_SCENE`):
//   impact  куча из `PROBE_BODIES` осколков и шар 8 кг, летящий В КУЧУ со
//           скоростью `PROBE_SPEED` (по умолчанию 26 м/с) — тот момент, где
//           стадия брала десятки миллисекунд.
//   single  контроль: ОДИН осколок (плита расколота, остальные убраны) и тот
//           же шар в него.
//
// ПОЧЕМУ КУЧА РАСКЛАДЫВАЕТСЯ РЕШЁТКОЙ, А НЕ ОСАЖИВАЕТСЯ ФИЗИКОЙ. Осадка — это
// десятки тактов решателя, а в решателе импульсы копятся `atomicAdd` по float:
// порядок не определён, позы расходятся в последних разрядах и за десятки
// тактов хаотическая куча расходится ЗАМЕТНО (проверено: два прогона ОДНОГО
// бинарника давали шар в x −1.20 и −0.99 после первого такта). Сверять физику
// «до/после» на такой сцене нельзя — разница правки тонет в разнице прогонов.
// Поэтому осколки ставятся РЕШЁТКОЙ на CPU (позы — чистая функция индекса), и
// сцена воспроизводится бит в бит. `PROBE_FREEZE=1` дополнительно прибивает
// ВСЕ тела к этим позам каждый такт: тогда список контактов — чистая функция
// поз, и «до/после» сравнивается побайтово (это и есть сверка физики).
//
// Что печатается:
//   * по такту — время стадии `sdf_contact` и `sdf_pairs_parts` (таймстемпы
//     GPU, последний такт), время такта целиком, пар, контактов и
//     ЦЕЛОЧИСЛЕННЫЙ дайджест контактов (суммы глубин и нормалей в микронах:
//     порядок обхода на него не влияет);
//   * в конце — среднее/максимум стадий, строка гистограммы пар и отсевы
//     широкой фазы за прогон (угловые/пустые).
use std::time::Instant;

use voxelforge_world::live::{Kind, Live, DEFAULT_ITERATIONS, DEFAULT_SUBSTEPS, MIN_TETS};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

const DT: f32 = 1.0 / 20.0;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn env_u32(name: &str, def: u32) -> u32 {
    env(name).and_then(|v| v.parse().ok()).unwrap_or(def)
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

/// Плита → куча из `want` тел: дробим крупнейшее тело, пока не наберём (как
/// `probe_sdf_many::fill`). Осколки получают поле-подсетку родителя — ровно
/// тот случай, ради которого считается габарит части.
fn pile(w: &mut Live, want: usize) {
    let mut guard = 0;
    while alive(w) < want && guard < 200 {
        guard += 1;
        let mut big: Vec<usize> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && w.bodies[i].kind != Kind::Bullet)
            .collect();
        big.sort_by_key(|&i| std::cmp::Reverse(w.bodies[i].tets.len()));
        let Some(&bi) = big.first() else { break };
        if w.bodies[bi].tets.len() < 2 * MIN_TETS {
            break;
        }
        let p = w.bodies[bi].pos;
        let before = alive(w);
        w.split(bi, [p[0] as f32 + 0.03, p[1] as f32 + 0.05, p[2] as f32 + 0.02], 9000.0, 8);
        sync(w);
        if alive(w) == before {
            break;
        }
    }
    w.gpu.wait_idle();
}

/// Поставить все тела в решётку — ДЕТЕРМИНИРОВАННО (поза = чистая функция
/// индекса). Заодно обнуляются скорости: сцена начинает такт с покоя.
fn layout_grid(w: &mut Live) {
    let mut m = w.gpu.read_bodies();
    let idx: Vec<usize> = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive && i < m.len())
        .collect();
    let nx = 4usize;
    let ny = 4usize;
    let sp = 0.30f32;
    for (k, &i) in idx.iter().enumerate() {
        let (ix, iy, iz) = (k % nx, (k / nx) % ny, k / (nx * ny));
        let p = [
            (ix as f32 - 1.5) * sp,
            0.55 + iy as f32 * sp,
            0.5 + (iz as f32 - 0.5) * sp,
        ];
        m[i].pos_r = [p[0], p[1], p[2], m[i].pos_r[3]];
        m[i].prev_pos_r = [p[0], p[1], p[2], m[i].prev_pos_r[3]];
        m[i].quat = [1.0, 0.0, 0.0, 0.0];
        m[i].prev_quat = [1.0, 0.0, 0.0, 0.0];
        m[i].vel_m = [0.0, 0.0, 0.0, m[i].vel_m[3]];
        m[i].ang_i = [0.0, 0.0, 0.0, m[i].ang_i[3]];
        m[i].misc[1] = 0.0;
        m[i].anchor = [p[0], p[1], p[2], 0.0];
        if i < w.bodies.len() {
            w.bodies[i].pos = [p[0] as f64, p[1] as f64, p[2] as f64];
            w.bodies[i].quat = [1.0, 0.0, 0.0, 0.0];
            w.bodies[i].vel = [0.0, 0.0, 0.0];
        }
    }
    w.gpu.write_bodies(&m);
    for (k, g) in m.iter().enumerate() {
        if k < w.mirror.len() {
            w.mirror[k] = *g;
        }
    }
    w.gpu.wait_idle();
}

/// Прибить все тела к снимку: список контактов становится чистой функцией
/// поз, поэтому «до/после» правки сравниваются побайтово.
fn repin(w: &mut Live, snap: &[voxelforge_world::sim::GpuBody]) {
    w.gpu.write_bodies(snap);
    w.gpu.wait_idle();
}

/// Дайджест списка контактов: (число, Σ глубин в микронах, Σ |n| в микронах).
/// ЦЕЛОЧИСЛЕННЫЙ — сумма не зависит от порядка обхода, поэтому два прогона с
/// одной физикой дают одно и то же число бит в бит.
fn digest(w: &Live) -> (usize, i64, i64) {
    let cs = w.gpu.read_contacts();
    let mut n = 0usize;
    let (mut pen, mut nn) = (0i64, 0i64);
    for c in cs.iter().flatten() {
        n += 1;
        pen += (c.pen as f64 * 1e6).round() as i64;
        nn += ((c.n[0] * c.n[0] + c.n[1] * c.n[1] + c.n[2] * c.n[2]).sqrt() as f64 * 1e6)
            .round() as i64;
    }
    (n, pen, nn)
}

fn texparity(w: &mut Live, tag: &str) {
    w.gpu.wait_idle();
    let (mut slots, mut bad) = (0usize, 0usize);
    let mut worst = 0.0f32;
    for i in 0..w.bodies.len() {
        if !w.bodies[i].alive {
            continue;
        }
        if let Some((n, mx, frac, mv)) = w.gpu.sdf_tex_node_parity(i, 4000, 0x1234 + i as u32, false) {
            if n > 0 {
                slots += 1;
                if frac > 0.0 {
                    bad += 1;
                    worst = worst.max(frac);
                }
                println!(
                    "TP| [{tag}] слот {i} (id {}) · точек {n} · max|Δ| {mx:e} · несовпадений {frac:e} · max|v| {mv:.2}",
                    w.bodies[i].id
                );
            }
        }
    }
    println!("TP| [{tag}] итог: слотов {slots} · с расхождением {bad} · худшая доля {worst:e}");
}

fn main() {
    let sh = find_shaders(None).unwrap();
    let scene = env("PROBE_SCENE").unwrap_or_else(|| "impact".into());
    let want = env_u32("PROBE_BODIES", 45) as usize;
    let ticks = env_u32("PROBE_TICKS", 12) as usize;
    let speed = env_f32("PROBE_SPEED", 26.0);
    let substeps = env_u32("PROBE_SUBSTEPS", DEFAULT_SUBSTEPS);

    let mut w = Live::new(&sh);
    w.set_fracture(false);
    w.set_sleep(false);
    let freeze = env("PROBE_FREEZE").as_deref() == Some("1");
    pile(&mut w, want);
    layout_grid(&mut w);
    println!(
        "SC| сцена {scene} · тел {} · подшагов {substeps} · тактов {ticks} · скорость {speed} · \
         перф {} · гист {} · прибито {}",
        alive(&w),
        if w.gpu.perf_on() { "вкл" } else { "выкл" },
        if env("VF_PAIR_HIST").is_some() { "вкл" } else { "выкл" },
        if freeze { "да" } else { "нет" }
    );

    /* Куда стрелять: в центр решётки (куча) или в единственное тело. */
    let target = if scene == "single" {
        let mut big: Vec<usize> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].alive && i < w.gpu.read_bodies().len())
            .collect();
        big.sort_by_key(|&i| std::cmp::Reverse(w.bodies[i].tets.len()));
        let keep = *big.first().expect("пустая сцена");
        for &i in &big {
            if i != keep {
                w.despawn_manual(i);
            }
        }
        w.gpu.wait_idle();
        let b = w.gpu.read_bodies();
        [b[keep].pos_r[0], b[keep].pos_r[1], b[keep].pos_r[2]]
    } else {
        /* центр решётки: x≈0, y≈1.0, z≈0.5 */
        [0.0, 1.0, 0.5]
    };

    let tb = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    /* Прибитая сцена — шар СРАЗУ в цели (иначе он за такт не долетит и список
     * контактов пуст): сверяется физика, а не подлёт. */
    let start_x = if freeze { target[0] } else { target[0] - 1.6 };
    let ball_slot = w
        .spawn_tet(
            &tb,
            [start_x as f64, target[1] as f64, target[2] as f64],
            [if freeze { 0.0 } else { speed } as f64, 0.0, 0.0],
            Kind::Target,
        )
        .expect("шар не создан");
    let mut gb = w.gpu.read_bodies()[ball_slot];
    gb.vel_m[3] = 1.0 / 8.0;
    gb.misc[2] = 1.0 / 8.0;
    w.gpu.write_slots(&[(ball_slot, gb)]);
    w.bodies[ball_slot].mass = 8.0;
    w.gpu.wait_idle();
    /* Снимок для `PROBE_FREEZE`: сюда же прибиваются все тела каждый такт. */
    let frozen = w.gpu.read_bodies();

    /* VF_BLOCKCHECK=1 — сверка карты минимумов с содержимым полей (хостом):
     * слово блока обязано быть минимумом значений его узлов. Расхождение =
     * потерянный контакт (перебор пропустит блок, где значение ниже). */
    if env("VF_BLOCKCHECK").is_some() {
        let (s, b, bad, worst) = w.gpu.check_block_maps(64);
        println!(
            "SC| карта минимумов: слотов {s} · блоков {b} · расхождений {bad} · худшее {worst:.4} узла"
        );
    }

    let mut ms: Vec<f32> = Vec::new();
    /* ДИАГНОСТИКА (PROBE_TEXPARITY=1): образ поля против SSBO НА ЖИВОЙ СЦЕНЕ.
     * В тесте паритета поля заливаются хостом (`upload_sdf`); здесь часть полей
     * запёк `shard_field.comp` и залита в образ копией из SSBO — то есть
     * проверяется ровно тот путь, которым живёт раскол. Печатается max|Δ| и
     * доля несовпадений битов по слотам. Гоняется ДВА раза: после сборки сцены
     * и после тактов (расколы в такте тоже перезаливают области). */
    if env("PROBE_TEXPARITY").is_some() {
        texparity(&mut w, "до");
    }

    let mut wide: Vec<f32> = Vec::new();
    let mut tks: Vec<f32> = Vec::new();
    let mut pairs: Vec<f32> = Vec::new();
    let (mut cut_corner, mut cut_empty) = (0u64, 0u64);
    println!(
        "SC|\nSC| такт · contact мс · такт мс · пар/такт · контактов · pen · n · x шара · vx шара"
    );
    for k in 0..ticks {
        if freeze {
            repin(&mut w, &frozen);
        }
        w.gpu.wait_idle();
        let t0 = Instant::now();
        w.step(DT, substeps, DEFAULT_ITERATIONS);
        w.gpu.wait_idle();
        let tk = t0.elapsed().as_secs_f32() * 1e3;
        let cms = w.gpu.stage_ms_last("sdf_contact");
        let wms = w.gpu.stage_ms_last("sdf_pairs_parts");
        let h = w.gpu.sdf_pair_hist();
        cut_corner += h.cut_corner as u64;
        cut_empty += h.cut_empty as u64;
        let (n, pen, nn) = digest(&w);
        let pr = w.gpu.read_sdf_pair_sum() as f32;
        let b = w.gpu.read_bodies();
        if cms > 0.0 {
            ms.push(cms);
        }
        if wms > 0.0 {
            wide.push(wms);
        }
        tks.push(tk);
        pairs.push(pr);
        println!(
            "SC| {k:3} · {:8.2} · {:7.1} · {:8.0} · {:9} · {:9.4} · {:6.3} · {:7.3} · {:8.2}",
            cms,
            tk,
            pr,
            n,
            pen as f64 * 1e-6,
            nn as f64 * 1e-6,
            b[ball_slot].pos_r[0],
            b[ball_slot].vel_m[0]
        );
    }
    if env("PROBE_TEXPARITY").is_some() {
        texparity(&mut w, "после");
    }
    let stat = |v: &mut Vec<f32>, name: &str| {
        if v.is_empty() {
            println!("SC| {name}: нет данных (VF_PERF выключен?)");
            return;
        }
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let max = v.iter().copied().fold(0.0f32, f32::max);
        let min = v.iter().copied().fold(f32::MAX, f32::min);
        v.sort_by(|a, b| a.total_cmp(b));
        let p50 = v[v.len() / 2];
        println!(
            "SC| {name}: среднее {mean:.2} · макс {max:.2} · мин {min:.2} · медиана {p50:.2} мс"
        );
    };
    stat(&mut ms, "contact");
    stat(&mut wide, "широкая фаза");
    stat(&mut tks, "такт");
    println!(
        "SC| пар за прогон: сумма {} · макс/такт {}",
        pairs.iter().sum::<f32>(),
        pairs.iter().copied().fold(0.0f32, f32::max)
    );
    println!(
        "SC| отсевы широкой фазы за прогон: угловых {cut_corner} · пустых {cut_empty}"
    );
    println!("SC| {}", w.gpu.sdf_hist_line());
    if env("PROBE_DETAIL").is_some() {
        for l in w.gpu.sdf_hist_detail() {
            println!("SC| {l}");
        }
        let parts = w.gpu.read_parts(alive(&w).max(1));
        let with_parts = parts.iter().filter(|(c, _)| *c > 0).count();
        println!(
            "SC| частей: тел с разложением {with_parts} из {} · всего частей {}",
            parts.len(),
            parts.iter().map(|(c, _)| (*c).max(1) as usize).sum::<usize>()
        );
        /* Габарит поля против габарита части: если бокс перебора (части) на
         * порядок больше самого осколка — перебирается пустота. */
        let bodies = w.gpu.read_bodies();
        for i in 0..w.bodies.len().min(6) {
            let b = &w.bodies[i];
            let Some(f) = b.sdf.as_ref() else { continue };
            let dm = [f.dims[0], f.dims[1], f.dims[2]];
            let field_nodes = dm[0] * dm[1] * dm[2];
            let (pc, rows) = &parts[i];
            let (npart, occ) = if *pc == 0 {
                (field_nodes, 0.0)
            } else {
                let r = &rows[0];
                let sz = [
                    (r.1[0] - r.0[0] + 1.0).max(1.0),
                    (r.1[1] - r.0[1] + 1.0).max(1.0),
                    (r.1[2] - r.0[2] + 1.0).max(1.0),
                ];
                ((sz[0] * sz[1] * sz[2]) as usize, r.4)
            };
            let full = if *pc == 0 { 1 } else { 1 };
            println!(
                "SC|  тело {i}: поле {}×{}×{} = {} узлов (шаг {:.4}) · бокс перебора {} узлов · занято {:.0} · {}",
                dm[0],
                dm[1],
                dm[2],
                field_nodes,
                f.step,
                npart,
                occ,
                if *pc == 0 { "части нет" } else { "часть" },
            );
            let _ = full;
        }
    }
}
