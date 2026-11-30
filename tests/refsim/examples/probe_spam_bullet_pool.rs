//! ПУЛ СНАРЯДОВ: что остаётся в слоте, который переиспользован.
//!
//! Гипотеза (проверяется здесь): `MAX_BULLETS = 12` — при 13-м выстреле самый
//! старый снаряд деспавнится, его слот уходит в free-list, и новый спавн
//! забирает ТОТ ЖЕ слот. Если в слоте остаётся старое поле/описание/меш
//! (SDF-дескриптор, cached `local`, indirect-команда, вершины), мир начинает
//! рисовать/считать чужую геометрию — снаружи это «мусорные треугольники».
//!
//! Проверяется три случая, каждый — по ФАКТАМ с устройства, не по CPU-догадке:
//!
//!   A. Слот КРУПНОГО тела → снаряд. Слот освобождается деспавном по границам
//!      (тело улетает за ящик), затем в него вселяется снаряд: поле обязано
//!      быть полем ШАРА (размеры, шаг, значения), а нарисованные вершины —
//!      лежать в пределах радиуса шара от его центра, а не старого куба.
//!   B. 13-й снаряд вытесняет 1-й (MAX_BULLETS). Проверяется, что вытеснен
//!      именно самый старый, что новый id не совпал со старым, что поле/меш
//!      слота — шаровые, а счётчики деспавна «вытеснено» +1.
//!   C. Серия выстрелов (VF_SHOTS): на каждом вытеснении — те же проверки
//!      плюс сверка «сумма тетов на устройстве = сумма на CPU» (утечка пула).
//!
//! Что НЕ проверяется (нужна публичная функция): содержимое кэша `local`
//! (`LiveBody.local` приватный) и таблица дескрипторов SDF (`sdf_desc` без
//! чтения). Оба косвенно покрыты: `local` пересобирается в `rebuild()`, а
//! дескриптор перезаливается `upload_sdf` по `geom_dirty` — проверяется факт,
//! что геометрия на устройстве соответствует НОВОМУ телу.
//!
//! Запуск:
//!   VF_SHADERS=$SPV VK_ICD_FILENAMES=$LVP \
//!     cargo run --release -p voxelforge-refsim --example probe_spam_bullet_pool
//! Переменные: VF_SHOTS=30 (серия C), VF_SPEED=2.0, VF_QUEUES, VF_DT/VF_SUB/VF_ITER.

use voxelforge_world::live::{Kind, Live, MAX_BULLETS};
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::TetBody;

/// Снимок слота ДО переиспользования.
#[derive(Clone)]
struct Old {
    slot: usize,
    id: u64,
    kind: Kind,
    tets: usize,
    has_sdf: bool,
    dims: [usize; 3],
    step: f32,
    mesh: i32,
    pos: [f64; 3],
}

fn snap_slot(w: &Live, slot: usize) -> Old {
    let b = &w.bodies[slot];
    Old {
        slot,
        id: b.id,
        kind: b.kind,
        tets: b.tets.len(),
        has_sdf: b.sdf.is_some(),
        dims: b.sdf.as_ref().map(|f| f.dims).unwrap_or([0; 3]),
        step: b.sdf.as_ref().map(|f| f.step).unwrap_or(0.0),
        mesh: b.mesh,
        pos: b.pos,
    }
}

fn field_sum(f: &voxelforge_world::field::NodeField) -> f64 {
    f.val.iter().map(|v| *v as f64).sum()
}

/// Вершины слота с устройства — ТОЛЬКО там, где пул мешей host-visible
/// (lavapipe; на RADV эти буферы device-local и `read_mesh_debug` паникует
/// «буфер не host-visible»). Поэтому — по флагу VF_MESH_READ=1.
fn mesh_verts(w: &mut Live, slot: usize, n: usize) -> Option<(Vec<[f32; 6]>, usize)> {
    if std::env::var("VF_MESH_READ").is_err() {
        return None;
    }
    let count = w.gpu.mesh_index_count(slot) as usize;
    let (v, _i) = w.gpu.read_mesh_debug(slot, n.max(1));
    Some((v, count))
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V: VF_SHADERS=...");
    let shots: usize = std::env::var("VF_SHOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let speed: f64 = std::env::var("VF_SPEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2.0);
    let dt = 0.05f32;
    let (sub, iter) = (voxelforge_world::live::DEFAULT_SUBSTEPS, voxelforge_world::live::DEFAULT_ITERATIONS);

    /* Эталон снаряда: из него же берёт тело `shoot` (см. live::shoot). */
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let ball_tets = ball.tets.len();
    let ball_dims = ball.sdf().dims;
    let ball_step = ball.sdf().step;
    let ball_sum = field_sum(ball.sdf());
    let r_bound = 0.35f32; /* радиус шара 0.14 + запас на вершину на грани */

    let mut w = Live::new(&sh);
    let (_, _, _, _, split) = w.gpu.queues();
    println!(
        "устройство: {} · очередей {}\nэталон снаряда: тетов {ball_tets} · поле {:?} шаг {:.4} · \
         сумма {:.3}\n",
        w.gpu.name,
        if split { "две" } else { "одна" },
        ball_dims,
        ball_step,
        ball_sum
    );
    let mut bad = 0usize;

    /* ---------- A. слот крупного тела → снаряд ---------- */
    let cube = TetBody::cube([0.0, 0.0, 0.0], 8, 1);
    let cube_tets = cube.tets.len();
    /* Крупное тело рождается НИЖЕ пола: единственный способ освободить его
     * слот законно снаружи — отсечение по границам (`p[1] < −2`). Стенки
     * ящика не дают «улететь» вбок: статические контакты возвращают тело. */
    let slot_a = w
        .spawn_tet(&cube, [0.0, -3.0, 0.0], [0.0, 0.0, 0.0], Kind::Target)
        .expect("нет свободного слота под крупное тело");
    let old_a = snap_slot(&w, slot_a);
    println!(
        "A: крупное тело поставлено в слот {slot_a} (id {}, тетов {cube_tets}) ниже пола — слот освободит отсечение",
        old_a.id
    );
    /* Ждём, пока отсечение по границам его уберёт (позы читаются с устройства
     * раз в CULL_PERIOD тактов). */
    let mut killed = false;
    for k in 0..16 {
        w.step(dt, sub, iter);
        if std::env::var("VF_DEBUG").is_ok() {
            let b = &w.bodies[slot_a];
            println!(
                "   A такт {k}: alive {} поза [{:.2}, {:.2}, {:.2}] v [{:.1}, {:.1}, {:.1}]",
                b.alive, b.pos[0], b.pos[1], b.pos[2], b.vel[0], b.vel[1], b.vel[2]
            );
        }
        if !w.bodies[slot_a].alive {
            killed = true;
            break;
        }
    }
    if !killed {
        println!("!! A: тело в слоте {slot_a} не ушло из мира за 16 тактов — проверки слота пропущены");
        bad += 1;
        std::process::exit(1);
    }
    /* «Призрак» мёртвого слота: indirect-команда мёртвого тела внутри
     * действующего диапазона. Меши пересобираются только по `geom_dirty`, а
     * деспавн его НЕ ставит — до следующего спавна кадр видит старый меш. */
    let ghost = w.gpu.mesh_index_count(slot_a);
    println!(
        "A: после деспавна слот {slot_a}: индекс-команда {ghost} (призрак, если > 0; снимается \
         пересборкой по geom_dirty)"
    );
    println!(
        "A: слот {slot_a} свободен (деспавнов по границам {}) · поле в мире {:?}",
        w.despawn_bounds,
        w.bodies[slot_a].sdf.is_some()
    );
    let from_a = [-5.0, 6.0, 0.0];
    let ok = w.shoot(from_a, [1.0, 0.0, 0.0], 3.0);
    let new_id_a = w
        .bodies
        .iter()
        .position(|b| b.alive && b.id != old_a.id && b.kind == Kind::Bullet)
        .unwrap_or(usize::MAX);
    println!(
        "A: выстрел {} → снаряд в слоте {new_id_a} (ожидался переиспользованный {slot_a})",
        if ok { "принят" } else { "ОТКЛОНЁН" }
    );
    if new_id_a != slot_a {
        println!(
            "   (слот не совпал: free-list LIFO отдаёт последний освобождённый, но между ними мог \
             освободиться другой — проверки ниже всё равно по фактическому слоту)"
        );
    }
    w.step(dt, sub, iter);
    if new_id_a == usize::MAX {
        println!("!! A: снаряд после выстрела не появился — проверки слота пропущены");
        bad += 1;
        std::process::exit(1);
    }
    let slot = new_id_a;
    let b = &w.bodies[slot];
    let mut checks: Vec<(bool, String)> = Vec::new();
    checks.push((b.alive, "тело живо".into()));
    checks.push((b.kind == Kind::Bullet, format!("kind = {:?}", b.kind)));
    checks.push((b.id != old_a.id, format!("id новый ({} ≠ {})", b.id, old_a.id)));
    checks.push((
        b.tets.len() == ball_tets,
        format!("тетов {} (шар {ball_tets})", b.tets.len()),
    ));
    if let Some(f) = &b.sdf {
        checks.push((
            f.dims == ball_dims,
            format!("поле {:?} (шар {ball_dims:?})", f.dims),
        ));
        checks.push((
            (f.step - ball_step).abs() < 1e-6,
            format!("шаг поля {:.4} (шар {:.4})", f.step, ball_step),
        ));
        checks.push((
            (field_sum(f) - ball_sum).abs() < 1e-3,
            format!("сумма поля {:.3} (шар {:.3})", field_sum(f), ball_sum),
        ));
    } else {
        checks.push((false, "поля нет — снаряд без SDF".into()));
    }
    checks.push((
        b.sdf_shift.iter().all(|v| v.abs() < 1e-6),
        format!("сдвиг поля {:?} (допуск 1e-6)", b.sdf_shift),
    ));
    checks.push((b.mesh == -1 && b.lines == -1, format!("mesh {} lines {}", b.mesh, b.lines)));
    /* Поза CPU обновляется `sync_all` раз в 4 такта, поэтому сверяем с
     * допуском на путь за такт (скорость 3 м/с, шаг 0.05 с → 0.15 м). */
    checks.push((
        (0..3).all(|k| (b.pos[k] - from_a[k]).abs() < 0.3),
        format!("поза {:?} (выстрел из {from_a:?})", b.pos),
    ));
    /* Устройство: поза слота и части. */
    if let Some(g) = w.gpu.read_body(slot) {
        let d = (0..3)
            .map(|k| (g.pos_r[k] as f64 - from_a[k]).abs())
            .fold(0.0f64, f64::max);
        checks.push((d < 1e-3, format!("поза на устройстве Δ={d:.4} м")));
    } else {
        checks.push((false, "слот за пределом действующих тел".into()));
    }
    let parts = w.gpu.read_parts(slot + 1);
    if let Some((cnt, _)) = parts.get(slot) {
        checks.push((*cnt <= 1, format!("частей в слоте {cnt} (у шара {})", 1)));
    }
    /* Меш: считаем вершины, которые РИСУЮТСЯ, и проверяем, что все они —
     * шар в локальных координатах. Хвост за indexCount — не рисуется, но его
     * размер показывает, остались ли в слоте вершины старого тела. */
    let idx0 = w.gpu.mesh_index_count(slot);
    checks.push((idx0 > 0, format!("indirect: индексов {idx0}")));
    if let Some((verts, idx)) = mesh_verts(&mut w, slot, 4096) {
        let drawn = (idx as usize).min(verts.len());
        let mut far = 0usize;
        let mut max_r = 0.0f32;
        for v in verts.iter().take(drawn) {
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            max_r = max_r.max(r);
            if r > r_bound {
                far += 1;
            }
        }
        checks.push((
            far == 0,
            format!("вершин за радиусом шара {far} из {drawn} (макс r {max_r:.3})"),
        ));
        let tail_far = verts
            .iter()
            .skip(drawn)
            .filter(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() > r_bound)
            .count();
        checks.push((
            tail_far == 0,
            format!("хвост слота: {tail_far} вершин старого тела за indexCount"),
        ));
    } else {
        println!("   -- вершины слота не читались (VF_MESH_READ=1; пул мешей host-visible только на lavapipe)");
    }

    for (ok, what) in &checks {
        println!("   {} {what}", if *ok { "ok  " } else { "!!  " });
        if !ok {
            bad += 1;
        }
    }

    /* ---------- B. 13-й снаряд вытесняет 1-й ---------- */
    println!("\nB: пул снарядов (MAX_BULLETS={MAX_BULLETS})");
    let mut w = Live::new(&sh);
    let mut ids: Vec<(usize, u64)> = Vec::new();
    for k in 0..MAX_BULLETS {
        let from = [-5.0, 3.0 + 0.3 * k as f64, 0.0];
        if !w.shoot(from, [1.0, 0.0, 0.0], speed) {
            println!("!! B: отказ выстрела {k}");
            bad += 1;
        }
        w.step(dt, sub, iter);
        let (slot, id) = w
            .bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.alive && b.kind == Kind::Bullet)
            .map(|(i, b)| (i, b.id))
            .max_by_key(|(_, id)| *id)
            .expect("снаряд не появился");
        ids.push((slot, id));
    }
    println!(
        "   после {MAX_BULLETS} выстрелов: снарядов {}, деспавнов-вытеснений {} · слоты {:?}",
        w.bullets.len(),
        w.despawn_evicted,
        ids.iter().map(|(s, _)| *s).collect::<Vec<_>>()
    );
    let oldest = ids[0];
    let ev_before = w.despawn_evicted;
    let tets_before = w.tets_in_use();
    let ok = w.shoot([-5.0, 9.0, 0.0], [1.0, 0.0, 0.0], speed);
    w.step(dt, sub, iter);
    let new_id = w.bodies[oldest.0].id;
    let nb = &w.bodies[oldest.0];
    let b_checks: Vec<(bool, String)> = vec![
        (ok, "выстрел принят".into()),
        (w.bullets.len() == MAX_BULLETS, format!("снарядов {}", w.bullets.len())),
        (
            w.despawn_evicted == ev_before + 1,
            format!(
                "деспавнов-вытеснений {} (было {ev_before})",
                w.despawn_evicted
            ),
        ),
        (
            new_id != oldest.1,
            format!("id слота {} новый ({} ≠ {})", oldest.0, new_id, oldest.1),
        ),
        (nb.alive && nb.kind == Kind::Bullet, "слот занят снарядом".into()),
        (
            nb.tets.len() == ball_tets,
            format!("тетов {} (шар {ball_tets})", nb.tets.len()),
        ),
        (
            nb.sdf.as_ref().map(|f| f.dims) == Some(ball_dims),
            format!(
                "поле {:?} (шар {ball_dims:?})",
                nb.sdf.as_ref().map(|f| f.dims)
            ),
        ),
    ];
    for (ok, what) in &b_checks {
        println!("   {} {what}", if *ok { "ok  " } else { "!!  " });
        if !ok {
            bad += 1;
        }
    }
    print!("   тетов в мире до/после вытеснения: {tets_before} → {} (шаг {}", w.tets_in_use(), ball_tets);
    println!(
        ") · на устройстве {}",
        w.gpu
            .read_geometry(w.bodies.len().min(w.gpu.capacity()))
            .len()
    );

    /* ---------- C. серия: каждое вытеснение под проверкой ---------- */
    println!("\nC: серия {shots} выстрелов, проверка каждого переиспользования слота");
    let mut w = Live::new(&sh);
    let mut evictions = 0usize;
    let mut seen: Vec<u64> = Vec::new();
    let mut prev_ev = 0usize;
    let mut bad_c = 0usize;
    for k in 0..shots {
        let before: Vec<Old> = w
            .bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.alive)
            .map(|(i, _)| snap_slot(&w, i))
            .collect();
        let from = [-5.0, 3.0 + 0.2 * (k % 12) as f64, 0.0];
        if !w.shoot(from, [1.0, 0.0, 0.0], speed) {
            println!("   выстрел {k}: ОТКАЗ (отказов {})", w.refused);
            continue;
        }
        w.step(dt, sub, iter);
        let ev = w.despawn_evicted > prev_ev;
        if ev {
            evictions += 1;
        }
        prev_ev = w.despawn_evicted;
        /* Новый снаряд: слот = максимум id. */
        let (slot, id) = match w
            .bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.alive)
            .max_by_key(|(_, b)| b.id)
        {
            Some(v) => (v.0, v.1.id),
            None => continue,
        };
        if seen.contains(&id) {
            println!("!! выстрел {k}: id {id} уже встречался — тело переиспользовано");
            bad_c += 1;
        }
        seen.push(id);
        let nb = &w.bodies[slot];
        let old = before.iter().find(|o| o.slot == slot).cloned();
        let near = (0..3).all(|k| (nb.pos[k] - from[k]).abs() < 0.3 + speed * dt as f64);
        let mut ok = nb.kind == Kind::Bullet
            && nb.tets.len() == ball_tets
            && nb.sdf.as_ref().map(|f| f.dims) == Some(ball_dims)
            && near;
        if let Some(o) = &old {
            /* Переиспользован слот живого тела — это законно только при
             * вытеснении, и тогда старое тело обязано быть снарядом. */
            ok &= o.kind == Kind::Bullet;
            ok &= o.id != id;
        }
        let idx = w.gpu.mesh_index_count(slot);
        ok &= idx > 0;
        let mut far = 0usize;
        if let Some((v, i2)) = mesh_verts(&mut w, slot, 2048) {
            let drawn = (i2 as usize).min(v.len());
            far = v
                .iter()
                .take(drawn)
                .filter(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() > r_bound)
                .count();
            ok &= far == 0;
        }
        let dev = w
            .gpu
            .read_geometry(w.bodies.len().min(w.gpu.capacity()))
            .len();
        let leak = dev != w.tets_in_use();
        if !ok || leak {
            bad_c += 1;
            println!(
                "!! выстрел {k}: слот {slot} id {id}{} · старое: {} · индексов {idx} · вершин вне \
                 радиуса {far} · тетов CPU {} / устройство {dev}",
                if ev {
                    format!(" (вытеснение, было {} тетов, id {})", old.as_ref().map(|o| o.tets).unwrap_or(0), old.as_ref().map(|o| o.id).unwrap_or(0))
                } else {
                    String::new()
                },
                old.as_ref()
                    .map(|o| format!("{:?} {} тетов поле {:?}", o.kind, o.tets, o.dims))
                    .unwrap_or_else(|| "слот был свободен".into()),
                w.tets_in_use()
            );
        }
    }
    bad += bad_c;
    println!(
        "C: выстрелов {shots} · вытеснений {evictions} · снарядов сейчас {} · слотов в пуле {} · \
         нарушений {bad_c} · деспавны: гр {} ttl {} выт {}",
        w.bullets.len(),
        w.bodies.iter().filter(|b| b.alive).count(),
        w.despawn_bounds,
        w.despawn_ttl,
        w.despawn_evicted
    );

    println!(
        "\nИТОГ: {} · нарушений всего {bad}",
        if bad == 0 {
            "слот после переиспользования чист (поле, поза, меш — новые)"
        } else {
            "В СЛОТЕ ОСТАЁТСЯ СТАРОЕ"
        }
    );
    if bad > 0 {
        std::process::exit(1);
    }
}
