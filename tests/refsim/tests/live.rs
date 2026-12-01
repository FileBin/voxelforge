// Живой мир без окна: проверяем, что объект раскалывается по удару и
// ломается ПОВТОРНО, когда снаряд попадает в осколок.
mod common;

use voxelforge_world::live::{Kind, Live};

/// Мир для теста: Vulkan и SPIR-V ищутся общим хелпером `common`.
/// Отсутствие того или другого печатает `SKIP: …` — тест виден в выводе,
/// а не «проходит» вхолостую.
fn world(what: &str) -> Option<Live> {
    if !common::require_vulkan(what) {
        return None;
    }
    let sh = common::shaders_or_skip(what)?;
    Some(Live::new(&sh))
}

// ─── Мера проникновения: ПОВЕРХНОСТИ ПОЛЕЙ, а не оболочка тетов ─────────────
//
// `Live::max_pen()` меряет перекрытие ТЕТРАЭДРОВ через CPU-оракул
// `collide::build`. С `b4e16e3` (SDF-контакты — путь по умолчанию) физика
// разрешает ПОВЕРХНОСТИ ПОЛЕЙ, а ноль поля осколка лежит примерно на полшага
// сетки ВНЕ его тет-оболочки (шаги полей осколков 0.023–0.070 м). Поэтому на
// SDF-пути тет-мера показывает 5–7 см там, где тела стоят по полям вплотную.
//
// Дословно пробу `examples/probe_pen_scenes.rs` брать нельзя: там
// `-v.max(wv) * fa.step`, где `v` в шагах узла, `wv` уже в метрах, а результат
// ещё раз умножается на шаг (занижение до 14×), и мера узельная — перекрытие
// меньше шага сетки (те самые 3 см при шаге 0.023–0.07 м) она не видит.
// Подробности — `docs/diag-physics-regressions.md`, раздел 5.2.

fn rot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [-q[1], -q[2], -q[3]];
    let cx = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let t = [cx[0] + q[0] * v[0], cx[1] + q[0] * v[1], cx[2] + q[0] * v[2]];
    let c2 = [
        u[1] * t[2] - u[2] * t[1],
        u[2] * t[0] - u[0] * t[2],
        u[0] * t[1] - u[1] * t[0],
    ];
    [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
}

fn rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    rot_inv([q[0], -q[1], -q[2], -q[3]], v)
}

/// Полуширина поля тела вдоль +X: расстояние от центра до нуля поля (метры).
/// Нужна, чтобы ставить синтетические пары по ПОВЕРХНОСТИ ПОЛЯ, а не по
/// оболочке тетов — это разные поверхности с расхождением в полшага сетки.
fn field_half_width(w: &Live, b: usize) -> f64 {
    let bb = &w.bodies[b];
    let f = bb.sdf.as_ref().expect("у тела нет поля");
    let y = (f.dims[1] / 2) as usize;
    let z = (f.dims[2] / 2) as usize;
    let row: Vec<(f32, f32)> = (0..f.dims[0])
        .map(|x| {
            let v = f.val[(z * f.dims[1] + y) * f.dims[0] + x];
            let pos = ((f.lo[0] + x as i32) as f32 * f.step + bb.sdf_shift[0]) as f32;
            (pos, v)
        })
        .collect();
    // Ноль между последним отрицательным и первым положительным узлом (по +X).
    let mut zero = 0.0f32;
    for k in 1..row.len() {
        let (p0, v0) = row[k - 1];
        let (p1, v1) = row[k];
        if v0 < 0.0 && v1 >= 0.0 {
            let t = -v0 / (v1 - v0);
            zero = p0 + (p1 - p0) * t;
        }
    }
    zero as f64
}

/// Глубина перекрытия тел `a` и `b` по полям (метры).
///
/// Вдоль отрезка между центрами берутся пробы обоих полей, и в каждой точке
/// считается `min(dA, dB)` — насколько точка ушла ВНУТРЬ каждого из тел.
/// Максимум по отрезку — глубина взаимного проникновения; ноль, если тела не
/// касаются. Для двух поверхностей, сжатых на δ, это δ/2 (точка в центре
/// перекрытия сидит на δ/2 внутри обоих), для касания — 0.
///
/// Почему `min`, а не сумма `fA+fB`: сумма верна только у самих поверхностей, а
/// на отрезке между центрами она проходит через толщу тел и меряет их толщину
/// (у двух стоящих осколков так получалось 2.8 см «перекрытия»). `min` от
/// толщины не зависит — он ограничен тем, насколько точка глубоко в меньшем из
/// двух тел.
///
/// Почему выборка по отрезку, а не по узлам сетки: `NodeField::val` квантован
/// шагом узла, и узельная мера видит перекрытие как «ноль или одна-две
/// ячейки»: 3 см при шаге 2.3–7 см она не видит вообще. Выборка трилинейная и
/// непрерывная.
///
/// Вне блока поля `sample` прижимается к крайнему узлу (часто внутреннему, <0)
/// и «находит» перекрытие там, где поля нет, — такие пробы пропускаются.
fn penetration(w: &Live, a: usize, b: usize) -> f32 {
    let (ba, bb) = (&w.bodies[a], &w.bodies[b]);
    let (Some(fa), Some(fb)) = (ba.sdf.as_ref(), bb.sdf.as_ref()) else {
        return 0.0;
    };
    let field_at =
        |body: &voxelforge_world::live::LiveBody, f: &voxelforge_world::field::NodeField, p: [f64; 3]| -> Option<f32> {
            let rel = [p[0] - body.pos[0], p[1] - body.pos[1], p[2] - body.pos[2]];
            let q = rot_inv(body.quat, rel);
            let node = [
                (q[0] as f32 - body.sdf_shift[0]) / f.step,
                (q[1] as f32 - body.sdf_shift[1]) / f.step,
                (q[2] as f32 - body.sdf_shift[2]) / f.step,
            ];
            if (0..3).any(|k| {
                node[k] < f.lo[k] as f32 - 0.5
                    || node[k] > (f.lo[k] + f.dims[k] as i32 - 1) as f32 + 0.5
            }) {
                return None;
            }
            Some(f.sample(node) * f.step)
        };
    let n = 400;
    let mut worst = 0.0f32;
    for k in 0..=n {
        let t = k as f64 / n as f64;
        let p = [
            ba.pos[0] + (bb.pos[0] - ba.pos[0]) * t,
            ba.pos[1] + (bb.pos[1] - ba.pos[1]) * t,
            ba.pos[2] + (bb.pos[2] - ba.pos[2]) * t,
        ];
        let (Some(fa_v), Some(fb_v)) = (field_at(ba, fa, p), field_at(bb, fb, p)) else {
            continue;
        };
        let d = (-fa_v).max(0.0).min((-fb_v).max(0.0));
        worst = worst.max(d);
    }
    worst
}

/// Наибольшее перекрытие по полям среди живых пар тел: (метры, тело A, тело B).
///
/// Позы в GPU-пути живут на устройстве и в такте обратно не читаются, поэтому
/// перед мерой они подтягиваются с устройства: иначе меряются позы на момент
/// рождения тела (сразу после раскола они не пересекаются), и гейт слеп.
fn field_pen(w: &mut Live) -> (f32, usize, usize) {
    w.gpu.wait_idle();
    w.refresh_poses();
    let alive: Vec<usize> = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
        .collect();
    let (mut best, mut ba, mut bb) = (0.0f32, usize::MAX, usize::MAX);
    for (k, &a) in alive.iter().enumerate() {
        for &b in alive.iter().skip(k + 1) {
            let v = penetration(w, a, b);
            if v > best {
                best = v;
                ba = a;
                bb = b;
            }
        }
    }
    (best, ba, bb)
}

#[test]
fn first_shot_breaks_the_whole_plate() {
    let Some(mut w) = world("first_shot_breaks_the_whole_plate") else {
        return;
    };
    assert_eq!(w.alive_count(), 1, "в начале должен быть один цельный объект");
    let plate = w.bodies[0].tets.len();
    assert!(plate > 500, "плита — один кусок, а не набор осколков");

    let p = w.bodies[0].pos;
    assert!(w.shoot([p[0] - 4.0, p[1], p[2]], [1.0, 0.0, 0.0], 26.0));
    for _ in 0..90 {
        w.step(1.0 / 60.0, 4, 10);
    }
    assert!(w.cracks >= 1, "удар не расколол плиту");
    assert!(w.alive_count() >= 3, "осколков слишком мало: {}", w.alive_count());
    assert!(w.shards_made >= 2);
    // осколки должны быть мельче исходной плиты.
    //
    // Порог — ДОЛЯ плиты, а не абсолютное число тетов: прежний «< 500» писался
    // под плиту в 2424 тета и раскол ДО SDF-контактов, на текущей ревизии он
    // заведомо невыполним. Замер (`examples/probe_shard_sizes.rs`, тот же
    // выстрел, 90 кадров, lavapipe): плита 6144 тета, 12 прогонов release +
    // 1 debug дали ровно одно и то же — [4285, 1059, 501, 218, 81]. Сценарий
    // детерминирован (фиксированная затравка, один удар), разброса нет:
    // p95 = медиана = max = 4285 = 69.7% плиты. Берём 75% плиты: это на 7.5%
    // выше замера — запас под отличие float на другом драйвере/GPU, а не под
    // шум прогонов. Если плита или раскол изменятся — перезамерить пробой.
    let biggest = w
        .bodies
        .iter()
        .filter(|b| b.alive)
        .map(|b| b.tets.len())
        .max()
        .unwrap_or(0);
    assert!(
        biggest * 4 < plate * 3,
        "после удара остался кусок размером с плиту: {biggest} из {plate} тетов (порог 75%)"
    );
}

#[test]
fn second_shot_breaks_a_shard_again() {
    let Some(mut w) = world("second_shot_breaks_a_shard_again") else {
        return;
    };
    let p0 = w.bodies[0].pos;
    assert!(w.shoot([p0[0] - 4.0, p0[1], p0[2]], [1.0, 0.0, 0.0], 26.0));
    for _ in 0..80 {
        w.step(1.0 / 60.0, 4, 10);
    }
    let first = w.cracks;
    assert!(first >= 1, "первый удар не сработал");

    // целимся в самый крупный живой осколок
    let target = w
        .bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b.alive && b.kind != Kind::Bullet && b.tets.len() > 20)
        .max_by_key(|(_, b)| b.tets.len())
        .map(|(i, _)| i)
        .expect("нет живых осколков");
    let p = w.bodies[target].pos;
    let from: [f64; 3] = [p[0] - 3.0, p[1] + 0.4, p[2]];
    let d: [f64; 3] = [3.0, -0.4, 0.0];
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    assert!(w.shoot(from, [d[0] / l, d[1] / l, d[2] / l], 30.0));

    for _ in 0..120 {
        w.step(1.0 / 60.0, 4, 10);
    }
    assert!(
        w.cracks > first,
        "второй удар не дал новой трещины: трещин {} → {}",
        first,
        w.cracks
    );
    assert!(w.shards_made > 2);
}

#[test]
fn fast_bullet_does_not_pass_through() {
    let Some(mut w) = world("fast_bullet_does_not_pass_through") else {
        return;
    };
    let p = w.bodies[0].pos;
    // 40 м/с: за кадр снаряд пролетает 0.67 м — больше ячейки, но кадр
    // дробится, поэтому контакт обязан найтись
    assert!(w.shoot([p[0] - 4.0, p[1], p[2]], [1.0, 0.0, 0.0], 40.0));
    for _ in 0..90 {
        w.step(1.0 / 60.0, 4, 10);
    }
    assert!(w.cracks >= 1, "быстрый снаряд прошёл сквозь плиту");
}

/// ОДИН подшаг на такт (живой `substeps=1`), снаряд 60 м/с в плиту.
///
/// Регрессия, найденная на сцене `fast` (`probe_pen_scenes`): при
/// `substeps=1` тело 60 м/с проходило сквозь плиту, тогда как 26/120/240 —
/// нет. Причина была не в точности решателя, а в CCD: нормаль из поля бралась
/// со ЗНАКОМ навстречу (вне блока поля `lo - n` даёт направление В блок), а
/// «санитарная» подмена на линию центров косила её на atan(dy/|c2c|) — при
/// 1 м до цели это 7°, и импульс гасил лишь 78 % скорости. Остаток 13 м/с
/// уносил тело внутрь плиты. Тест держит и то, и другое: пролёта нет, а
/// перекрытие по полям ≤ 5 см.
#[test]
fn one_substep_fast_bullet_does_not_pass_through() {
    let Some(mut w) = world("one_substep_fast_bullet_does_not_pass_through") else {
        return;
    };
    w.set_fracture(false);
    let dt = 1.0f32 / 20.0;
    for _ in 0..6 {
        w.step(dt, 1, 18);
    }
    let p = w.bodies[0].pos;
    let plate_x = p[0];
    assert!(w.shoot([p[0] - 4.0, p[1] + 0.15, p[2]], [1.0, 0.0, 0.0], 60.0));
    let bullet = (0..w.bodies.len())
        .filter(|&i| w.bodies[i].alive && w.bodies[i].sdf.is_some())
        .next_back()
        .expect("снаряд не попал в мир");
    let mut worst = 0.0f32;
    for _ in 0..8 {
        w.step(dt, 1, 18);
        // пролёт: снаряд ушёл за плиту на метр — так его видит проба `fast`
        assert!(
            w.bodies[bullet].pos[0] <= plate_x + 1.0,
            "снаряд 60 м/с прошёл сквозь плиту при substeps=1: x = {:+.3}",
            w.bodies[bullet].pos[0]
        );
        worst = worst.max(penetration(&w, 0, bullet));
    }
    assert!(
        worst <= 0.05,
        "перекрытие снаряда с плитой {worst:.4} м > 5 см при substeps=1"
    );
}

#[test]
fn fragments_settle_without_jitter() {
    let Some(mut w) = world("fragments_settle_without_jitter") else {
        return;
    };
    let p = w.bodies[0].pos;
    assert!(w.shoot([p[0] - 4.0, p[1], p[2]], [1.0, 0.0, 0.0], 26.0));
    for _ in 0..60 {
        w.step(1.0 / 60.0, 4, 10);
    }
    assert!(w.cracks >= 1, "удар не расколол плиту");
    // Сон по смещению за окно 0.5 с: последний осколок встаёт к ~600 кадру.
    for _ in 0..600 {
        w.step(1.0 / 60.0, 4, 10);
    }
    assert!(
        w.max_speed() < 0.02,
        "осколки дрожат: скорость {:.3} м/с",
        w.max_speed()
    );
    let (pen, pa, pb) = field_pen(&mut w);
    if pa != usize::MAX {
        let (ba, bb) = (&w.bodies[pa], &w.bodies[pb]);
        let d = [
            ba.pos[0] - bb.pos[0],
            ba.pos[1] - bb.pos[1],
            ba.pos[2] - bb.pos[2],
        ];
        println!(
            "  пара {pa}/{pb}: шаги полей {:?}/{:?} · тетов {}/{} · центры {:.3} м · v {:.4}/{:.4}",
            ba.sdf.as_ref().map(|f| f.step),
            bb.sdf.as_ref().map(|f| f.step),
            ba.tets.len(),
            bb.tets.len(),
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt(),
            (ba.vel[0].powi(2) + ba.vel[1].powi(2) + ba.vel[2].powi(2)).sqrt(),
            (bb.vel[0].powi(2) + bb.vel[1].powi(2) + bb.vel[2].powi(2)).sqrt(),
        );
    }
    println!(
        "покой: перекрытие по ПОЛЯМ {pen:.4} м (тела {pa}/{pb}); \
         тет-оболочки (max_pen) {:.4} м — на SDF-пути это разные поверхности; \
         vmax {:.4} м/с",
        w.max_pen(),
        w.max_speed()
    );
    // Порог 0.01 м — ВДВОЕ строже прежних 0.03, которые писались под тет-путь.
    // Замеры на SDF-пути (5 прогонов): 0.0000 м, то есть запас больше 10×; мера
    // линейна по перекрытию и на искусственном сжатии в 3 см даёт 0.0150 м
    // (`field_penetration_measure_catches_a_3cm_squish`), поэтому порог ниже
    // 0.01 ставить нельзя — начнёт срабатывать на само касание. Поднимать до
    // 0.08 тоже нельзя: тогда тест перестаёт ловить реальное перекрытие и
    // меряет дискретизацию поля.
    assert!(pen < 0.01, "поля тел проросли: {pen:.4} м (тела {pa}/{pb})");
}

/// Чувствительность меры проникновения: два тела, сжатых на 3 см, ОБЯЗАНЫ
/// провалить гейт `pen < 0.01` из `fragments_settle_without_jitter`.
///
/// Пара синтетическая и потому детерминированная (раскол Voronoi на lavapipe
/// от прогона к прогону даёт разную геометрию): два шара r = 0.14 висят в
/// воздухе, у первой пары перекрытие ровно 3 см, у второй — зазор 3 см
/// (контроль: мера не должна видеть там перекрытия).
///
/// Шары, а не кубы: поле шара аналитическое, его ноль лежит на поверхности, а
/// у коробки поле печётся по занятости узлов и ноль уходит на полшага наружу —
/// тогда 3 см перекрытия ОБОЛОЧЕК дают ноль перекрытия ПОЛЕЙ, и контроль
/// мерил бы не то.
#[test]
fn field_penetration_measure_catches_a_3cm_squish() {
    let Some(mut w) = world("field_penetration_measure_catches_a_3cm_squish") else {
        return;
    };
    let ball = voxelforge_world::tet::TetBody::ball([0.0, 0.0, 0.0], 0.20, 0);
    let local = ball.local_tets();
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for t in &local {
        for v in t {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    // Габарит ФАКТИЧЕСКОЙ оболочки шара, а не 2r: у шара из тетов он меньше.
    let size = (hi[0] - lo[0]) as f64;
    println!("шар r 0.20: оболочка тетов {size:.4} м по X");
    let spawn = |w: &mut Live, x: f64, y: f64| {
        w.spawn_tet(&ball, [x, y, 0.0], [0.0; 3], Kind::Target)
            .expect("не нашлось слота под шар")
    };
    // Пары ставим по НУЛЮ ПОЛЯ (это поверхность, о которой спрашивает физика),
    // а не по оболочке тетов: между ними полшага сетки.
    let a = spawn(&mut w, -0.5, 1.0);
    let zero = field_half_width(&w, a);
    println!("  ноль поля шара по X: {zero:.4} м от центра");
    // Пара 1: поля перекрыты на 3 см. Пара 2 (выше): зазор 3 см — контроль.
    let b = spawn(&mut w, -0.5 + 2.0 * zero - 0.03, 1.0);
    let c = spawn(&mut w, -0.5, 6.0);
    let d = spawn(&mut w, -0.5 + 2.0 * zero + 0.03, 6.0);
    assert!(
        w.bodies[a].sdf.is_some() && w.bodies[b].sdf.is_some(),
        "у синтетических шаров нет поля — мерить нечего"
    );

    let pressed = penetration(&w, a, b);
    let apart = penetration(&w, c, d);
    println!("шары r 0.20: перекрытие 3 см → {pressed:.4} м; зазор 3 см → {apart:.4} м");
    assert!(
        pressed >= 0.01,
        "мера не увидела перекрытия 3 см: {pressed:.4} м"
    );
    assert!(
        apart < 0.005,
        "мера видит перекрытие там, где между шарами 3 см зазора: {apart:.4} м"
    );
    // И ровно тот же гейт, что в `fragments_settle_without_jitter`, обязан НЕ
    // пройти — иначе тест проникновения слеп.
    let gate_ok = pressed < 0.01;
    assert!(
        !gate_ok,
        "гейт `pen < 0.01` пропустил перекрытие 3 см ({pressed:.4} м) — мера слепа"
    );
}
