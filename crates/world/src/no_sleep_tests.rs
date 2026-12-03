//! Такт идёт безусловно: сон тел не имеет права отменять шаг физики.
//!
//! Три симптома владельца, один корень (references/sleep-and-tick-gating.md):
//! старт без физики до первого выстрела, «пролаг» на уснувшем мире (выстрел
//! не применяется, следующий выстрел выносит оба снаряда разом) и подтормаживание
//! первого выстрела. Гейт стоял в цикле окна: `if awake { live.step(..) }`,
//! где `awake` — флаг, который обновляет САМ такт (статистика прошлого такта).
//! Уснули все → `awake == false` → шагов нет → статистика не обновится никогда,
//! а спавн снаряда живёт только на хосте до первого же следующего выстрела.
//!
//! Что здесь проверяется:
//! 1. выстрел по УСНУВШЕМУ миру двигает снаряд уже в СЛЕДУЮЩЕМ такте
//!    (задержка ≤ 1 такт, позы читаются с устройства — `read_bodies`);
//! 2. два выстрела подряд без шага между ними дают ДВА летящих снаряда,
//!    а не «один, потом пачка»;
//! 3. в цикле окна больше нет ветки, которая решает «шагать ли» по сну
//!    (механический страж: он бы упал на прежнем `if awake {`);
//! 4. прогрев стартовой сцены не оставляет ни тел, ни счётчиков, но мир после
//!    него живой.
//!
//! Требуется устройство Vulkan и SPIR-V (`VF_SHADERS`): воротами служит
//! `nix develop .#headless --command bash -c "VF_SHADERS=$SPV cargo test --lib"`.

use crate::live::{Kind, Live, DEFAULT_ITERATIONS, DEFAULT_SUBSTEPS};
use crate::sim::find_shaders;

const DT: f32 = 1.0 / 20.0;

fn world() -> Live {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    Live::new(&sh)
}

/// Шаг без окна: марчер живёт в кадровой очереди, поэтому тест обязан
/// исполнить проходы, которые в жизни забирает кадр. Позы после этого
/// читаются с устройства (`wait_idle` + `read_bodies`).
fn tick(w: &mut Live) {
    w.step(DT, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        w.gpu.run_mesh_pass_sync(steps);
    }
}

/// Сколько живых тел СПИТ по флагу устройства (`misc.y`). Единственная честная
/// проверка «мир уснул»: `last_awake` — статистика ПРОШЛОГО такта, поэтому
/// сразу после спавна она показывает ноль, хотя тела ещё бодрствуют.
fn asleep_on_device(w: &mut Live) -> (usize, usize) {
    w.gpu.wait_idle();
    let b = w.gpu.read_bodies();
    let mut asleep = 0usize;
    let mut alive = 0usize;
    for (i, body) in w.bodies.iter().enumerate() {
        if !body.alive {
            continue;
        }
        alive += 1;
        if b.get(i).map(|g| g.misc[1] > 0.5).unwrap_or(false) {
            asleep += 1;
        }
    }
    (asleep, alive)
}

/// Догнать мир до «спят ВСЕ» — по флагу устройства, с подтверждением на трёх
/// соседних тактах (статистика опаздывает на такт). Возвращает число тактов;
/// паника, если за лимит никто не уснул — тест про сон без сна бессмысленнен.
fn sleep_the_world(w: &mut Live, limit: u32) -> u32 {
    let mut quiet = 0u32;
    for t in 0..limit {
        tick(w);
        let (asleep, alive) = asleep_on_device(w);
        if alive > 0 && asleep == alive && !w.awake() {
            quiet += 1;
            if quiet >= 3 {
                return t + 1;
            }
        } else {
            quiet = 0;
        }
    }
    let (asleep, alive) = asleep_on_device(w);
    panic!(
        "мир не уснул за {limit} тактов (спят {asleep}/{alive}, бодрествующих по статистике {}, |v|max {:.3}): сон — часть проверки",
        w.last_awake,
        w.last_vmax
    );
}

/// Все живые тела спят ПО ФЛАГУ УСТРОЙСТВА — предпосылка тестов про «пролаг».
fn assert_all_asleep(w: &mut Live, ctx: &str) {
    let (asleep, alive) = asleep_on_device(w);
    assert_eq!(asleep, alive, "{ctx}: спят {asleep} из {alive}");
    assert!(alive > 0, "{ctx}: в мире нет тел — проверять сон не на чем");
}


/// Поза слота с УСТРОЙСТВА, а не из CPU-зеркала: зеркало обновляется по
/// событиям, и мерить им задержку такта — значит мерить зеркало.
fn device_pos(w: &mut Live, slot: usize) -> [f32; 3] {
    w.gpu.wait_idle();
    let b = w.gpu.read_bodies();
    let g = b.get(slot).expect("слот не влез в снимок устройств");
    [g.pos_r[0], g.pos_r[1], g.pos_r[2]]
}

/// Выстрел по УСНУВШЕМУ миру: снаряд обязан сдвинуться уже в следующем такте.
///
/// До правки этот тест падал на первой же проверке: гейт в цикле окна не
/// вызывал `step` вовсе, и поза снаряда оставалась стартовой столько тактов,
/// сколько не случится следующего выстрела.
#[test]
fn shot_moves_the_bullet_in_the_very_next_tick_while_everyone_sleeps() {
    let mut w = world();
    let slept = sleep_the_world(&mut w, 400);
    assert_all_asleep(&mut w, &format!("после {slept} тактов мир обязан спать"));

    // Снаряд летит по свободному коридору: до плиты ~3.4 м, за такт он
    // проходит 1.3 м, так что контакт в этом такте исключён.
    let from = [0.0f64, 1.5, 4.0];
    let speed = 26.0f64;
    assert!(w.shoot(from, [0.0, 0.0, -1.0], speed), "выстрел не создал шар");
    let slot = *w.bullets.back().expect("шар не попал в пул снарядов");
    let spawn = device_pos(&mut w, slot);

    tick(&mut w);

    let after = device_pos(&mut w, slot);
    let moved = (after[2] - spawn[2]).abs();
    let one_tick = speed as f32 * DT; // 1.3 м
    assert!(
        moved >= one_tick * 0.9,
        "мигнул на {:.3} м за такт, ожидалось ≥ {:.3} м (задержка > 1 такта): \
         снаряд спавнится на хосте, а такт мир не делает",
        moved,
        one_tick * 0.9
    );
}

/// Два выстрела подряд (без шага между) — ДВА снаряда, и ОБА летят уже в
/// первом же такте. Прежний мир отвечал «один, потом пачка»: событие состава
/// копилось на хосте и.applyлось разом на следующем выстреле.
#[test]
fn two_shots_without_a_step_between_give_two_flying_bullets() {
    let mut w = world();
    let slept = sleep_the_world(&mut w, 400);
    assert_all_asleep(&mut w, &format!("после {slept} тактов мир обязан спать"));

    let speed = 26.0f64;
    let a_from = [0.0f64, 1.5, 4.0];
    let b_from = [0.0f64, 1.5, 6.0];
    assert!(w.shoot(a_from, [0.0, 0.0, -1.0], speed), "первый выстрел отклонён");
    let slot_a = *w.bullets.back().expect("первый шар не в пуле");
    assert!(w.shoot(b_from, [0.0, 0.0, -1.0], speed), "второй выстрел отклонён");
    let slot_b = *w.bullets.back().expect("второй шар не в пуле");
    assert_ne!(slot_a, slot_b, "оба выстрела заняли один слот");

    let both: Vec<usize> = w
        .bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b.alive && b.kind == Kind::Bullet)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(both.len(), 2, "без шага между выстрелами в мире должно быть два шара");
    let spawn_a = device_pos(&mut w, slot_a);
    let spawn_b = device_pos(&mut w, slot_b);

    tick(&mut w);

    let alive: Vec<usize> = w
        .bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b.alive && b.kind == Kind::Bullet)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(alive.len(), 2, "после такта живых снарядов должно остаться два");
    let one_tick = speed as f32 * DT;
    for (slot, spawn, name) in [(slot_a, spawn_a, "первый"), (slot_b, spawn_b, "второй")] {
        let p = device_pos(&mut w, slot);
        let moved = (p[2] - spawn[2]).abs();
        assert!(
            moved >= one_tick * 0.9,
            "{name} снаряд в слоте {slot} проехал {moved:.3} м за такт (ожидалось ≥ {:.3} м) — \
             выстрел применён не в этом такте",
            one_tick * 0.9
        );
    }
    assert_eq!(w.shots, 2, "счётчик выстрелов разошёлся с числом снарядов");
}

/// Страж: в цикле окна нет ветки, которая решает «шагать ли миром» по сну.
///
/// Гейт жил в бинаре, поэтому тест на `Live` его бы не поймал — проверяем
/// исходник потока такта напрямую. Проверка снимает комментарии, чтобы
/// словесное упоминание прежнего гейта не считалось за код.
#[test]
fn the_tick_loop_no_longer_asks_whether_the_world_is_awake() {
    let src = strip_comments(include_str!("bin/voxelforge_live.rs"));
    for forbidden in [".awake()", "if awake", "if !awake"] {
        assert!(
            !src.contains(forbidden),
            "в цикле окна снова появился гейт по сну («{forbidden}»): такт обязан \
             идти безусловно, `awake()` — только оверлей и статистика"
        );
    }
    assert!(src.contains("live.step("), "поток такта обязан вызывать live.step");
    assert!(src.contains("live.warmup("), "стартовая сцена обязана прогреваться до первого кадра");
}

/// Наивный, но достаточный съём комментариев (/* */ и //) из исходника.
fn strip_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            match src[i + 2..].find("*/") {
                Some(k) => i = i + 2 + k + 2,
                None => break,
            }
        } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            match src[i..].find('\n') {
                Some(k) => i += k,
                None => break,
            }
        } else {
            // один символ за раз — исходник ASCII, но границы UTF-8 не ломаем
            let ch_len = 1.max(utf8_len(b[i]));
            out.push_str(&src[i..(i + ch_len).min(src.len())]);
            i += ch_len;
        }
    }
    out
}

fn utf8_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first >> 5 == 0b110 {
        2
    } else if first >> 4 == 0b1110 {
        3
    } else if first >> 3 == 0b11110 {
        4
    } else {
        1
    }
}

/// Прогрев стартовой сцены: готовит первый выстрел, но сам мир не меняет.
/// Тело-невидимка обязан исчезнуть, счётчики — остаться нулевыми, а мир —
/// считаться живым (иначе «прогрел и усыпил» хуже, чем не греть).
#[test]
fn warmup_leaves_no_bodies_no_counters_and_a_live_world() {
    let mut w = world();
    let (alive0, shots0, created0, bullets0) = (w.alive_count(), w.shots, w.created, w.bullets.len());
    w.warmup(DT, DEFAULT_SUBSTEPS, DEFAULT_ITERATIONS);
    assert_eq!(w.alive_count(), alive0, "прогрев оставил тело в мире");
    assert_eq!(w.shots, shots0, "прогрев оставил выстрел в счётчике");
    assert_eq!(w.created, created0, "прогрев сдвинул счётчик созданных тел");
    assert_eq!(w.bullets.len(), bullets0, "прогрев оставил снаряд в пуле");
    assert_eq!(w.despawned(), 0, "прогрев оставил след в счётчиках деспавна");
    assert!(w.awake(), "после прогрева мир обязан быть живым, а не «посчитан и забыт»");
}

/// ПУСТОЙ ТАКТ: тяжёлые стадии (пары, контакты, солвер, депенетрация, CCD)
/// в такте не отправляются — но сам такт идёт, и мир от этого не «застывает»:
/// сон держится, позы не дрейфуют, ложных пробуждений нет (`last_tick_idle`
/// — проверяемый факт, а не обещание). Выстрел — событие состава: его такт
/// полон, и задержка снаряда от пустых тактов не растёт.
#[test]
fn idle_tick_skips_heavy_stages_but_the_world_lives() {
    let mut w = world();
    sleep_the_world(&mut w, 400);
    for _ in 0..3 {
        tick(&mut w);
    }
    assert!(w.last_tick_idle, "пустой такт после сна мира обязан помечаться пустым");
    assert_all_asleep(&mut w, "пустой такт не будит никого");

    let slots: Vec<usize> = (0..w.bodies.len()).filter(|&i| w.bodies[i].alive).collect();
    let before: Vec<[f32; 3]> = slots.iter().map(|&s| device_pos(&mut w, s)).collect();
    for _ in 0..5 {
        tick(&mut w);
        assert!(w.last_tick_idle, "мир пуст — такт остаётся пустым (ложного пробуждения нет)");
    }
    assert_all_asleep(&mut w, "после пяти пустых тактов");
    for (s, p0) in slots.iter().zip(&before) {
        let p1 = device_pos(&mut w, *s);
        let d = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
        assert!(d < 1e-4, "слот {s} сдвинулся в простое на {d:.2e}: пустой такт двигает тела");
    }

    // Выстрел по спящему миру — событие: такт полон, сон не отодвигается.
    assert!(w.shoot([0.0f64, 1.5, 4.0], [0.0, 0.0, -1.0], 26.0), "выстрел не принят");
    tick(&mut w);
    assert!(!w.last_tick_idle, "такт с событием обязан быть полным");
}

/// Сон будится СОБСТВЕННЫМ условием, а не только событием: спящему телю
/// убрали опору — оно падает БЕЗ выстрела. Пробуждение по опоре живёт в
/// `sleep.comp`: в пустых тактах контактные стадии не отправляются, и
/// пробуждение по контакту там мертво — без этого скана мир «застыл» бы с
/// висящим телом. Финал проверяет отсутствие цикла пробуждений: улёгшись,
/// мир снова пустеет.
#[test]
fn sleeping_body_without_support_falls_without_a_shot() {
    use crate::tet::TetBody;
    let mut w = world();
    // Пара шаров в стороне от плиты: A на полу, B на A (1 мм над касанием —
    // долетит и уляжется до сна).
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let a = w
        .spawn_tet(&ball, [-5.0, 0.141, -5.0], [0.0; 3], Kind::Target)
        .expect("слот A");
    let b = w
        .spawn_tet(&ball, [-5.0, 0.421, -5.0], [0.0; 3], Kind::Target)
        .expect("слот B");
    let slept = sleep_the_world(&mut w, 600);
    let y0 = device_pos(&mut w, b)[1];
    assert!(y0 > 0.35, "B стоял на A (мир уснул за {slept} тактов), а y = {y0}");

    // Опору убрали. Ни одного выстрела — падать обязана пустота под телом.
    assert!(w.despawn_manual(a), "A не убрался");
    for _ in 0..40 {
        tick(&mut w);
    }
    assert_eq!(w.shots, 0, "выстрелов не было вовсе");
    let y1 = device_pos(&mut w, b)[1];
    assert!(y1 < y0 - 0.15, "B потерял опору и остался висеть: {y0} -> {y1}");

    // Улёгся на пол — мир снова пустеет (пробуждение по опоре не будит
    // ложно тех, кто лежит: иначе здесь был бы вечный цикл «сон→пробуждение»).
    sleep_the_world(&mut w, 600);
    tick(&mut w);
    assert!(w.last_tick_idle, "после падения и покоя мир обязан снова пустеть");
}
