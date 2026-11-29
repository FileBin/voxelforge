//! Регресс на «живое тело есть, а меша нет» и на обратную сторону того же
//! бага — «мёртвый слот рисует меш прежнего жильца».
//!
//! Что проверяется ЧИСЛОМ, а не на глаз: `indexCount` из indirect-команд обоих
//! банков (`GpuSim::mesh_index_counts_dbg`) против `bodies[slot].alive`. Именно
//! эти команды читает кадр (`vkCmdDrawIndexedIndirect`), поэтому слот с нулём —
//! это тело, которого на экране нет, а мёртвый слот с ненулём — призрак.
//!
//! Все три теста идут РЕАЛЬНЫМ путём окна: `Live::step` сам решает, нужна ли
//! пересборка (`geom_dirty`), и собирает меши в ОБА банка. Ручной
//! `gpu.build_meshes()` здесь не зовётся намеренно — он маскирует ровно тот
//! класс бага, который ловим («событие состава не выставило флаг»).
//!
//! Требуется устройство Vulkan и SPIR-V (`VF_SHADERS`): воротами служит
//! `nix develop .#headless --command bash -c "VF_SHADERS=$SPV cargo test --lib"`.

use crate::live::{Kind, Live};
use crate::sim::find_shaders;
use crate::tet::TetBody;

fn world() -> Live {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);
    /* Первый такт: в конструкторе `geom_dirty = true`, меш плиты обязан
     * собраться. Иначе проверять нечего — и это уже провал. */
    step_and_draw(&mut w);
    w
}

/// ОДИН кадр: такт + исполнение прохода марчинга, который в жизни делает кадр.
///
/// Марчер переехал в кадровую очередь (`docs/plan-mesh-on-frame-queue.md`),
/// поэтому «живое тело без меша» проверяется ровно так же, как это увидит окно:
/// такт выставляет флаг и раскладывает проходы, кадр их исполняет. Ручного
/// `build_meshes()` здесь нет намеренно — он маскирует класс бага «событие
/// состава не выставило флаг».
fn step_and_draw(w: &mut Live) {
    w.step(1.0 / 20.0, 2, 2);
    draw(w);
}

/// Исполнить готовый проход марчинга, как это сделал бы кадр.
fn draw(w: &mut Live) {
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        w.gpu.run_mesh_pass_sync(steps);
    }
}

fn counts(w: &mut Live, bank: usize) -> Vec<u32> {
    w.gpu.mesh_index_counts_dbg(bank)
}

/// Меш есть у КАЖДОГО живого тела и ни у одного мёртвого слота — в обоих
/// банках (кадр чередует их каждый такт, поэтому «в одном есть, в другом нет»
/// это тоже пропажа: половину кадров тела нет).
fn assert_meshes_match_alive(w: &mut Live, ctx: &str) {
    let alive = w.alive_count();
    for bank in 0..2 {
        let c = counts(w, bank);
        for slot in 0..w.bodies.len() {
            let b = &w.bodies[slot];
            if b.alive {
                assert!(
                    slot < c.len() && c[slot] > 0,
                    "{ctx}: банк {bank}, слот {slot} (id {}, {:?}, тетов {}): тело живо, а меша НЕТ",
                    b.id,
                    b.kind,
                    b.tets.len()
                );
            } else {
                assert!(
                    slot >= c.len() || c[slot] == 0,
                    "{ctx}: банк {bank}, мёртвый слот {slot} остался с indirect-командой {} индексов — кадр рисует призрака",
                    c.get(slot).copied().unwrap_or(0)
                );
            }
        }
        let with_mesh = c.iter().filter(|&&n| n > 0).count();
        assert_eq!(
            with_mesh, alive,
            "{ctx}: банк {bank} — живых {alive}, слотов с мешем {with_mesh}"
        );
    }
}

/// ДЕСПАВН — смена состава. До фикса он один её не объявлял: `geom_dirty` не
/// ставился, `indexCount` прежнего жильца (до 69804 индекса) оставался в обоих
/// банках, и кадр продолжал рисовать мёртвое тело. Тест падает на старом коде
/// ровно на строке «мёртвый слот остался с indirect-командой».
#[test]
fn despawn_clears_the_indirect_command_of_its_slot() {
    let mut w = world();
    assert_meshes_match_alive(&mut w, "старт");

    assert!(w.shoot([0.0, 3.0, 0.0], [0.0, -1.0, 0.0], 26.0), "выстрел не создал шар");
    step_and_draw(&mut w);
    let slot = *w.bullets.back().expect("шар не попал в пул снарядов");
    assert!(counts(&mut w, 1)[slot] > 0, "у шара нет меша в том же такте, что и спавн");
    assert_meshes_match_alive(&mut w, "после спавна шара");

    assert!(w.despawn_manual(slot), "деспавн не нашёл живое тело");
    draw(&mut w);
    let c1 = counts(&mut w, 1);
    assert_eq!(
        c1[slot], 0,
        "мёртвый слот {slot} остался с indirect-командой {} индексов",
        c1[slot]
    );
    assert_meshes_match_alive(&mut w, "сразу после деспавна");

    /* И такт: пересборка по флагу обязана закрыть и span[], и меши. */
    step_and_draw(&mut w);
    assert_meshes_match_alive(&mut w, "такт после деспавна");
}

/// Переиспользование слота: LIFO отдаёт спавну ровно освобождённый слот, и меш
/// обязан появиться в том же такте — иначе новый жилец невидим до следующего
/// события состава (а если его не будет — навсегда).
#[test]
fn spawn_into_a_reused_slot_gets_a_mesh_in_the_same_tick() {
    let mut w = world();
    assert!(w.shoot([0.0, 3.0, 0.0], [0.0, -1.0, 0.0], 26.0));
    step_and_draw(&mut w);
    let slot = *w.bullets.back().expect("шар не попал в пул снарядов");
    assert!(w.despawn_manual(slot));
    step_and_draw(&mut w);
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    let s2 = w
        .spawn_tet(&ball, [0.0, 2.0, 0.0], [0.0; 3], Kind::Shard)
        .expect("нет свободного слота под новое тело");
    assert_eq!(s2, slot, "free-list LIFO отдал не освобождённый слот");
    step_and_draw(&mut w);
    for bank in 0..2 {
        assert!(
            counts(&mut w, bank)[s2] > 0,
            "банк {bank}: тело в переиспользованном слоте {s2} без меша"
        );
    }
    assert_meshes_match_alive(&mut w, "после спавна в переиспользованный слот");
}

/// РАСКОЛ: осколки — тоже смена состава, и их меш обязан появиться в том же
/// такте (иначе новорождённый кусок один такт невидим). Проверяются оба банка:
/// кадр читает тот, что опубликован в этом такте.
#[test]
fn shard_split_builds_meshes_in_the_same_tick() {
    let mut w = world();
    assert_meshes_match_alive(&mut w, "старт");
    /* Точка удара — по плите, энергия заведомо выше порога раскола. */
    w.split(0, [0.0, 0.5, 0.0], 4000.0, 8);
    step_and_draw(&mut w);
    assert!(w.alive_count() > 1, "раскол не создал ни одного осколка");
    assert_meshes_match_alive(&mut w, "такт раскола");
}
