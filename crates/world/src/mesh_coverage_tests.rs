//! Регресс на «слот меша есть, а кадр рисует пустоту».
//!
//! Пул мешей разложен по НЕСКОЛЬКИМ буферам (`sim::MESH_BUF_BUDGET`: окно
//! дескриптора не может быть больше `maxStorageBufferRange`). На lavapipe и
//! RADV это 42 слота в буфере, а ёмкость по умолчанию — 64: ВТОРОЙ буфер
//! существует с самого старта.
//!
//! Кадр привязывает буфер тела С НУЛЯ, а `firstIndex` indirect-команды
//! локальный, поэтому и вершины, и индексы обязаны нумероваться внутри ЭТОГО
//! буфера. Марчер писал индексы номером слота ВО ВСЁМ пуле: для второго буфера
//! запись уходила за связанный диапазон (драйвер её отбрасывает), в индексном
//! буфере оставались нули, и `vkCmdDrawIndexedIndirect` рисовал вырожденные
//! треугольники — при `indexCount > 0`. Числа до/после — `probe_split_mesh`
//! (`ИНДЕКСЫ МИМО`).
//!
//! Проверяется РЕАЛЬНЫМ путём кадра: такт → `take_mesh_pass` →
//! `run_mesh_pass_sync`, как в `mesh_rebuild_tests`.

use crate::live::{Kind, Live};
use crate::sim::find_shaders;
use crate::tet::TetBody;

fn world_with_bodies(n: usize) -> Live {
    /* Индексный буфер по умолчанию device-local; сверка индексов на CPU
     * возможна только в отладочном режиме (он же делает пул мешей
     * host-visible). Флаг читается при создании устройства. */
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut w = Live::new(&sh);
    let ball = TetBody::ball([0.0, 0.0, 0.0], 0.14, 0);
    for k in 0..n {
        let pos = [(k % 8) as f64 * 0.45 - 1.8, 1.0 + (k / 8) as f64 * 0.5, 0.0];
        let _ = w.spawn_tet(&ball, pos, [0.0; 3], Kind::Target);
    }
    w.step(1.0 / 20.0, 2, 2);
    if let Some((_gen, steps)) = w.take_mesh_pass() {
        w.gpu.run_mesh_pass_sync(steps);
    }
    w
}

/// Слот из ЛЮБОГО буфера пула обязан ссылаться индексами на СВОЙ слот этого
/// буфера: иначе кадр читает чужие (или нулевые) вершины, и тела на экране нет
/// при `indexCount > 0`.
#[test]
fn mesh_indices_address_the_slots_own_window() {
    let spb = {
        /* Число слотов в буфере знает устройство — узнаём на пустом мире. */
        let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
        Live::new(&sh).gpu.mesh_slots_per_buf() as usize
    };
    /* Заведомо больше одного буфера: последние слоты лежат во втором. */
    let mut w = world_with_bodies(spb + 8);
    let cap = w.gpu.capacity();
    let nbuf = w.gpu.mesh_pool_buffers();
    assert!(
        nbuf >= 2 && cap > spb,
        "пул мешей не разложен: слотов в буфере {spb}, ёмкость {cap}, буферов {nbuf}"
    );

    let counts = w.gpu.mesh_index_counts_dbg(0);
    let mut checked = 0usize;
    let mut bad = Vec::new();
    for slot in 0..w.bodies.len() {
        if !w.bodies[slot].alive {
            continue;
        }
        let cnt = counts.get(slot).copied().unwrap_or(0);
        if cnt == 0 {
            bad.push(format!("слот {slot}: меша нет (0 индексов)"));
            continue;
        }
        /* Первый треугольник слота — любой из его вершин, но ОБЯЗАТЕЛЬНО
         * внутри окна своего слота этого буфера. */
        let local = slot % spb;
        let lo = (local * crate::sim::MAX_MESH_VERTS) as u32;
        let hi = lo + crate::sim::MAX_MESH_VERTS as u32;
        match w.gpu.mesh_index_at_dbg(slot, 0) {
            None => bad.push(format!("слот {slot}: индекс не читается (нужен VF_MESH_DEBUG=1)")),
            Some(v) => {
                if v < lo || v >= hi {
                    bad.push(format!(
                        "слот {slot} (буфер {}) — первый индекс {v} ВНЕ окна [{lo}, {hi}): \
                         кадр нарисует чужую или нулевую вершину",
                        slot / spb
                    ));
                }
            }
        }
        checked += 1;
    }
    assert!(checked > spb, "проверено слотов {checked} — до второго буфера не дошло");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
