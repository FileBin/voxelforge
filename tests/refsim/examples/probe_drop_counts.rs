//! Нагрузочная проверка счётчиков переполнения: 60 / 150 / 300 тел.
//!
//! Задача пробы — не «красиво», а честно: на каждой сцене показать
//!   запрошено / влезло / дропнуто (буфер) / дропнуто (диспатч)
//! для трёх списков с ёмкостью: пары тетов, записи «тет × ячейка», пары
//! частей SDF. Если дропы нулевые — так и пишем (иначе числа врём).
//!
//!   VF_SHADERS=$(nix build .#spirv --print-out-paths --no-link) \
//!     nix develop --command bash -c "cargo run --release --example probe_drop_counts"
//!
//! VF_DROPS_SIZES=60,150,300 — размеры сцен, VF_DROPS_TICKS=8 — тактов на
//! сцену после набивки. Тет-путь включается здесь же (VF_PAIRS=gpu): без него
//! раскладка по ячейкам не строится и первые два списка пустые.
use voxelforge_world::live::{Kind, Live, MAX_BODIES, MIN_TETS};
use voxelforge_world::sim::{find_shaders, DropCounts, MAX_CELL_TETS, MAX_PAIRS, MAX_SDF_PAIRS};

/// Дробить самое крупное тело, пока в мире не станет `target` тел.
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
            break; // не делится дальше
        }
        /* пара тактов, чтобы осколки разъехались: иначе все тела лежат в одной
         * точке, и это уже не «много тел», а одна куча-патология */
        if guard % 4 == 0 {
            w.step(1.0 / 20.0, 10, 18);
        }
    }
}

fn main() {
    /* Тет-путь в этой пробе обязателен: списки «пары тетов» и «тет × ячейка»
     * строит только он (по умолчанию контакты идут по SDF и пары тетов не
     * нужны вовсе). Вызов — до создания мира: `Live::new` читает флаг. */
    unsafe { std::env::set_var("VF_PAIRS", "gpu") };
    let sizes: Vec<usize> = std::env::var("VF_DROPS_SIZES")
        .unwrap_or_else(|_| "60,150,300".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let ticks: u32 = std::env::var("VF_DROPS_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);

    let shaders = find_shaders(None).expect("нет SPIR-V: соберите shaders/spv-out");
    println!(
        "[drops] потолки: пары тетов {MAX_PAIRS} · тет×ячейка {MAX_CELL_TETS} · пары частей {MAX_SDF_PAIRS} (ёмкость тел {MAX_BODIES})"
    );
    println!("[drops] сцены {sizes:?}, тактов после набивки {ticks}");

    let mut rows: Vec<(usize, usize, usize, DropCounts, f32)> = Vec::new();
    for &target in &sizes {
        let mut w = Live::new(&shaders);
        fill(&mut w, target);
        let alive = w.alive_count();
        let tets: usize = w
            .bodies
            .iter()
            .filter(|b| b.alive)
            .map(|b| b.local_tets().len())
            .sum();
        /* Набивка шла через раскол — первые такты после неё уже прогнаны
         * (fill делает шаг каждые 4 раскола). Здесь — ровный участок: счётчики
         * относятся ровно к одному такту, поэтому читаем после fence. */
        let mut ms = 0.0f32;
        for _ in 0..ticks {
            let t = std::time::Instant::now();
            w.step(1.0 / 20.0, 10, 18);
            ms += t.elapsed().as_secs_f32() * 1e3;
        }
        ms /= ticks as f32;
        w.gpu.wait_idle();
        let d = w.gpu.read_drop_counts();
        println!("\n[drops] сцена {target}: живых {alive} · тетов {tets} · такт {ms:.1} мс");
        println!("        {}", d.line());
        if d.any_drop() {
            println!(
                "        ВНИМАНИЕ: дроп есть — сцена упирается в потолок, а не в физику"
            );
        }
        rows.push((target, alive, tets, d, ms));
        drop(w);
    }

    println!("\n[drops] сводка: сцена | живых | тетов | пар тетов (запр/влезло/дроп) | тет×ячейка (запр/влезло/дроп) | пар частей (запр/влезло/дроп) | дроп дисп. | такт мс");
    for (target, alive, tets, d, ms) in &rows {
        println!(
            "[drops] {} | {} | {} | {}/{}/{} | {}/{}/{} | {}/{}/{} | {} | {:.1}",
            target,
            alive,
            tets,
            d.tet_req,
            d.tet_fit(),
            d.tet_drop,
            d.cell_req,
            d.cell_fit(),
            d.cell_drop + d.cell_win,
            d.part_req,
            d.part_fit(),
            d.part_drop,
            d.cell_disp + d.part_disp,
            ms
        );
    }
}
