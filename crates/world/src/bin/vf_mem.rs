//! Спам-сценарий с замером памяти: сколько реально занято на устройстве.
//!
//! Гоняет `Live` (та же сцена, что в окне: плита, выстрелы, раскол) без окна и
//! печатает ряд во времени: бюджет/использование heap от драйвера
//! (`VK_EXT_memory_budget`) + наш собственный учёт по ёмкости, плюс журнал
//! роста «выделено / освобождено / в retired». Смысл — увидеть, что остаётся
//! композитору, и не гадать по одной строке `[mem]`.
//!
//!   VF_MEM_LOG=1 VF_SHADERS=<spv> ./target/release/vf-mem-probe
//!
//! Переменные:
//!   VF_MEM_SHOTS=N      выстрелов в спам-фазе (по умолчанию 12)
//!   VF_MEM_TICK_MS=мс   пауза между тактами (0 — не ждать)
//!   VF_MEM_CAPS=128,256,512  до каких ёмкостей доводить (set_active — тот же
//!                       путь, которым растёт ёмкость при расколе)
//!   VF_MEM_LOG=0        тишина (только итоговая таблица)
//!
//! ВАЖНО: рост до 256/512 здесь вызывается `set_active` — тем же вызовом,
//! которым его вызывает раскол, — а не выстрелами. Раскол растит ёмкость на
//! столько тел, сколько родилось, и на lavapipe 40 расколов шли бы минутами;
//! на память это не влияет: аллокации одни и те же (`grow_capacity`).

use std::path::PathBuf;
use std::time::Instant;

use voxelforge_world::live::Live;
use voxelforge_world::memlog;
use voxelforge_world::sim::find_shaders;

fn env_usize(k: &str, def: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(def)
}

fn main() {
    if voxelforge_world::config::print_config_requested() {
        voxelforge_world::config::print_all();
        return;
    }
    voxelforge_world::config::load();
    let shaders: PathBuf = match std::env::args().nth(1) {
        Some(p) if p == "--shaders" => PathBuf::from(
            std::env::args().nth(2).expect("--shaders требует каталог со SPIR-V"),
        ),
        Some(p) => PathBuf::from(p),
        None => find_shaders(None).unwrap_or_else(|| {
            panic!("нет SPIR-V: соберите shaders/spv или передайте --shaders DIR")
        }),
    };
    let shots = env_usize("VF_MEM_SHOTS", 12);
    let caps: Vec<usize> = std::env::var("VF_MEM_CAPS")
        .unwrap_or_else(|_| "128,256,512".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();

    let mut live = Live::new(&shaders);
    println!("[probe] девайс {}", live.gpu.name);

    /* Шапка: раскладка heap и типов памяти. По ней видно, куда попадут наши
     * host-visible буферы: на дискретной карте — в GTT (host), а не в VRAM. */
    if let Some(dev) = unsafe { memlog::device(live.gpu.ctx()) } {
        println!(
            "[probe] budgeting: {} · heap {} · типов {}",
            if dev.has_budget {
                "VK_EXT_memory_budget есть"
            } else {
                "VK_EXT_memory_budget нет"
            },
            dev.heaps.len(),
            dev.type_heap.len()
        );
        for (i, h) in dev.heaps.iter().enumerate() {
            println!(
                "[probe]   heap[{i}] {} {:.0} МиБ · бюджет {:.0} · занято {:.0}",
                if h.device_local { "device-local" } else { "host" },
                h.size as f64 / (1 << 20) as f64,
                h.budget as f64 / (1 << 20) as f64,
                h.usage as f64 / (1 << 20) as f64
            );
        }
        for (t, &heap) in dev.type_heap.iter().enumerate() {
            let f = dev.type_flags[t];
            println!(
                "[probe]   тип {t} -> heap {heap} · device_local {} · host_visible {} · coherent {}",
                f & 0x1 != 0,
                f & 0x2 != 0,
                f & 0x4 != 0
            );
        }
    }

    let dt = 0.05f32;
    /* Сколько тел считать между шагами роста: физика тут не предмет замера, а
     * полный набор тел на lavapipe — минуты на такт. */
    let n_small: usize = 8;
    let mut ticks = 0u32;
    let mut run = |live: &mut Live, n: u32, sub: u32, it: u32| {
        for _ in 0..n {
            let t0 = Instant::now();
            live.step(dt, sub, it);
            ticks += 1;
            let ms = t0.elapsed().as_secs_f32() * 1e3;
            if std::env::var("VF_MEM_TICK_MS").is_ok() {
                println!("[probe] такт {ticks} · {ms:.1} мс · ёмкость {}", live.gpu.capacity());
            }
        }
    };

    /* Фаза 0 — покой: одно тело, ёмкость 64. База для «сколько было». */
    run(&mut live, 6, 8, 14);
    let base_cap = live.gpu.capacity();
    println!("[probe] база: ёмкость {base_cap}, тел {}", live.gpu.n);

    /* Фаза 1 — спам выстрелами: настоящие расколы рождают тела и сами растят
     * ёмкость. Это боевой путь, без подсказок. */
    for s in 0..shots {
        let from = [0.0, 2.2, 0.6 + 0.02 * s as f64];
        live.shoot(from, [0.0, -1.0, 0.0], 26.0);
        run(&mut live, 2, 4, 8);
    }
    println!(
        "[probe] после {} выстрелов: ёмкость {}, тел {}",
        shots,
        live.gpu.capacity(),
        live.gpu.n
    );

    /* Фаза 2 — довести ёмкость до контрольных значений. Рост делает
     * `set_active(cap+1)` — ровно тот вызов, которым его растит раскол, — а
     * затем число тел возвращается к малому: считать 512 тел на lavapipe
     * минутами смысла нет, мерим АЛЛОКАЦИИ, а они от числа тел не зависят.
     * Один такт на шаг: рост печатает журнал (выделено/освобождено/retired). */
    for want in caps {
        if want <= live.gpu.capacity() {
            continue;
        }
        println!(
            "[probe] рост ёмкости {} → {want} (set_active, как при расколе)",
            live.gpu.capacity()
        );
        live.gpu.set_active(live.gpu.capacity() + 1);
        live.gpu.set_active(n_small);
        run(&mut live, 1, 1, 1);
    }

    live.gpu.wait_idle();
    println!(
        "[probe] финал: ёмкость {}, тел {}, тактов {ticks}",
        live.gpu.capacity(),
        live.gpu.n
    );
    memlog::summary();
}
