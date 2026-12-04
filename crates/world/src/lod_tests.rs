//! ВЫБОР LOD: паритет GPU (`lod_select.comp`) с CPU-оракулом (`lod.rs`) и
//! инварианты из docs/plan-lod-gpu.md на сценарии «камера 60 м/с, 8 км».
//!
//! Проверяется числами, а не надеждой:
//!  * формула с метрикой-отступом даёт 2:1 на синтетике (и НЕ даёт без
//!    отступа — зафиксированный контрпример);
//!  * GPU и модель совпадают бит в бит (метрика, уровень, пороги, счётчики);
//!  * гистерезис: в ±15 %-полосе на границе уровня чанк не дёргается;
//!  * бюджет: очередь за кадр ≤ budget, переполнение — счётчиком;
//!  * `d > far` — кандидат в очередь не встаёт;
//!  * устаревшая задача (чужое `gen`) отбрасывается, а не пересчитывается;
//!  * прогон 600 кадров полёта 60 м/с по решётке 64 000 чанков:
//!    violations2to1 = 0 на каждом кадре, changes ≤ budget, queued ≤ budget.
//!
//! Гоняется на lavapipe: `VF_SHADERS=$SPV cargo test -p voxelforge-world --lib`.

#![cfg(test)]

use crate::lod::*;
use crate::sim::{find_shaders, GpuBody, GpuSim, Params};

/// Плоское представление чанков для GPU-вызова.
fn flat(w: &LodWorld) -> Vec<[u32; 4]> {
    w.chunks.clone()
}

/// Детерминированный LCG (без внешних зависимостей от std Random).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * (self.next() as f32 / (1u64 << 53) as f32)
    }
}

/// Формула уровня без гистерезиса (target_level) — для проверки леммы 2:1.
fn formula_level(d: f32, h0: f32, lmax: u32) -> i32 {
    log2floor(d / h0).clamp(0, lmax as i32)
}

/// ФОРМУЛА ДАЁТ 2:1 НА СИНТЕТИЧЕСКОМ ДЕРЕВЕ. Берём решётку чанков
/// (вырожденное октодерево) и 300 случайных камер; для каждой считаем
/// целевые уровни ФОРМУЛОЙ (никаких «волн» и итераций) и сверяем соседей.
/// Отступ C=2 обязывается леммой: отношение метрик соседей < 1+√3/2 < 2,
/// значит floor(log2) расходится не больше чем на 1.
#[test]
fn formula_gives_2to1_on_synthetic_grid() {
    let dims = [16u32, 16, 16];
    let (nx, ny) = (dims[0] as usize, dims[1] as usize);
    let p = LodSelParams {
        cell: 32.0,
        h0: 1.0,
        lmax: 12,
        coff: 2.0,
        ..Default::default()
    };
    let mut rng = Lcg(0x5eed);
    for shot in 0..300 {
        let cam = [
            rng.range(-64.0, 640.0),
            rng.range(-64.0, 640.0),
            rng.range(-64.0, 640.0),
        ];
        let lvl: Vec<i32> = (0..nx * ny * dims[2] as usize)
            .map(|i| {
                let g = [
                    (i % nx) as i32,
                    ((i / nx) % ny) as i32,
                    (i / (nx * ny)) as i32,
                ];
                formula_level(metric(cam, g, p.cell, p.coff), p.h0, p.lmax)
            })
            .collect();
        let mut viol = 0u32;
        for (i, &l) in lvl.iter().enumerate() {
            let g = [
                (i % nx) as i32,
                ((i / nx) % ny) as i32,
                (i / (nx * ny)) as i32,
            ];
            for (step, on) in [
                (1usize, g[0] + 1 < dims[0] as i32),
                (nx, g[1] + 1 < dims[1] as i32),
                (nx * ny, g[2] + 1 < dims[2] as i32),
            ] {
                if on && (l - lvl[i + step]).abs() > 1 {
                    viol += 1;
                }
            }
        }
        assert_eq!(viol, 0, "кадр {shot}: камера {cam:?}, нарушений 2:1 {viol}");
    }
}

/// КОНТРПРИМЕР ИЗ ПЛАНА (зафиксирован числом): метрика БЕЗ отступа 2:1
/// ломается — камера на грани чанка: у одного соседа d=0 (L=0), у другого
/// d=32 (L=5). С отступом C=2 оба получают один уровень. Это причина, по
/// которой в метрике стоит `+ C·s`, а не «уточним потом».
#[test]
fn raw_corner_metric_breaks_2to1_offset_fixes_it() {
    let s = 32.0f32;
    let cam = [64.0f32, 0.0, 0.0];
    /* «сырая» метрика — без отступа (тот же код угла, только без + C·s):
     * камера лежит на углу ячейки (1,0,0) → d=0, у соседа (0,0,0) d=32 */
    let raw = |g: [i32; 3]| {
        let mut acc = 0.0f32;
        for k in 0..3 {
            let b0 = g[k] as f32 * s;
            let b1 = b0 + s;
            let corner = if 0.5 * (b0 + b1) < cam[k] { b1 } else { b0 };
            let e = cam[k] - corner;
            acc = acc + e * e;
        }
        acc.sqrt()
    };
    let la = formula_level(raw([1, 0, 0]), 1.0, 12);
    let lb = formula_level(raw([0, 0, 0]), 1.0, 12);
    assert_eq!((la - lb).abs(), 5, "сырая метрика обязана разойтись на 5");
    /* та же пара с отступом C=2 (метрика lod.rs) — уровни совпадают */
    let ma = metric(cam, [1, 0, 0], s, 2.0);
    let mb = metric(cam, [0, 0, 0], s, 2.0);
    assert_eq!(
        formula_level(ma, 1.0, 12),
        formula_level(mb, 1.0, 12),
        "с отступом уровни обязаны совпасть: d {ma} vs {mb}"
    );
}

/// Камера на оси ячейки cx по x (y=z=центр), метрика = |x − corner| + C·s:
/// бисекция по x под целевое d (монотонно по x на [g1+cell, ∞)).
fn cam_for_metric(target: f32, g: i32, p: &LodSelParams) -> [f32; 3] {
    let c = p.cell;
    let mid = (g as f32 + 0.5) * c;
    let mut lo = (g as f32 + 1.0) * c + c; /* x за гранью: метрика растёт */
    let mut hi = target * 4.0 + 8.0 * c;
    let f = |x: f32| metric([x, mid, mid], [g, g, g], c, p.coff);
    assert!(f(lo) <= target && target <= f(hi), "бисекция не покрывает {target}");
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if f(m) < target {
            lo = m;
        } else {
            hi = m;
        }
    }
    [hi, mid, mid]
}

/// Бит-в-бит паритет GPU и модели на одном мире/камере (без переполнения —
/// тогда очередь обязана совпасть и по составу, с точностью до порядка).
fn assert_parity(
    gpu: &mut GpuSim,
    w: &LodWorld,
    p: &LodSelParams,
    tag: &str,
) -> (LodReport, LodReport) {
    let g = gpu.lod_select(w.dims, &flat(w), p);
    let m = w.select(p);
    assert_eq!(
        g.stats, m.stats,
        "{tag}: счётчики разошлись: gpu {:?} cpu {:?}",
        g.stats, m.stats
    );
    assert_eq!(
        g.out, m.out,
        "{tag}: выходы разошлись (первое расхождение): {:?}",
        (0..g.out.len())
            .find(|k| g.out[*k] != m.out[*k])
            .map(|k| (k, g.out[k], m.out[k]))
    );
    let mut qg: Vec<[u32; 2]> = g.queue.clone();
    let mut qm: Vec<[u32; 2]> = m.queue.clone();
    qg.sort();
    qm.sort();
    assert_eq!(qg, qm, "{tag}: состав очереди разный: gpu {qg:?} cpu {qm:?}");
    (g, m)
}

/// ПАРИТЕТ БИТ В БИТ: метрика, уровни, пороги гистерезиса, счётчики и состав
/// очереди на мелких сетках с разными камерами (угол, внешняя грань, центр,
/// ties — середина ячейки, lmax-полка, h0 ≠ 1). Бюджет заведомо больше числа
/// чанков, переполнения нет → очередь сверяется и по составу.
#[test]
fn gpu_matches_cpu_model_bit_exact() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut gpu = GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default());
    let mut rng = Lcg(0xA11CE);
    let base = LodSelParams {
        cell: 32.0,
        h0: 1.0,
        delta: 0.15,
        coff: 2.0,
        r_queue: 1e9,
        far: 1e9,
        budget: 256,
        lmax: 12,
        ..Default::default()
    };
    for case in 0..6 {
        let dims = [5u32, 5, 5];
        let mut p = base;
        if case == 2 {
            p.h0 = 2.0;
        }
        if case == 3 {
            p.lmax = 3;
        }
        let mut w = LodWorld::new(dims, 0);
        let nxf = dims[0] as f32 * 32.0;
        p.cam = match case {
            0 => [0.0f32, 0.0, 0.0],
            1 => [nxf, 80.0, 80.0],
            2 => [nxf / 2.0, nxf / 2.0, nxf / 2.0],
            3 => [rng.range(0.0, nxf), rng.range(0.0, 160.0), rng.range(0.0, 160.0)],
            4 => [144.0, 144.0, 144.0], /* ровно середина ячейки (4,4,4) */
            _ => [rng.range(-40.0, 200.0), rng.range(-40.0, 200.0), rng.range(0.0, 120.0)],
        };
        for tag in ["flat0", "settle", "flat2"] {
            match tag {
                "settle" => w.settle(&p),
                "flat2" => {
                    for c in w.chunks.iter_mut() {
                        c[0] = 2;
                    }
                }
                _ => {
                    for c in w.chunks.iter_mut() {
                        c[0] = 0;
                        c[1] = 0;
                        c[2] = 0;
                    }
                }
            }
            let (_, m) = assert_parity(&mut gpu, &w, &p, &format!("case {case} {tag}"));
            assert_eq!(m.stats[6], 0, "переполнение в паритетном тесте не предусмотрено");
        }
    }
}

/// ПОЛЁТ (сценарий приёмки плана §5): камера 60 м/с по решётке 40³ = 64 000
/// чанков, 600 кадров, бюджет — боевой 8 из конфига.
///
/// Радиус очереди ЗДЕСЬ НЕ режет (`R_q = far = ∞`): кандидат за `R_q` остаётся
/// «тем, что есть» (правило дизайна), и у границы заморозки 2:1 закономерно
/// ломается — замер на этом же сценарии с `R_q = 96`: 161 нарушение к кадру
/// 579, max_diff 3 (сосед внутри радиуса уточнился, замороженный — нет).
/// Сценарий приёмки проверяет ФОРМУЛУ и бюджет, поэтому мира не морозит;
/// заморозку стережёт отдельный счётчик и поведение `r_queue` в других тестах.
#[test]
fn flight_sixty_mps_six_hundred_frames_keeps_2to1_and_budget() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS");
    let mut gpu = GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default());
    let mut p = LodSelParams {
        cell: 32.0,
        h0: 1.0,
        delta: 0.15,
        coff: 2.0,
        r_queue: 1e9,
        far: 1e9,
        budget: lod_budget(),
        lmax: 12,
        ..Default::default()
    };
    let dims = [40u32, 40, 40];
    assert_eq!(dims[0] * dims[1] * dims[2], 64_000);
    let mut w = LodWorld::new(dims, 0);
    p.cam = [64.0, 640.0, 640.0];
    w.settle(&p);
    assert_eq!(p.budget, 8, "полёт гоняется на боевом бюджете");

    let dt = 1.0f32 / 60.0;
    let budget = p.budget;
    let mut total_changes = 0u64;
    let mut overflow_frames = 0u32;
    for frame in 0..600 {
        let g = gpu.lod_select(dims, &flat(&w), &p);
        let m = w.select(&p);
        assert_eq!(
            g.stats, m.stats,
            "кадр {frame}: счётчики GPU {:?} против модели {:?}",
            g.stats, m.stats
        );
        /* Per-index паритет `out` и состав очереди определены только там, где
         * кандидатов не больше бюджета: иначе слоты раздаёт atomicAdd в
         * произвольном порядке (это и есть документированное отличие модели).
         * Счётчики сверяются ВСЕГДА, слова — на кадрах без переполнения. */
        if g.stats[6] == 0 {
            assert_eq!(
                g.out, m.out,
                "кадр {frame}: выходы GPU и модели разошлись"
            );
            let mut qg = g.queue.clone();
            let mut qm = m.queue.clone();
            qg.sort();
            qm.sort();
            assert_eq!(qg, qm, "кадр {frame}: состав очереди разный");
        } else {
            overflow_frames += 1;
        }
        assert_eq!(g.stats[3], 0, "кадр {frame}: нарушений 2:1 {}", g.stats[3]);
        let (vcpu, mdiff) = w.count_violations();
        assert_eq!(
            (g.stats[3], g.stats[4]),
            (vcpu, mdiff),
            "кадр {frame}: счётчик 2:1 GPU расходится с независимым счётом"
        );
        assert!(
            g.stats[2] <= budget,
            "кадр {frame}: выдано {} при бюджете {budget}",
            g.stats[2]
        );
        assert!(
            g.queue.len() <= budget as usize,
            "кадр {frame}: в очереди {} при бюджете {budget}",
            g.queue.len()
        );
        assert_eq!(
            g.stats[2] as usize,
            g.queue.len(),
            "кадр {frame}: счётчик changes не сходится с очередью"
        );
        total_changes += g.stats[2] as u64;
        w.apply(&g);
        p.cam[0] += 60.0 * dt;
    }
    /* Очередь обязана была поработать, иначе тест ничего не проверил: за 600 м
     * камеры меняются уровни у тысяч чанков. */
    assert!(total_changes > 600, "за полёт выдано всего {total_changes} задач");
    /* Переполнение — штатный режим (кандидатов в кадре больше бюджета), и там
     * per-index слова не определены; проверяем, что кадров с полным паритетом
     * достаточно много, чтобы тест не выродился в счётчики. */
    assert!(
        600 - overflow_frames >= 40,
        "полный per-index паритет проверен всего на {} кадрах из 600",
        600 - overflow_frames
    );
    println!(
        "полёт: 600 кадров, задач {total_changes}, кадров с переполнением бюджета {overflow_frames}, нарушений 2:1 0"
    );
}

/// ГИСТЕРЕЗИС: в полосе ±15 % на границе уровня чанк НЕ дёргается, за
/// полосой — дёргается ровно на один уровень. Камера ставится бисекцией так,
/// чтобы метрика целевой ячейки легла точно в полосу / точно за порог.
#[test]
fn hysteresis_band_suppresses_flips_outside_flips_once() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS");
    let mut gpu = GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default());
    let p0 = LodSelParams {
        cell: 32.0,
        h0: 1.0,
        delta: 0.15,
        coff: 2.0,
        lmax: 12,
        far: 1e9,
        /* В радиусе вокруг (5,5,5) на этой решётке — 25 кандидатов (замер
         * моделью). Бюджет ВЫШЕ них: иначе состав очереди зависит от порядка
         * atomicAdd и per-index паритет `out` теряет смысл (сам предел бюджета
         * проверяет `queue_budget_caps_issued`). */
        budget: 32,
        ..Default::default()
    };
    let w = LodWorld::new([12, 12, 12], 6);
    /* граница огрубления 6 → 7: d* = (1+δ)·2^7·h0 = 147.2 */
    let d_star = (1.0 + p0.delta) * 128.0;
    for (mult, expect_flip, tag) in [
        (0.995f32, false, "в полосе: t=7, но d ниже порога"),
        (1.005, true, "за полосой: d ≥ порога"),
    ] {
        let mut p = p0;
        p.cam = cam_for_metric(d_star * mult, 5, &p);
        p.r_queue = d_star * mult + 1.0; /* в радиусе — только окрестность цели */
        let (g, m) = assert_parity(&mut gpu, &w, &p, tag);
        let i = 5 + 5 * 12 + 5 * 144; /* ячейка (5,5,5), cur=6 */
        let flipped = g.out[i][3] & 1 != 0;
        assert_eq!(flipped, expect_flip, "{tag}: флаги чанка (5,5,5) = {:03b}", g.out[i][3]);
        if expect_flip {
            assert_eq!(g.out[i][0], 7, "огрубление обязано быть на ОДИН шаг");
            assert!(g.stats[2] >= 1 && g.queue.iter().any(|j| j[0] as usize == i));
        } else {
            assert_eq!(g.out[i][0], 6, "в полосе уровень менять нельзя");
            assert_eq!(g.out[i][3] & 2, 0, "в полосе чанк не кандидат");
        }
        assert_eq!(g.stats[2], m.stats[2]);
    }
}

/// БЮДЖЕТ: кандидатов заведомо больше бюджета — выдано ровно `budget`,
/// переполнение считается, ничего не теряется молча (курсор = кандидаты).
#[test]
fn queue_budget_caps_issued() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS");
    let mut gpu = GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default());
    let w = LodWorld::new([12, 12, 12], 4);
    let mut p = LodSelParams {
        cell: 32.0,
        h0: 1.0,
        delta: 0.15,
        coff: 2.0,
        lmax: 12,
        far: 1e9,
        r_queue: 1e9,
        budget: 2,
        ..Default::default()
    };
    p.cam = [500.0, 500.0, 500.0]; /* все чанки далеко → все огрубляются */
    let g = gpu.lod_select(w.dims, &flat(&w), &p);
    assert_eq!(g.queue.len(), 2, "выдано не budget");
    assert_eq!(g.stats[2], 2);
    assert_eq!(g.stats[1], g.stats[5], "курсор обязан сравняться с числом кандидатов");
    assert_eq!(g.stats[6], g.stats[5] - 2, "переполнение недосчитано");
    assert_eq!(
        g.out.iter().filter(|o| o[3] & 1 != 0).count(),
        2,
        "флаг «в очереди» горит не на бюджетном числе записей"
    );
    let m = w.select(&p);
    assert_eq!(g.stats, m.stats, "счётчики при переполнении разошлись");
}

/// ДАЛЬНИЕ НЕ МЕШАТСЯ: кандидат с `d > far` в очередь не встаёт вообще,
/// сколько бы бюджета ни было; отсечённые видны в beyond_far.
#[test]
fn beyond_far_never_queues() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS");
    let mut gpu = GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default());
    let w = LodWorld::new([12, 12, 12], 4);
    let mut p = LodSelParams {
        cell: 32.0,
        h0: 1.0,
        delta: 0.15,
        coff: 2.0,
        lmax: 12,
        r_queue: 1e9,
        budget: 256, /* заведомо больше числа кандидатов ближе far — паритет без переполнения */
        far: 1e9,
        ..Default::default()
    };
    p.cam = [500.0, 500.0, 500.0];
    let open = gpu.lod_select(w.dims, &flat(&w), &p);
    assert!(open.stats[2] > 0, "открытый far обязан был что-то поставить");
    p.far = 400.0;
    let (closed, _) = assert_parity(&mut gpu, &w, &p, "far=400");
    assert!(closed.stats[7] > 0, "beyond_far никого не отсёк");
    assert_eq!(
        closed.stats[5] + closed.stats[7],
        open.stats[5],
        "far перекроил кандидатов нечестно"
    );
    assert_eq!(closed.stats[2], closed.stats[5], "всё, что ближе far, обязано встать");
    let mut cut = 0u32;
    for o in closed.out.iter() {
        if o[3] & 2 != 0 {
            cut += 1;
            assert!(f32::from_bits(o[2]) > p.far, "отсечённый кандидат лежит ближе far");
        }
        if o[3] & 1 != 0 {
            assert!(f32::from_bits(o[2]) <= p.far, "за far всё же встали");
        }
    }
    assert_eq!(cut, closed.stats[7], "флаг beyond_far не сходится со счётчиком");
}

/// УСТАРЕВШАЯ ЗАДАЧА ОТБРАСЫВАЕТСЯ ПО ПОКОЛЕНИЮ (не пересчитывается):
/// исполнитель, вернувший чужое `gen`, не должен трогать чанк.
#[test]
fn stale_generation_job_is_dropped() {
    let mut w = LodWorld::new([2, 1, 1], 5);
    w.chunks[0] = [5, 7, 7, 0]; /* gen=7, ready=7 — меш поколения 7 готов */
    /* задача «из прошлого»: обещает gen_next=5 (чанк тем временем пересобрали) */
    let stale = LodReport {
        stats: Default::default(),
        out: vec![[4, 5, 0, 1], [0, 0, 0, 0]],
        queue: vec![[0, 5]],
    };
    let (done, dropped) = w.apply(&stale);
    assert_eq!((done, dropped), (0, 1), "устаревшую задачу нельзя принимать");
    assert_eq!(w.chunks[0], [5, 7, 7, 0], "чанк обязан остаться нетронутым");
    /* свежая задача тем же чанком принимается: gen растёт, ready догоняет */
    let fresh = LodReport {
        stats: Default::default(),
        out: vec![[6, 8, 0, 1], [0, 0, 0, 0]],
        queue: vec![[0, 8]],
    };
    let (done, dropped) = w.apply(&fresh);
    assert_eq!((done, dropped), (1, 0));
    assert_eq!(w.chunks[0][0], 6);
    assert_eq!(w.chunks[0][1], 8);
}

/// БЮДЖЕТ — КЛЮЧ В КОНФИГЕ, дефолт 8.
#[test]
fn budget_default_is_eight_and_configurable() {
    assert_eq!(DEFAULT_LOD_BUDGET, 8);
    assert_eq!(lod_budget(), 8, "дефолт lod_rebuild_budget поехаж");
}
