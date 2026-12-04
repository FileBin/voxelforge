//! CPU-МОДЕЛЬ (оракул) выбора LOD и очереди пересборки — эталон для сверки
//! с `shaders/lod_select.comp` (docs/plan-lod-gpu.md). Боевой путь — шейдер;
//! здесь ровно те же формулы, повторённые ПО БИТАМ: тот порядок операций,
//! `sqrt` из IEEE, `floor(log2)` из показателя, пороги из тех же f32-слов.
//!
//! Правила, закреплённые парой «шейдер ↔ модель ↔ тесты»:
//! * уровень — формула `L = clamp(floor(log2(d/h0)), 0, Lmax)`, метрика
//!   `d = |камера − ближайший угол| + C·s` (без отступа 2:1 ломается —
//!   контрпример в плане);
//! * гистерезис: уточнение при `d < (1−δ)·2^cur·h0`, огрубление при
//!   `d ≥ (1+δ)·2^{cur+1}·h0` — пороги РАЗНЫЕ;
//! * смена — на один уровень за задачу;
//! * смена проходит ГЕЙТ НА СОСЕДЕЙ: новый уровень в ±1 и к текущему уровню
//!   соседа, и к его предложению (без этого лаг очереди разводит соседей на 2);
//! * бюджет: очередь ≤ budget (отбор по радиусу, без ключа сортировки);
//! * `d > far` — в очередь не встаёт вовсе;
//! * `gen/ready_gen`: задача несёт поколение; устаревшее — отбрасывается.
//!
//! Отличие модели от шейдера ровно одно и оно честное: порядок выдачи слотов.
//! `atomicAdd` даёт непоследовательный порядок, модель выдаёт по индексу.
//! Множество выданных совпадает всегда, кроме кадра, где кандидатов с
//! `d ≤ R_q` больше бюджета, — там исход зависит от порядка атомика; паритет
//! множеств сверяется на кадрах без переполнения, а переполнение проверяется
//! счётчиками (`queued ≤ budget`, `over_budget`).

use crate::config;

/// Ёмкость буфера очереди (слов-пар × 8 байт); бюджет не больше неё.
pub const LOD_QUEUE_CAP: usize = 256;

/// Встроенный дефолт бюджета пересборки за кадр; переопределяется ключом
/// `lod_rebuild_budget` (physics.conf / VF_LOD_REBUILD_BUDGET).
pub const DEFAULT_LOD_BUDGET: usize = 8;

/// Бюджет из конфига — ОДНО место чтения для теста и прогонщика.
pub fn lod_budget() -> u32 {
    config::physics().lod_rebuild_budget as u32
}

/// Параметры прохода (в точности то, что уезжает в push-константы).
#[derive(Clone, Copy, Debug)]
pub struct LodSelParams {
    /// камера в лист-единицах
    pub cam: [f32; 3],
    /// `h0` — шаг самого мелкого уровня в лист-единицах (в сценарии = 1)
    pub h0: f32,
    /// гистерезис, доля порога (0.15 = ±15 %)
    pub delta: f32,
    /// отступ метрики `C` (2 ≥ √3 — лемма 2:1)
    pub coff: f32,
    /// радиус бюджета: кандидат дальше не встаёт в очередь
    pub r_queue: f32,
    /// дальняя отсечка: дальше чанк не меняет уровень вообще
    pub far: f32,
    /// бюджет пересборки за кадр
    pub budget: u32,
    /// потолок уровня
    pub lmax: u32,
    /// ребро чанка в лист-единицах
    pub cell: f32,
}

impl Default for LodSelParams {
    fn default() -> Self {
        Self {
            cam: [0.0; 3],
            h0: 1.0,
            delta: 0.15,
            coff: 2.0,
            r_queue: 96.0,
            far: 100_000.0,
            budget: DEFAULT_LOD_BUDGET as u32,
            lmax: 12,
            cell: 32.0,
        }
    }
}

/// Отчёт прохода — та же раскладка, что читает `GpuSim::lod_select`:
/// `stats = [nodes, курсор, changes, violations2to1, max_diff, candidates,
/// over_budget, beyond_far]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LodReport {
    pub stats: [u32; 8],
    pub out: Vec<[u32; 4]>,
    pub queue: Vec<[u32; 2]>,
}

/// `floor(log2 x)` из показателя (тот же побитовый трюк, что в шейдере).
pub fn log2floor(x: f32) -> i32 {
    (x.to_bits() >> 23) as i32 - 127
}

/// 2^k без pow — из показателя, как `pow2i` в шейдере.
pub fn pow2i(k: u32) -> f32 {
    f32::from_bits((k + 127) << 23)
}

/// Метрика чанка: до ближайшего угла габарита + отступ `C·s`. Ближайший угол
/// — по правилу середины на каждой оси (тот же порядок, что в шейдере).
pub fn metric(cam: [f32; 3], g: [i32; 3], cell: f32, coff: f32) -> f32 {
    let mut acc = 0.0f32;
    for k in 0..3 {
        let b0 = g[k] as f32 * cell;
        let b1 = b0 + cell;
        let corner = if 0.5 * (b0 + b1) < cam[k] { b1 } else { b0 };
        let e = cam[k] - corner;
        acc = acc + e * e;
    }
    acc.sqrt() + coff * cell
}

/// Мир чанков: решётка `dims`, записи `(level, gen, ready, 0)`.
pub struct LodWorld {
    pub dims: [u32; 3],
    pub chunks: Vec<[u32; 4]>,
}

impl LodWorld {
    pub fn new(dims: [u32; 3], level: u32) -> Self {
        let n = (dims[0] * dims[1] * dims[2]) as usize;
        Self { dims, chunks: vec![[level, 0, 0, 0]; n] }
    }

    fn coords(&self, i: usize) -> [i32; 3] {
        let (nx, ny) = (self.dims[0] as usize, self.dims[1] as usize);
        [
            (i % nx) as i32,
            ((i / nx) % ny) as i32,
            (i / (nx * ny)) as i32,
        ]
    }

    /// ПРЕДЛОЖЕНИЕ чанка БЕЗ гейта: формула + гистерезис, смена на один шаг.
    /// Одна функция и для своего чанка, и для соседей — гейт ниже обязан
    /// видеть ровно те же числа, что и решение (иначе разойдётся на округлении).
    pub fn proposal(&self, i: usize, p: &LodSelParams) -> (i32, f32) {
        let d = metric(p.cam, self.coords(i), p.cell, p.coff);
        let cur = self.chunks[i][0] as i32;
        let t = log2floor(d / p.h0).clamp(0, p.lmax as i32);
        let mut nu = cur;
        if t < cur && d < (1.0 - p.delta) * pow2i(cur as u32) * p.h0 {
            nu = cur - 1;
        } else if t > cur && d >= (1.0 + p.delta) * pow2i(cur as u32 + 1) * p.h0 {
            nu = cur + 1;
        }
        (nu, d)
    }

    /// ГЕЙТ НА СОСЕДЕЙ: новый уровень обязан укладываться в ±1 и к текущему
    /// уровню соседа, и к его предложению. Без него сосед, отставший из-за
    /// бюджета, разъезжается с доехавшим на 2 уровня (замер полёта: cur=6
    /// рядом с cur=8 при t=6 у обоих). Проверка симметрична и читает только
    /// входные `chunks` — от порядка выдачи слотов не зависит.
    pub fn gate_ok(&self, i: usize, nu: i32, p: &LodSelParams) -> bool {
        let g = self.coords(i);
        let (nx, ny) = (self.dims[0] as usize, self.dims[1] as usize);
        for (step, nb) in [
            (1i64, [1, 0, 0]),
            (-1, [-1, 0, 0]),
            (nx as i64, [0, 1, 0]),
            (-(nx as i64), [0, -1, 0]),
            ((nx * ny) as i64, [0, 0, 1]),
            (-((nx * ny) as i64), [0, 0, -1]),
        ] {
            let gn = [g[0] + nb[0], g[1] + nb[1], g[2] + nb[2]];
            if gn[0] < 0
                || gn[1] < 0
                || gn[2] < 0
                || gn[0] >= self.dims[0] as i32
                || gn[1] >= self.dims[1] as i32
                || gn[2] >= self.dims[2] as i32
            {
                continue;
            }
            let j = (i as i64 + step) as usize;
            let (pj, _) = self.proposal(j, p);
            let cj = self.chunks[j][0] as i32;
            if (nu - cj).abs() > 1 || (nu - pj).abs() > 1 {
                return false;
            }
        }
        true
    }

    /// Стартовые уровни = формула от камеры («дерево успокоено до полёта»).
    pub fn settle(&mut self, p: &LodSelParams) {
        let (nx, ny) = (self.dims[0] as usize, self.dims[1] as usize);
        for (i, c) in self.chunks.iter_mut().enumerate() {
            let g = [
                (i % nx) as i32,
                ((i / nx) % ny) as i32,
                (i / (nx * ny)) as i32,
            ];
            let d = metric(p.cam, g, p.cell, p.coff);
            let t = log2floor(d / p.h0).clamp(0, p.lmax as i32) as u32;
            c[0] = t;
        }
    }

    /// Диспатч модели: то же, что делает инвокация шейдера, по всем чанкам.
    pub fn select(&self, p: &LodSelParams) -> LodReport {
        let (nx, ny) = (self.dims[0] as usize, self.dims[1] as usize);
        let n = self.chunks.len();
        let mut rep = LodReport::default();
        rep.out = vec![[0u32; 4]; n];
        rep.stats[0] = n as u32;
        for i in 0..n {
            let (nu, d) = self.proposal(i, p);
            let cur = self.chunks[i][0];
            let cgen = self.chunks[i][1];

            /* Гейт на соседей — см. `gate_ok`: без него отставший по бюджету
             * сосед разъезжается с доехавшим на 2 уровня. */
            let mut cand = nu != cur as i32 && self.gate_ok(i, nu, p);
            /* бит1 out-флагов — «кандидат, не попавший в очередь» (даль/радиус/
             * бюджет). Запоминается ДО отсечки по far: дальний кандидат тоже
             * обязан быть помечен (см. шапку lod_select.comp). */
            let cut = cand;
            if cand && d > p.far {
                cand = false;
                rep.stats[7] += 1;
            }
            if cand {
                rep.stats[5] += 1;
            }
            let mut inq = false;
            if cand && d <= p.r_queue {
                let slot = rep.stats[1];
                rep.stats[1] += 1;
                if slot < p.budget {
                    rep.queue.push([i as u32, cgen + 1]);
                    rep.stats[2] += 1;
                    inq = true;
                } else {
                    rep.stats[6] += 1;
                }
            }
            rep.out[i] = [
                if inq { nu as u32 } else { cur },
                cgen + if inq { 1 } else { 0 },
                d.to_bits(),
                (if inq { 1 } else { 0 }) | if cut && !inq { 2 } else { 0 },
            ];

            /* счётчики 2:1 по cur-уровням: пары +x/+y/+z, без двойного счёта */
            let g = self.coords(i);
            for &(step, on) in &[
                (1usize, g[0] + 1 < self.dims[0] as i32),
                (nx, g[1] + 1 < self.dims[1] as i32),
                (nx * ny, g[2] + 1 < self.dims[2] as i32),
            ] {
                if on {
                    let dv = (cur as i32 - self.chunks[i + step][0] as i32).abs() as u32;
                    if dv > 1 {
                        rep.stats[3] += 1;
                    }
                    rep.stats[4] = rep.stats[4].max(dv);
                }
            }
        }
        rep
    }

    /// Исполнение очереди: задача с чужим поколением ОТБРАСЫВАЕТСЯ (не
    /// пересчитывается), принятая поднимает `gen` и `ready` — кадр рисует то,
    /// у чего `ready == gen`. Возвращает (принято, отброшено_по_поколению).
    ///
    /// Модель завершает работу в том же кадре (мешера здесь нет — этап 4+);
    /// дыр это не меняет: пока нового поколения не готово, кадр держит старый
    /// уровень (`ready < gen` — рисуем готовое).
    pub fn apply(&mut self, rep: &LodReport) -> (usize, usize) {
        let mut done = 0usize;
        let mut stale = 0usize;
        for j in 0..rep.queue.len() {
            let (i, gen_next) = (rep.queue[j][0] as usize, rep.queue[j][1]);
            if self.chunks[i][1] + 1 != gen_next {
                stale += 1;
                continue;
            }
            self.chunks[i][0] = rep.out[i][0];
            self.chunks[i][1] = gen_next;
            self.chunks[i][2] = gen_next;
            done += 1;
        }
        (done, stale)
    }

    /// Независимая пересмешка 2:1 по cur-уровням (для тестов-инвариантов).
    pub fn count_violations(&self) -> (u32, u32) {
        let (nx, ny) = (self.dims[0] as usize, self.dims[1] as usize);
        let mut v = 0u32;
        let mut m = 0u32;
        for (i, c) in self.chunks.iter().enumerate() {
            let g = [
                (i % nx) as i32,
                ((i / nx) % ny) as i32,
                (i / (nx * ny)) as i32,
            ];
            for (step, on) in [
                (1usize, g[0] + 1 < self.dims[0] as i32),
                (nx, g[1] + 1 < self.dims[1] as i32),
                (nx * ny, g[2] + 1 < self.dims[2] as i32),
            ] {
                if on {
                    let dv = (c[0] as i32 - self.chunks[i + step][0] as i32).abs() as u32;
                    if dv > 1 {
                        v += 1;
                    }
                    m = m.max(dv);
                }
            }
        }
        (v, m)
    }
}
