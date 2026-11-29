//! Нагрузка GPU двумя нашими потоками — и ограничитель такта.
//!
//! Гипотеза владельца (RADV RX 6600, KWin/Wayland): рабочий стол ломается не
//! от порчи данных, а от ГОЛОДАНИЯ КОМПОЗИТОРА. Тяжёлый такт (контакты SDF,
//! 200–300 мс на 90–100 телах) при двух очередях идёт ОДНОВРЕМЕННО с кадровым
//! submit'ом: GPU занят нашими двумя потоками непрерывно, композитор не
//! получает времени, и его состояние ломается без единого fault в dmesg.
//!
//! Здесь два числа, которые эту гипотезу либо подтверждают, либо закрывают:
//!
//! - **занятость** — сумма GPU-времени такта и кадра за окно, делённая на
//!   длину окна. 100 % и выше значит «композитору не осталось ничего»;
//! - **длительности** — мин/среднее/макс такта и кадра: среднее прячет
//!   всплеск, а всплеск — это и есть 297.8 мс на расколе.
//!
//! Печать — одна строка раз в окно, только под `VF_LOAD=1`: в обычном прогоне
//! счётчики не ведутся вовсе (точка вызова читает один флаг).
//!
//! Ограничитель (`VF_TICK_BUDGET_MS` / `VF_TICK_MIN_GAP_MS`) — пауза ПЕРЕД
//! submit'ом такта, чтобы GPU гарантированно успел отдать окно композитору.
//! Такт при этом не перестраивается: пропуск такта просто откладывает
//! следующий, симуляция замедляется, а не ломается. Оба флага по умолчанию
//! выключены — поведение без них прежнее, бит в бит.
//!
//! Почему пауза, а не «пропуск такта»: тактовый поток и так ждёт закрытия
//! прошлого такта (`wait_idle`), то есть в очереди всегда не больше одного
//! такта. Значит простой GPU между тактами равен ровно нашей паузе — её и
//! меряем, её и выдаём.

use std::time::{Duration, Instant};

/// Потолок паузы, мс: поток такта обязан оставаться отзывчивым на `Pause` и
/// `Quit` (окно ждёт подтверждения 5 с). Такт на 800 мс с бюджетом 8 мс дал бы
/// паузу 5 с — её и обрезаем.
const MAX_PAUSE_MS: f32 = 2000.0;

/// Сколько секунд копить до печати строки (1.0 в бою).
const WINDOW_S: f32 = 1.0;

/// Счётчики окна + разбор флагов. Живёт в одном месте (общий `Shared` окна):
/// такты приносит поток такта, кадры — главный поток, окно закрывает тот, кто
/// первым перешёл границу, и тогда же печатает.
pub struct LoadMeter {
    /// Печатать строку `[load]` (VF_LOAD=1). Счётчики ведутся всегда: пауза
    /// считается по тем же числам, и включение печати не меняет поведение.
    on: bool,
    start: Instant,
    ticks: u32,
    tick_sum_ms: f64,
    tick_min_ms: f32,
    tick_max_ms: f32,
    frames: u32,
    /// Кадры, у которых есть GPU-метка (таймстемпы окна). Их меньше, чем
    /// кадров, если драйвер меток не даёт: среднее тогда не тянется нулями.
    frame_gpu_n: u32,
    frame_gpu_sum_ms: f64,
    frame_gpu_min_ms: f32,
    frame_gpu_max_ms: f32,
    /// Бюджет такта: сколько мс GPU такту разрешено на один период такта.
    /// 0 — выключено.
    budget_ms: f32,
    /// Минимальный простой GPU между тактами, мс. 0 — выключено.
    gap_ms: f32,
    /// Пауза, выданная последним вызовом `pause_before_tick`, мс (для строки).
    last_pause_ms: f32,
}

impl LoadMeter {
    /// Разобрать флаги окружения. Печатает одну строку в stderr, если что-то
    /// включено: «какой режим и с чего начали» должно быть в логе, а не в
    /// голове запускающего.
    pub fn from_env() -> Self {
        let on = std::env::var("VF_LOAD").is_ok();
        let num = |k: &str| -> f32 {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.0)
        };
        let budget_ms = num("VF_TICK_BUDGET_MS");
        let gap_ms = num("VF_TICK_MIN_GAP_MS");
        let mut m = Self {
            on,
            start: Instant::now(),
            ticks: 0,
            tick_sum_ms: 0.0,
            tick_min_ms: f32::INFINITY,
            tick_max_ms: 0.0,
            frames: 0,
            frame_gpu_n: 0,
            frame_gpu_sum_ms: 0.0,
            frame_gpu_min_ms: f32::INFINITY,
            frame_gpu_max_ms: 0.0,
            budget_ms,
            gap_ms,
            last_pause_ms: 0.0,
        };
        m.start = Instant::now();
        if m.on || m.budget_ms > 0.0 || m.gap_ms > 0.0 {
            let mut what = Vec::new();
            if m.on {
                what.push("печать окна (VF_LOAD)".to_string());
            }
            if m.budget_ms > 0.0 {
                what.push(format!("бюджет такта {} мс/период (VF_TICK_BUDGET_MS)", m.budget_ms));
            }
            if m.gap_ms > 0.0 {
                what.push(format!("простой GPU {} мс между тактами (VF_TICK_MIN_GAP_MS)", m.gap_ms));
            }
            eprintln!("[load] нагрузка GPU: {}", what.join(" · "));
        }
        m
    }

    /// Сбор вообще нужен (печать или ограничитель)?
    fn active(&self) -> bool {
        self.on || self.budget_ms > 0.0 || self.gap_ms > 0.0
    }

    /// Пауза перед submit'ом такта, мс.
    ///
    /// `busy_ms` — сколько GPU считал ПРОШЛЫЙ такт, `period_ms` — номинальный
    /// период такта (50 мс при 20 Гц). Две формы бюджета:
    ///
    /// - `VF_TICK_MIN_GAP_MS=G` — буквально G мс простоя GPU перед каждым
    ///   тактом. Просто и предсказуемо; на такте 300 мс это 5 % простоя.
    /// - `VF_TICK_BUDGET_MS=B` — такту разрешено B мс на каждый период, то
    ///   есть доля B/period. Если такт дольше B, пауза дорисовывает простой так,
    ///   чтобы средняя занятость не превысила долю: пауза = B·(period/B − 1).
    ///   При B=8 и периоде 50 мс это 16 % — композитору остаётся 84 %.
    ///
    /// Оба флага вместе — берётся большая пауза. Ноль — спится ноль.
    pub fn pause_before_tick(&mut self, busy_ms: f32, period_ms: f32) -> Duration {
        if !self.active() {
            self.last_pause_ms = 0.0;
            return Duration::ZERO;
        }
        let mut want = self.gap_ms;
        if self.budget_ms > 0.0 && period_ms > 0.0 && busy_ms > 0.0 {
            let duty = (self.budget_ms / period_ms).clamp(0.0, 1.0);
            if busy_ms > self.budget_ms && duty > 0.0 {
                let need = busy_ms * (1.0 / duty) - busy_ms;
                if need > want {
                    want = need;
                }
            }
        }
        let want = want.clamp(0.0, MAX_PAUSE_MS);
        self.last_pause_ms = want;
        Duration::from_secs_f32(want / 1000.0)
    }

    /// Один завершённый такт: сколько GPU он занял. Возвращает строку, если
    /// этим вызовом закрылось окно (печатать её — вызывающему, ВНЕ замка).
    pub fn note_tick(&mut self, busy_ms: f32, now: Instant) -> Option<String> {
        if !self.on {
            return None;
        }
        let b = busy_ms.max(0.0);
        self.ticks += 1;
        self.tick_sum_ms += b as f64;
        if b < self.tick_min_ms {
            self.tick_min_ms = b;
        }
        if b > self.tick_max_ms {
            self.tick_max_ms = b;
        }
        self.maybe_close(now)
    }

    /// Один кадр окна: `gpu_ms` из таймстемпов кадра (0 — драйвер меток не
    /// даёт, тогда в занятость кадр не входит — и строка об этом скажет).
    pub fn note_frame(&mut self, gpu_ms: f32, now: Instant) -> Option<String> {
        if !self.on {
            return None;
        }
        self.frames += 1;
        let g = gpu_ms.max(0.0);
        if g > 0.0 {
            self.frame_gpu_n += 1;
            self.frame_gpu_sum_ms += g as f64;
            if g < self.frame_gpu_min_ms {
                self.frame_gpu_min_ms = g;
            }
            if g > self.frame_gpu_max_ms {
                self.frame_gpu_max_ms = g;
            }
        }
        self.maybe_close(now)
    }

    fn maybe_close(&mut self, now: Instant) -> Option<String> {
        let span_s = now.duration_since(self.start).as_secs_f32();
        if span_s < WINDOW_S {
            return None;
        }
        let line = self.close(span_s);
        self.reset(now);
        line
    }

    fn close(&self, span_s: f32) -> Option<String> {
        if !self.on || (self.ticks == 0 && self.frames == 0) {
            return None;
        }
        let span_ms = (span_s * 1000.0).max(1e-3) as f64;
        let tick_mean = if self.ticks > 0 {
            (self.tick_sum_ms / self.ticks as f64) as f32
        } else {
            0.0
        };
        let tick_min = if self.tick_min_ms.is_finite() {
            self.tick_min_ms.min(tick_mean)
        } else {
            0.0
        };
        /* Тактов могло не быть вовсе (мир спит): прочерк честнее нуля —
         * «0.0 мс» читается как «мгновенный такт», а не «такта не было». */
        let tick_txt = if self.ticks > 0 {
            format!(
                "{tick_mean:.1} (мин {tick_min:.1} макс {:.1})",
                self.tick_max_ms
            )
        } else {
            "—".to_string()
        };
        let (frame_txt, frame_pct_ms) = if self.frame_gpu_n > 0 {
            let mean = (self.frame_gpu_sum_ms / self.frame_gpu_n as f64) as f32;
            let min = self.frame_gpu_min_ms.min(mean);
            (
                format!(
                    "{mean:.2} (мин {min:.2} макс {:.2})",
                    self.frame_gpu_max_ms
                ),
                self.frame_gpu_sum_ms,
            )
        } else {
            ("—".to_string(), 0.0)
        };
        let tick_pct = 100.0 * self.tick_sum_ms / span_ms;
        let frame_pct = 100.0 * frame_pct_ms / span_ms;
        let all_pct = tick_pct + frame_pct;
        Some(format!(
            "[load] окно {span_s:.2} с · тактов {} ({:.1}/с) · такт мс {tick_txt} · \
             кадров {} ({:.1}/с) · кадр GPU мс {frame_txt} · занято GPU: \
             такт {:.1} мс/с ({tick_pct:.1}%) · кадр {:.1} мс/с ({frame_pct:.1}%) · \
             всего {:.1} мс/с ({all_pct:.1}%) · пауза {:.0} мс",
            self.ticks,
            self.ticks as f32 / span_s,
            self.frames,
            self.frames as f32 / span_s,
            self.tick_sum_ms,
            frame_pct_ms,
            self.tick_sum_ms + frame_pct_ms,
            self.last_pause_ms
        ))
    }

    fn reset(&mut self, now: Instant) {
        self.start = now;
        self.ticks = 0;
        self.tick_sum_ms = 0.0;
        self.tick_min_ms = f32::INFINITY;
        self.tick_max_ms = 0.0;
        self.frames = 0;
        self.frame_gpu_n = 0;
        self.frame_gpu_sum_ms = 0.0;
        self.frame_gpu_min_ms = f32::INFINITY;
        self.frame_gpu_max_ms = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meter() -> LoadMeter {
        let mut m = LoadMeter {
            on: true,
            start: Instant::now(),
            ticks: 0,
            tick_sum_ms: 0.0,
            tick_min_ms: f32::INFINITY,
            tick_max_ms: 0.0,
            frames: 0,
            frame_gpu_n: 0,
            frame_gpu_sum_ms: 0.0,
            frame_gpu_min_ms: f32::INFINITY,
            frame_gpu_max_ms: 0.0,
            budget_ms: 0.0,
            gap_ms: 0.0,
            last_pause_ms: 0.0,
        };
        m.start = Instant::now();
        m
    }

    /// Флаги выключены — паузы нет вовсе (поведение по умолчанию не меняется).
    #[test]
    fn no_flags_means_no_pause() {
        let mut m = meter();
        assert_eq!(m.pause_before_tick(300.0, 50.0), Duration::ZERO);
        assert_eq!(m.last_pause_ms, 0.0);
    }

    /// Простой GPU — ровно запрошенные миллисекунды, независимо от такта.
    #[test]
    fn min_gap_is_literal_idle_window() {
        let mut m = meter();
        m.gap_ms = 8.0;
        assert_eq!(m.pause_before_tick(300.0, 50.0), Duration::from_millis(8));
        assert_eq!(m.pause_before_tick(2.0, 50.0), Duration::from_millis(8));
    }

    /// Бюджет — доля периода: такт короче бюджета паузы не требует, длиннее —
    /// дорисовывает простой до доли.
    #[test]
    fn budget_is_duty_cycle() {
        let mut m = meter();
        m.budget_ms = 8.0;
        // 4 мс из 50 при бюджете 8 — такт уже укладывается, пауза 0.
        assert_eq!(m.pause_before_tick(4.0, 50.0), Duration::ZERO);
        // ровно бюджет — тоже 0.
        assert_eq!(m.pause_before_tick(8.0, 50.0), Duration::ZERO);
        // 16 мс: доля 8/50 = 0.16, пауза = 16·(50/8 − 1) = 84 мс.
        let p = m.pause_before_tick(16.0, 50.0).as_secs_f32() * 1000.0;
        assert!((p - 84.0).abs() < 1e-2, "пауза {p}");
        // 297.8 мс (такт с расколом): пауза ≈ 1563 мс.
        let p = m.pause_before_tick(297.8, 50.0).as_secs_f32() * 1000.0;
        assert!((p - 1563.45).abs() < 0.5, "пауза {p}");
    }

    /// Пауза ограничена: поток такта обязан отвечать на Pause/Quit.
    #[test]
    fn pause_is_capped() {
        let mut m = meter();
        m.budget_ms = 1.0;
        let p = m.pause_before_tick(800.0, 50.0).as_secs_f32() * 1000.0;
        assert_eq!(p, MAX_PAUSE_MS);
    }

    /// Окно: занятость = сумма времени тактов и кадров на длину окна. Такт
    /// 297.8 мс и 10 кадров по 3 мс за секунду — 32.8 %.
    #[test]
    fn window_reports_busy_share_of_both_streams() {
        let mut m = meter();
        let t0 = Instant::now();
        m.start = t0;
        assert!(m.note_tick(297.8, t0 + Duration::from_millis(10)).is_none());
        for i in 0..10 {
            assert!(m
                .note_frame(3.0, t0 + Duration::from_millis(20 + i))
                .is_none());
        }
        let line = m
            .note_frame(3.0, t0 + Duration::from_millis(1000))
            .expect("окно должно закрыться");
        // всего = 297.8 + 11·3 = 330.8 мс на 1000 мс окна.
        assert!(line.contains("297.8 мс/с"), "{line}");
        assert!(line.contains("33.0 мс/с"), "{line}");
        assert!(line.contains("330.8 мс/с (33.1%)"), "{line}");
        assert!(line.contains("тактов 1 (1.0/с)"), "{line}");
        assert!(line.contains("кадров 11 (11.0/с)"), "{line}");
        // Окно закрыто — накопители сброшены.
        assert_eq!(m.ticks, 0);
        assert_eq!(m.frames, 0);
    }

    /// Кадры без GPU-метки (драйвер не даёт таймстемпов) не тянут среднее к
    /// нулю, но в счётчике кадров остаются — иначе fps в строке соврёт.
    #[test]
    fn frames_without_gpu_stamp_do_not_dilute_mean() {
        let mut m = meter();
        let t0 = Instant::now();
        m.start = t0;
        m.note_frame(4.0, t0 + Duration::from_millis(1));
        m.note_frame(0.0, t0 + Duration::from_millis(2));
        let line = m
            .note_frame(6.0, t0 + Duration::from_millis(1001))
            .expect("окно закрылось");
        assert!(line.contains("кадров 3 (3.0/с)"), "{line}");
        assert!(line.contains("кадр GPU мс 5.00"), "{line}");
    }

    /// Печать выключена — строки нет даже при закрытом окне.
    #[test]
    fn silent_without_flag() {
        let mut m = meter();
        m.on = false;
        let t0 = Instant::now();
        m.start = t0;
        assert!(m.note_tick(300.0, t0 + Duration::from_secs(2)).is_none());
    }
}
