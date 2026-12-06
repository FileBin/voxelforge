//! Вход окна на кадр — ЗЕРКАЛО `vf_input` из `c/voxelforge_view.h`.
//!
//! Окно (C, SDL3+Vulkan) и хост (Rust) общаются одной структурой, которую
//! `vf_view_poll` заполняет, а `voxelforge-live` читает. Описание структуры
//! живёт в библиотеке, а не в бинарнике, ради тестов: поля обязаны совпадать с
//! C и по порядку, и по размеру, и это проверяется `cargo test --lib`, а не
//! глазами.
//!
//! ПОЧЕМУ ЭТО НЕ ФОРМАЛЬНОСТЬ. Пара «сдвинулось на 4 байта» не падает ни
//! одним крешем: хост просто читает чужие байты. `mx` становится шириной окна,
//! `lmb_released` — обнулённым хвостом, и в живом окне «клик не выбирает тело»
//! выглядит как дефект мыши. Так уже было, поэтому размеры пинят с двух сторон:
//! `_Static_assert` в `voxelforge_view.c` и тест ниже.
//!
//! СЕМАНТИКА ПОЛЕЙ ВВОДА:
//! - `mx`/`my` — В ПИКСЕЛЯХ ОБРАЗА (swapchain), а не в точках окна: луч выбора
//!   тела считается по размеру образа, и на HiDPI точка ≠ пиксель (пересчёт
//!   делает `vf_view_poll`, см. `[view] масштаб окна` в логе);
//! - `lmb_pressed`/`rmb_pressed` — нажатие в этом кадре (событие);
//! - `lmb_released`/`rmb_released` — отпускание в этом кадре (тоже событие).
//!   Клик, уместившийся в ОДИН кадр, приходит как pressed+released сразу, и
//!   сравнение состояния с прошлым кадром его теряет.
//!
//! `VF_INPUT_SIZE` — размер `vf_input` в байтах (C: `sizeof(vf_input)`).
//! Порядок полей ниже обязан повторять заголовок построчно.

/// Размер `vf_input` в байтах. Должен совпадать с `VF_INPUT_SIZE` в
/// `c/voxelforge_view.h` (там его сторожит `_Static_assert`).
pub const VF_INPUT_SIZE: usize = 152;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct VfInput {
    pub alive: i32,
    pub resized: i32,
    pub width: u32,
    pub height: u32,
    /// Позиция мыши в ПИКСЕЛЯХ ОБРАЗА (см. док модуля).
    pub mx: f32,
    pub my: f32,
    pub dx: f32,
    pub dy: f32,
    pub wheel: f32,
    pub lmb: i32,
    pub rmb: i32,
    /// Нажатия в этом кадре (события, а не сравнение состояния).
    pub lmb_pressed: i32,
    pub rmb_pressed: i32,
    pub key_space: i32,
    pub key_r: i32,
    pub key_t: i32,
    pub key_f: i32,
    pub key_f3: i32,
    pub key_b: i32,
    /// F5 — снимок сцены в файл (порядок полей обязан совпадать с `vf_input` в C).
    pub key_f5: i32,
    pub key_w: i32,
    pub key_a: i32,
    pub key_s: i32,
    pub key_d: i32,
    pub key_q: i32,
    pub key_e: i32,
    /// Дебаггер кадров (docs/plan-physics-debugger.md): F3+D вкл/выкл,
    /// Tab — набор слоёв, стрелки — шаг такта/стадии. Фронт нажатия.
    pub key_f3d: i32,
    /// F7 — одиночный переключатель дебаггера (F3+D остаётся альтернативой).
    pub key_f7: i32,
    pub key_tab: i32,
    pub key_up: i32,
    pub key_down: i32,
    pub key_left: i32,
    pub key_right: i32,
    /// P — пауза/продолжить дебаггера (пробел остаётся выстрелом).
    pub key_p: i32,
    pub shift: i32,
    pub ctrl: i32,
    /// Отпускание кнопок в этом кадре (событие, а не сравнение состояний):
    /// быстрый клик умещается в один кадр и иначе терялся — «тела не выбираются».
    pub lmb_released: i32,
    pub rmb_released: i32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// Размер структуры: то же число, что `sizeof(vf_input)` в C. Тест падает,
    /// если в любую из сторон добавили/убрали поле и забыли про зеркало.
    #[test]
    fn layout_matches_c_header() {
        assert_eq!(
            size_of::<VfInput>(),
            VF_INPUT_SIZE,
            "VfInput разъехался с vf_input: обнови VF_INPUT_SIZE в \
             c/voxelforge_view.h и Rust-модуль вместе"
        );
    }

    /// Не только размер, но и места полей ввода: размер мог совпасть при
    /// перестановке (i32 ↔ f32 одного размера), и тогда хост читает мусор.
    #[test]
    fn input_field_offsets_match_c_header() {
        assert_eq!(offset_of!(VfInput, width), 8);
        assert_eq!(offset_of!(VfInput, height), 12);
        assert_eq!(offset_of!(VfInput, mx), 16);
        assert_eq!(offset_of!(VfInput, my), 20);
        assert_eq!(offset_of!(VfInput, lmb), 36);
        assert_eq!(offset_of!(VfInput, lmb_pressed), 44);
        assert_eq!(offset_of!(VfInput, rmb_pressed), 48);
        assert_eq!(offset_of!(VfInput, ctrl), 140);
        assert_eq!(offset_of!(VfInput, lmb_released), 144);
        assert_eq!(offset_of!(VfInput, rmb_released), 148);
    }

    /// Нулевой вход — «ничего не нажато»: на этом стоит гашение ввода первых
    /// кадров и кадр без окна (`VfInput::default()`).
    #[test]
    fn default_is_quiet() {
        let i = VfInput::default();
        assert_eq!(i.alive, 0);
        assert_eq!(i.lmb, 0);
        assert_eq!(i.lmb_pressed, 0);
        assert_eq!(i.lmb_released, 0);
        assert_eq!(i.mx, 0.0);
    }
}
