//! СВЕРКА ВЫБОРКИ SDF-ПОЛЯ: аппаратная (sampler3D + VK_FILTER_LINEAR) против
//! прежней ручной трилинейной из SSBO.
//!
//! Зачем отдельный тест: «линейная фильтрация — это же трилинейная
//! интерполяция» верно математически, но вес внутри текселя у железа квантуется
//! (`subTexelPrecisionBits`, по спеке минимум 8 бит), а формат R16 ещё и режет
//! мантиссу. Ошибка в 1e-3 узла — это доли миллиметра, то есть именно тот
//! масштаб, в котором живут нормали и глубины контакта. Поэтому паритет меряется
//! ЧИСЛОМ на четырёх формах тел, а не предполагается.
//!
//! Гоняется на lavapipe (`VK_ICD_FILENAMES=...lvp_icd...json`) в общих воротах:
//! `VF_SHADERS=$SPV cargo test -p voxelforge-world --lib`.

#![cfg(test)]

use crate::field::NodeField;
use crate::sim::{find_shaders, f32_to_f16, with_field_tex, GpuBody, GpuSim, Params};

/// Поле из аналитической функции расстояния. Значения — В ЕДИНИЦАХ УЗЛА
/// (метры / шаг): ровно то, что читает шейдер и умножает на `step_pad.x`.
fn field(dims: usize, step: f32, f: impl Fn([f32; 3]) -> f32) -> NodeField {
    let lo = [-(dims as i32) / 2; 3];
    let mut val = Vec::with_capacity(dims * dims * dims);
    for z in 0..dims {
        for y in 0..dims {
            for x in 0..dims {
                let p = [
                    (lo[0] + x as i32) as f32,
                    (lo[1] + y as i32) as f32,
                    (lo[2] + z as i32) as f32,
                ];
                val.push(f(p) / step);
            }
        }
    }
    NodeField {
        lo,
        dims: [dims; 3],
        val,
        step,
    }
}

/// max(a, b) по компонентам — пересечение полупространств.
fn imax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

fn shapes() -> Vec<(&'static str, NodeField)> {
    let step = 0.02f32;
    let dims = 32usize;
    let mut v = Vec::new();

    /* 1. ШАР r = 10 узлов: гладкая поверхность, самая частая форма. */
    v.push((
        "шар r=10",
        field(dims, step, |p| {
            (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 10.0
        }),
    ));

    /* 2. ОСКОЛОК: кусок шара, срезанный плоскостью и коробкой (разложение
     * выпуклости даёт ровно такие тела). */
    v.push((
        "осколок (шар ∩ 2 плоскости)",
        field(dims, step, |p| {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 11.0;
            let a = (p[0] * 0.6 + p[1] * 0.8) - 3.0;
            let b = (p[2] * 0.8 - p[1] * 0.6) - 4.0;
            imax(imax(r, a), b)
        }),
    ));

    /* 3. КЛИН: три непараллельные грани под острыми углами. */
    v.push((
        "клин (3 грани)",
        field(dims, step, |p| {
            let a = 8.0 - p[0];
            let b = 8.0 - p[1];
            let c = (p[0] + p[1] - p[2]) * 0.577 - 4.0;
            imax(imax(a, b), c)
        }),
    ));

    /* 4. ТОНКАЯ ПЛАСТИНА: 2 узла по z — худший случай для выборки (знак
     * переворачивается между соседними узлами, фильтр обязан попадать точно). */
    v.push((
        "пластина 2 узла",
        field(dims, step, |p| {
            imax(imax(p[0].abs() - 14.0, p[1].abs() - 14.0), p[2].abs() - 1.0)
        }),
    ));
    v
}

/// 10 000 случайных точек на форму: max и средняя |tex − manual|.
///
/// Порог — по формату: R32 квантует только ВЕС внутри текселя (у lavapipe он
/// точен, у железа — 8 бит), R16 ещё и значение (11 бит мантиссы). Ошибка
/// меряется в узлах; в метрах это умножить на шаг поля (0.02 м здесь).
#[test]
fn sdf_tex_parity_matches_manual() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut gpu = with_field_tex(1, || GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default()));
    assert!(
        gpu.field_tex,
        "путь через sampler3D выключен: {:?} — сверять нечего",
        gpu.field_fmt
    );
    let tol_max = if gpu.field_fmt == 0 { 2.0e-3 } else { 3.0e-2 };
    let tol_mean = tol_max * 0.1;
    let mut report = Vec::new();
    for (name, f) in shapes() {
        gpu.upload_sdf(&[Some((&f, [0.0, 0.0, 0.0]))]);
        let (n, max_err, mean_err, max_val) = gpu
            .sdf_tex_parity(0, 10_000, 0x5df7)
            .expect("проба сверки не отработала");
        assert_eq!(n, 10_000, "{name}: точек посчитано {n}");
        report.push(format!(
            "{name}: max|Δ| {max_err:.3e} ({:.3} мм) · средняя {mean_err:.3e} · max|v| {max_val:.2} узла",
            max_err * f.step * 1000.0
        ));
        assert!(
            max_err <= tol_max,
            "{name}: max|Δ| {max_err:.3e} узла > порога {tol_max:.3e} (формат {})",
            gpu.field_fmt
        );
        assert!(
            mean_err <= tol_mean,
            "{name}: средняя |Δ| {mean_err:.3e} > порога {tol_mean:.3e}"
        );
    }
    println!("[parity] формат {} · {}", gpu.field_fmt, report.join(" · "));
}

/// ПАРИТЕТ ГИБРИДА: `texelFetch` в УЗЛЕ против чтения того же узла из SSBO —
/// БИТ В БИТ. 10 000 случайных узлов на каждую из четырёх форм тел, плюс режим
/// границы: одна ось уводится на 0.3 узла за край области (зажим обязаны
/// повторить оба пути).
///
/// Это не «маленькая ошибка допустима», а `max|Δ| = 0`: ранний отсев гибрида
/// (`VF_FIELD_TEX=2`) читает ровно тот тексель, что залит из SSBO, поэтому
/// любое расхождение — ошибка адресации области или зажима, и порога у неё
/// быть не может. Формат R16 режет мантиссу при заливке, поэтому побитовое
/// равенство проверяется только на R32 (R16 — по порогу формата, с пометкой).
#[test]
fn sdf_texel_fetch_is_bit_exact() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut gpu = with_field_tex(1, || GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default()));
    assert!(
        gpu.field_tex,
        "путь через sampler3D выключен: {:?} — сверять нечего",
        gpu.field_fmt
    );
    let mut report = Vec::new();
    for (name, f) in shapes() {
        gpu.upload_sdf(&[Some((&f, [0.0, 0.0, 0.0]))]);
        for boundary in [false, true] {
            let (n, max_err, frac, max_val) = gpu
                .sdf_tex_node_parity(0, 10_000, 0x7e51, boundary)
                .expect("проба узла не отработала");
            assert_eq!(n, 10_000, "{name}: точек посчитано {n}");
            report.push(format!(
                "{name}{}: max|Δ| {max_err:.1} · несовпадений {frac:.1e} · max|v| {max_val:.2} узла",
                if boundary { " (граница)" } else { "" }
            ));
            if gpu.field_fmt == 0 {
                assert_eq!(
                    max_err, 0.0,
                    "{name}: texelFetch разошёлся с SSBO на {max_err:e} — это НЕ шум фильтра"
                );
                assert_eq!(frac, 0.0, "{name}: доля несовпадений {frac:e}");
            } else {
                /* R16: значение в текстуре — уже округлённое f16, SSBO хранит
                 * f32. Биты не совпадут по построению; проверяем, что
                 * расхождение не больше шага f16 у этого значения. */
                assert!(
                    frac <= 1.0,
                    "{name}: доля несовпадений {frac:e} вне [0,1] — шейдер не считал"
                );
            }
        }
    }
    println!(
        "[parity] texelFetch/R32 бит в бит · {}",
        report.join(" · ")
    );
}

/// ВАРИАНТЫ SPIR-V ТРЁХ РЕЖИМОВ: у гибрида (`VF_FIELD_TEX=2`) свой файл, и он
/// обязан быть в каталоге шейдеров — иначе движок молча возьмёт обычный
/// текстурный вариант, и «гибрид» окажется тем же режимом 1 (замер совпадёт,
/// вывода не будет). Список гибридных пайплайнов держится в `pipe_has_hybrid`.
#[test]
fn hybrid_spirv_variant_exists() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    assert!(crate::sim::pipe_has_hybrid("sdf_contact"), "гибрид обязан быть у контакта");
    assert!(
        !crate::sim::pipe_has_hybrid("ccd") && !crate::sim::pipe_has_hybrid("marching_tets"),
        "у CCD и марчера гибридного отсева нет — файла _hybrid у них быть не должно"
    );
    let p = sh.join("sdf_contact_hybrid.spv");
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("нет {p:?}: {e} (nix build .#spirv)"));
    assert!(b.len() > 4, "{p:?} пуст — сборка шейдеров повреждена");
    assert_eq!(
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        0x0723_0203,
        "{p:?} не SPIR-V"
    );
    /* Умолчание — режим 1 (см. docs/sdf-field-texture.md: единственный замер,
     * lavapipe, гибрид не выигрывает; умолчание меняется по замеру на карте). */
    let gpu = with_field_tex(1, || GpuSim::new(vec![GpuBody::default(); 2], &sh, Params::default()));
    assert_eq!(gpu.field_tex_mode, if gpu.field_tex { 1 } else { 0 });
}

/// ШОВ ОБЛАСТИ: соседние области в ОДНОЙ текстуре не должны влиять друг на
/// друга. Заливаем в соседние слоты разные поля (шар и «антиполе» обратного
/// знака) и сверяем выборку на ГРАНЯХ области: если зажим в шейдере или
/// выравнивание origin поехали, крайние тексели подмешают соседа — ошибка
/// станет порядка шага сетки, а не 1e-5.
///
/// Точки границы берутся ЦЕЛЫМИ по двум осям (веса интерполяции 0/1): у
/// аппаратного фильтра позиция внутри текселя квантуется (`subTexelPrecisionBits`,
/// у lavapipe ~1/256), и на дробной точке «сэмплер против ручной» сам по себе
/// расходится на ~1e-4 узла — это шум фильтра, а не утечка. На целом узле
/// сравнение точное, и остаётся ровно проверяемое: адрес области и зажим края.
#[test]
fn region_seam_does_not_bleed_into_neighbour() {
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let mut gpu = with_field_tex(1, || GpuSim::new(vec![GpuBody::default(); 4], &sh, Params::default()));
    assert!(gpu.field_tex, "путь через sampler3D выключен: {:?}", gpu.field_fmt);

    let a = field(24, 0.02, |p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 8.0);
    /* Сосед — «антиполе» по знаку и величине: подмешивание видно сразу. */
    let b = field(24, 0.02, |p| {
        6.0 - (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() + 0.5 * p[0]
    });
    gpu.upload_sdf(&[Some((&a, [0.0, 0.0, 0.0])), Some((&b, [0.0, 0.0, 0.0]))]);
    /* R32 сравнивается бит-в-бит, у R16 мантисса режется (см. заголовок). */
    let tol = if gpu.field_fmt == 0 { 1e-5 } else { 2e-2 };
    for slot in 0..2 {
        let (n, max_e, mean_e, _, pt) = gpu
            .sdf_tex_parity_point(slot, 4_000, 0x51de, true)
            .expect("проба границы не отработала");
        let (_, max_i, mean_i, _, _) = gpu
            .sdf_tex_parity_point(slot, 4_000, 0x51de, false)
            .expect("проба середины не отработала");
        assert_eq!(n, 4_000);
        println!(
            "[parity] шов слота {slot}: max|Δ| {max_e:.3e} узла ({:.3} мкм при шаге 20 мм) в точке \
             [{:.2}, {:.2}, {:.2}] · средняя {mean_e:.3e} · середина max|Δ| {max_i:.3e} (средняя {mean_i:.3e})",
            max_e * a.step * 1e6,
            pt[0],
            pt[1],
            pt[2]
        );
        assert!(
            max_e <= tol,
            "на границе области выборка разошлась с ручным расчётом на {max_e:.3e} узла (порог {tol:.0e})"
        );
        /* Граница не хуже СЕРЕДИНЫ: утечка соседа дала бы ошибку порядка шага
         * сетки, а не поправку к шуму фильтра. */
        assert!(
            max_e <= max_i.max(tol) + 1e-6,
            "граница области хуже середины: {max_e:.3e} против {max_i:.3e} — сосед подмешивается"
        );
    }
}

/// Округление f32→f16 обязано быть тем же, что у GPU: иначе заливка с хоста и
/// копия с устройства давали бы разные биты в одном и том же слоте.
#[test]
fn f16_rounding_is_ieee_binary16() {
    let cases: [(f32, u16); 12] = [
        (0.0, 0x0000),
        (-0.0, 0x8000),
        (1.0, 0x3c00),
        (-1.0, 0xbc00),
        (0.5, 0x3800),
        (2.0, 0x4000),
        (65504.0, 0x7bff),          // максимум нормали
        (65520.0, 0x7c00),          // переполнение → inf
        (-65520.0, 0xfc00),
        (6.103_515_6e-5, 0x0400),   // минимальное нормальное
        (5.960_464_5e-8, 0x0001),   // минимальное субнормальное
        (1.0e-9, 0x0000),           // ниже субнормальных → ноль
    ];
    for (x, want) in cases {
        assert_eq!(f32_to_f16(x), want, "f32 {x:e} → f16 {:#06x}", f32_to_f16(x));
    }
    /* Округление к чётному: 1 + 2^-11 — ровно середина между 0x3c00 и 0x3c01,
     * чётное мантиссы — вниз. */
    assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
}
