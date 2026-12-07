//! Регресс «штырь осколка»: запечённое поле осколка обязано быть ровно
//! сечением родителя плоскостями Вороного, а меш — не вылезать за это сечение.
//!
//! Что проверяется на КАЖДОМ расколе (куб, шар и плита мира × 7 наборов
//! затравок = 21 раскол):
//!
//! 1) у каждого осколка ЕСТЬ поле (запекание не ушло в `EmptySolid`);
//! 2) бокс запекания НЕ обрезает осколок: на внешних гранях бокса нет узлов
//!    с материалом (было: скан искал занятую область в чужих координатах, бокс
//!    выходил урезанным, и марчер достраивал на срезе «крышку» за пределы поля
//!    — это и был тонкий выступ);
//! 3) лишний и недостающий материал по узлам ≤ ОДНОГО узла;
//! 4) выступ вершины меша ≤ ОДНОГО узла (мм считаются от ЗАПЕЧЁННОГО шага);
//! 5) объём поля сходится с аналитическим в пределах 5 %;
//! 6) меш замкнут (нет граничных рёбер) — это же закрывает «дырки» у тонких
//!    осколков, которые марчатся шагом 1;
//! 7) сумма масс (по тетам) равна массе родителя — масса при расколе не рождается
//!    и не исчезает.
//!
//! Эталон — АНАЛИТИЧЕСКИЙ (`max(поле родителя, плоскости)`), поэтому тест не
//! зависит от правок марчера и печёт-кода:
//!   val(x) = max( f_родителя(x),  max_k( n_k·x − d_k ) / h ).

use crate::field::NodeField;
use crate::sim::{find_shaders, GpuBody, GpuSim, Params, MAX_MESH_VERTS};
use crate::tet::{node_pos, ShardBake, TetBody};
use std::collections::HashMap;

fn params() -> Params {
    Params {
        lo: [-8.0, 0.0, -8.0],
        hi: [8.0, 10.0, 8.0],
        ..Params::default()
    }
}

/// Аналитический эталон поля осколка в узле `p` его сетки.
fn analytic(f: &NodeField, b: &ShardBake, step: f32, p: [f32; 3]) -> f32 {
    let r = step / f.step; // узлов родителя на узел осколка
    let parent = f.sample([p[0] * r, p[1] * r, p[2] * r]) / r;
    let pm = [p[0] * step, p[1] * step, p[2] * step];
    let mut plane = f32::NEG_INFINITY;
    for (n, d) in &b.planes {
        plane = plane.max((n[0] * pm[0] + n[1] * pm[1] + n[2] * pm[2] - *d) / step);
    }
    parent.max(plane)
}

/// Треугольники, граничные рёбра (склейка по позициям) и максимальный угол
/// между нормалями соседних фасеток.
fn mesh_stats(v: &[[f32; 6]], idx: &[u32]) -> (usize, usize, f32) {
    let key = |k: u32| -> [i64; 3] {
        let p = v[k as usize];
        [
            (p[0] * 1e5).round() as i64,
            (p[1] * 1e5).round() as i64,
            (p[2] * 1e5).round() as i64,
        ]
    };
    let mut edges: HashMap<([i64; 3], [i64; 3]), Vec<[f32; 3]>> = HashMap::new();
    let mut tris = 0usize;
    for t in idx.as_chunks::<3>().0 {
        tris += 1;
        let p = |k: u32| [v[k as usize][0], v[k as usize][1], v[k as usize][2]];
        let (pa, pb, pc) = (p(t[0]), p(t[1]), p(t[2]));
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        let n = [n[0] / l, n[1] / l, n[2] / l];
        for (x, y) in [(key(t[0]), key(t[1])), (key(t[1]), key(t[2])), (key(t[2]), key(t[0]))] {
            let k = if (x[0], x[1], x[2]) < (y[0], y[1], y[2]) {
                (x, y)
            } else {
                (y, x)
            };
            edges.entry(k).or_default().push(n);
        }
    }
    let mut open = 0usize;
    let mut max_ang = 0.0f32;
    for list in edges.values() {
        if list.len() == 1 {
            open += 1;
            continue;
        }
        for i in 0..list.len() {
            for j in i + 1..list.len() {
                let d = (list[i][0] * list[j][0]
                    + list[i][1] * list[j][1]
                    + list[i][2] * list[j][2])
                    .clamp(-1.0, 1.0);
                max_ang = max_ang.max(d.abs().acos().to_degrees());
            }
        }
    }
    (tris, open, max_ang)
}

/// Один раскол тела на `seeds` затравок: печём поля в слоты `1..=n` одного мира
/// и сверяем всё перечисленное в шапке модуля.
fn check_split(
    gpu: &mut GpuSim,
    f: &NodeField,
    bakes: &[ShardBake],
    what: &str,
    worst: &mut (f32, f32, f32, usize),
) {
    let nj = bakes.len();
    assert!(nj >= 2, "{what}: раскол на {nj} частей — проверять нечего");
    /* слоты: 0 — родитель, 1..=nj — осколки (ёмкость мира не меньше nj+1) */
    let jobs: Vec<(usize, usize, &ShardBake)> =
        bakes.iter().enumerate().map(|(i, b)| (0usize, i + 1, b)).collect();
    gpu.upload_sdf(&[Some((f, [0.0, 0.0, 0.0]))]);
    let got = gpu.bake_shard_fields(&jobs, true);

    /* поля осколков — обратно в слоты, чтобы их смешал (и замерил) девайс */
    let mut fields: Vec<NodeField> = Vec::new();
    for (i, r) in got.iter().enumerate() {
        let o = match r {
            Ok(o) if !o.vals.is_empty() => o,
            Ok(_) => panic!("{what}: осколок {i} без узлов — устройство не вернуло поле"),
            Err(e) => panic!("{what}: осколок {i} остался без поля: {}", e.text()),
        };
        fields.push(NodeField {
            lo: o.lo,
            dims: o.dims,
            val: o.vals.clone(),
            step: o.step,
        });
    }
    let mut items = vec![None; nj + 1];
    for (k, fd) in fields.iter().enumerate() {
        items[k + 1] = Some((fd, [0.0f32, 0.0, 0.0]));
    }
    gpu.upload_sdf(&items);
    let tets_local: Vec<Vec<[[f32; 3]; 4]>> = (0..nj + 1)
        .map(|s| {
            if s == 0 {
                return Vec::new();
            }
            bakes[s - 1]
                .tets
                .iter()
                .map(|t| std::array::from_fn(|k| node_pos(t.v[k], t.level, [0.0; 3])))
                .collect()
        })
        .collect();
    gpu.upload_geometry(&tets_local);
    let slots: Vec<(usize, GpuBody)> = (0..nj + 1)
        .map(|s| {
            let mut g = GpuBody::default();
            g.pos_r = [0.0, 0.0, 0.0, 0.1 * s as f32];
            g.quat = [1.0, 0.0, 0.0, 0.0];
            g.misc = [0.0, 0.0, 1.0 / 590.0, 1.0 / 60.0];
            g.vel_m = [0.0, 0.0, 0.0, 1.0 / 590.0];
            g.ang_i = [0.0, 0.0, 0.0, 1.0 / 590.0];
            g.half_shape = [0.35, 0.35, 0.35, 1.0];
            (s, g)
        })
        .collect();
    gpu.write_slots(&slots);
    gpu.build_meshes();
    gpu.wait_idle();

    for (i, b) in bakes.iter().enumerate() {
        let fd = &fields[i];
        let step = fd.step;
        let node = step * 1000.0; // один узел в мм
        let mut extra = 0usize;
        let mut miss = 0usize;
        let (mut extra_max, mut miss_max) = (0.0f32, 0.0f32);
        let mut edge_neg = 0usize;
        let (mut vol_f, mut vol_a) = (0.0f64, 0.0f64);
        for z in 0..fd.dims[2] {
            for y in 0..fd.dims[1] {
                for x in 0..fd.dims[0] {
                    let q = [fd.lo[0] + x as i32, fd.lo[1] + y as i32, fd.lo[2] + z as i32];
                    let v = fd.at(q);
                    let a = analytic(f, b, step, [q[0] as f32, q[1] as f32, q[2] as f32]);
                    let cell = (step as f64).powi(3);
                    if v < 0.0 {
                        vol_f += cell;
                        let on_face = x == 0
                            || y == 0
                            || z == 0
                            || x + 1 == fd.dims[0]
                            || y + 1 == fd.dims[1]
                            || z + 1 == fd.dims[2];
                        if on_face {
                            edge_neg += 1;
                        }
                    }
                    if a < 0.0 {
                        vol_a += cell;
                    }
                    if v < 0.0 && a >= 0.0 {
                        extra += 1;
                        extra_max = extra_max.max(a * step * 1000.0);
                    }
                    if v >= 0.0 && a < 0.0 {
                        miss += 1;
                        miss_max = miss_max.max(-a * step * 1000.0);
                    }
                }
            }
        }
        assert_eq!(
            edge_neg, 0,
            "{what}: осколок {i} обрезан боксом поля — {edge_neg} узлов материала на его внешней грани \
             (бокс {:?} {:?} шаг {:.4}); значит скан занятой области ищет не там",
            fd.lo, fd.dims, step
        );
        assert!(
            extra_max <= node,
            "{what}: осколок {i}: лишний материал {extra_max:.1} мм при узле {node:.1} мм ({extra} узлов) — \
             поле вылезает за сечение родителя плоскостями"
        );
        assert!(
            miss_max <= node,
            "{what}: осколок {i}: недостающий материал {miss_max:.1} мм при узле {node:.1} мм ({miss} узлов)"
        );

        let ic = gpu.mesh_index_count(i + 1) as usize;
        assert!(ic >= 3, "{what}: осколок {i} без меша (индексов {ic})");
        let (v, idx) = gpu.read_mesh_debug(i + 1, ic.max(1));
        let base = (idx[..ic].iter().min().copied().unwrap() as usize / MAX_MESH_VERTS)
            * MAX_MESH_VERTS;
        let idx: Vec<u32> = idx[..ic].iter().map(|x| *x - base as u32).collect();
        let (tris, open, _ang) = mesh_stats(&v[..ic], &idx);
        let mut protr = 0.0f32;
        for vv in &v[..ic] {
            protr = protr.max(
                analytic(f, b, step, [vv[0] / step, vv[1] / step, vv[2] / step])
                    * step
                    * 1000.0,
            );
        }
        assert!(
            protr <= node,
            "{what}: осколок {i}: выступ вершины {protr:.1} мм при узле {node:.1} мм — \
             «штырь» за аналитический кусок"
        );
        assert_eq!(
            open, 0,
            "{what}: осколок {i}: меш не замкнут — {open} граничных рёбер (три {tris}, димс {:?}, шаг {:.4})",
            fd.dims, step
        );
        let err = (vol_f - vol_a).abs() / vol_a.max(1e-12);
        assert!(
            err <= 0.05,
            "{what}: осколок {i}: объём поля {:.2} см³ против аналитики {:.2} см³ ({:.1} %)",
            vol_f * 1e6,
            vol_a * 1e6,
            err * 100.0
        );
        worst.0 = worst.0.max(extra_max);
        worst.1 = worst.1.max(miss_max);
        worst.2 = worst.2.max(protr);
        worst.3 = worst.3.max(open);
    }
}

/// 21 раскол: куб, шар и плита мира по семь наборов затравок.
#[test]
fn baked_shard_is_the_plane_cut_of_its_parent() {
    /* Меши читаются обратно с хоста только из host-visible буферов; флаг
     * ставится ДО создания мира (как в mesh_coverage_tests). */
    unsafe { std::env::set_var("VF_MESH_DEBUG", "1") };
    let sh = find_shaders(None).expect("нет SPIR-V: задайте VF_SHADERS (nix build .#spirv)");
    let cases: Vec<(&str, TetBody)> = vec![
        ("куб 4³ яч.", TetBody::cube([0.0, 0.0, 0.0], 4, 0)),
        ("шар r=0.5", TetBody::ball([0.0, 0.0, 0.0], 0.5, 0)),
        // ПЛИТА мира (scene_plate): именно на ней владелец видит «штыри».
        ("плита 8³", TetBody::cube([0.0, 0.56, 0.0], 8, 1)),
    ];
    let mut worst = (0.0f32, 0.0f32, 0.0f32, 0usize);
    let mut splits = 0usize;
    let mut shards = 0usize;
    for (name, body) in &cases {
        let parent_vol: f64 = body.tets.iter().map(|t| t.volume() as f64).sum();
        let f = body.sdf();
        for seeds in [6usize, 8, 10, 12, 14, 16, 18] {
            let pts = body.shatter_pts(seeds, 0x51A3_7EED ^ seeds as u64, [0.1, 0.05, -0.05]);
            let bakes = body.shatter_bakes(&pts);
            assert!(!bakes.is_empty(), "{name}/{seeds}: раскладок нет");
            let mut bodies = vec![GpuBody::default(); bakes.len() + 1];
            for (i, g) in bodies.iter_mut().enumerate().skip(1) {
                g.pos_r = [0.0, 0.0, 0.0, 0.1 * i as f32];
            }
            let mut gpu = GpuSim::new(bodies, &sh, params());
            let what = format!("{name}/{} затравок", seeds);
            check_split(&mut gpu, f, &bakes, &what, &mut worst);
            let sum: f64 = bakes.iter().map(|b| b.volume as f64).sum();
            assert!(
                (sum - parent_vol).abs() / parent_vol < 1e-4,
                "{what}: масса осколков {sum:.6} против родителя {parent_vol:.6} — масса теряется"
            );
            splits += 1;
            shards += bakes.len();
        }
    }
    assert!(splits >= 20, "расколов проверено {splits} — нужно ≥ 20");
    eprintln!(
        "расколов {splits}, осколков {shards}; худшее: лишний {:.2} мм, недостающий {:.2} мм, \
         выступ {:.2} мм, граничных рёбер {}",
        worst.0, worst.1, worst.2, worst.3
    );
}
