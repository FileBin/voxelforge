// Диагностика рождения осколков: у каждого ребёнка — сколько компонент В ПОЛЕ и
// сколько связных кусков В ТЕТАХ (по общим граням). Расхождение объясняет,
// почему осколок «делится снова»: деление раскладок идёт по меткам поля
// родителя, а ячейка Вороного может разрезать невыпуклое тело на куски одной
// метки.
//
//   probe_child_parts            — один раскол кольца с ядром
//   VF_SHARDS=8                  — сколько осколков просить
use std::collections::HashMap;

use voxelforge_world::field;
use voxelforge_world::live::{Kind, Live};
use voxelforge_world::parts;
use voxelforge_world::sim::find_shaders;
use voxelforge_world::tet::{bcc_tets_at_dedup, node_step, Node, Tet, TetBody};

fn body_from_nodes(nodes: &[Node]) -> TetBody {
    use std::collections::HashSet;
    let mut seen: HashSet<[Node; 4]> = HashSet::new();
    let mut tets: Vec<Tet> = Vec::new();
    for &n in nodes {
        for t in bcc_tets_at_dedup(n) {
            let mut k = t;
            k.sort();
            if seen.insert(k) {
                tets.push(Tet { level: 0, v: t });
            }
        }
    }
    let flat: Vec<[Node; 4]> = tets.iter().map(|t| t.v).collect();
    let f = field::from_occupancy_metric(&flat, 6, 3, node_step(0));
    let b = TetBody {
        tets,
        level_cap: 1,
        origin: [0.0; 3],
        sdf: Default::default(),
    };
    let _ = b.sdf.set(f);
    b
}

fn box_nodes(lo: Node, hi: Node) -> Vec<Node> {
    let mut out = Vec::new();
    for z in lo.2..=hi.2 {
        for y in lo.1..=hi.1 {
            for x in lo.0..=hi.0 {
                out.push((x, y, z));
            }
        }
    }
    out
}

fn ring_and_core() -> Vec<Node> {
    let mut nodes = box_nodes((0, 0, 0), (20, 20, 4));
    nodes.retain(|&(x, y, _)| !(x > 3 && x < 17 && y > 3 && y < 17));
    nodes.extend(box_nodes((9, 9, 1), (11, 11, 3)));
    nodes
}

/// Число связных кусков тетов (склейка по общей грани из трёх узлов) и размеры.
fn tet_clusters(tets: &[Tet]) -> Vec<usize> {
    let mut face_owner: HashMap<[Node; 3], usize> = HashMap::new();
    let mut parent: Vec<usize> = (0..tets.len()).collect();
    fn root(p: &mut Vec<usize>, mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for (i, t) in tets.iter().enumerate() {
        for (a, b, c) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)] {
            let mut k = [t.v[a], t.v[b], t.v[c]];
            k.sort();
            if let Some(&j) = face_owner.get(&k) {
                let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                if ri != rj {
                    parent[ri] = rj;
                }
            } else {
                face_owner.insert(k, i);
            }
        }
    }
    let mut sizes: HashMap<usize, usize> = HashMap::new();
    for i in 0..tets.len() {
        let r = root(&mut parent, i);
        *sizes.entry(r).or_insert(0) += 1;
    }
    let mut v: Vec<usize> = sizes.into_values().collect();
    v.sort_unstable();
    v.reverse();
    v
}

/// Сколько тетов в каждой компоненте ПОЛЯ тела (метка центроида тета).
/// Компонента без тетов — фантом: масса 0, коллайдер есть. Именно такие
/// «лишние» компоненты рождал широкий бокс запекания.
fn tets_per_label(b: &voxelforge_world::live::LiveBody) -> Vec<usize> {
    let Some(f) = b.sdf.as_ref() else { return Vec::new() };
    let lab = parts::label_field(f, parts::DEFAULT_ERODE);
    let mut per = vec![0usize; lab.count()];
    for t in &b.tets {
        let s = voxelforge_world::tet::node_step(t.level) / f.step;
        let cx = (t.v[0].0 + t.v[1].0 + t.v[2].0 + t.v[3].0) as f32 * 0.25 * s;
        let cy = (t.v[0].1 + t.v[1].1 + t.v[2].1 + t.v[3].1) as f32 * 0.25 * s;
        let cz = (t.v[0].2 + t.v[1].2 + t.v[2].2 + t.v[3].2) as f32 * 0.25 * s;
        let l = lab.at(f, [cx.round() as i32, cy.round() as i32, cz.round() as i32]);
        if l != u32::MAX {
            per[l as usize] += 1;
        }
    }
    per
}

fn main() {
    let sh = find_shaders(None).expect("нет SPIR-V");
    let n_shards: usize = std::env::var("VF_SHARDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let mut w = Live::new(&sh);
    println!("устройство: {}", w.gpu.name);
    let body = body_from_nodes(&ring_and_core());
    let slot = w.spawn_tet(&body, [0.0, 4.0, 0.0], [0.0; 3], Kind::Target).unwrap();
    let comps_parent = parts::label_field(w.bodies[slot].sdf.as_ref().expect("у родителя нет поля"), parts::DEFAULT_ERODE).count();
    let cl = tet_clusters(&w.bodies[slot].tets);
    println!(
        "родитель: тетов {}, компонент поля {}, кусков тетов {} {:?}",
        w.bodies[slot].tets.len(),
        comps_parent,
        cl.len(),
        cl
    );
    let pos = w.bodies[slot].pos;
    w.split(slot, [(pos[0] + 0.05) as f32, pos[1] as f32, pos[2] as f32], 1500.0, n_shards);
    for b in w.bodies.iter().filter(|b| b.alive && !matches!(b.kind, Kind::Bullet)) {
        let c = match &b.sdf {
            Some(f) => parts::label_field(f, parts::DEFAULT_ERODE).count(),
            None => 0,
        };
        let per = tets_per_label(b);
        let (lo, dims, step) = match &b.sdf {
            Some(f) => (f.lo, f.dims, f.step),
            None => ([0; 3], [0; 3], 0.0),
        };
        println!(
            "  id {:4} тетов {:5} · компонент поля {c:2} · тетов по меткам {:?} · \
             поле lo/dims/шаг {}/{}/{} {step:.4}",
            b.id,
            b.tets.len(),
            per,
            lo[0],
            dims[0],
            dims[1]
        );
    }
}
