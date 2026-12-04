//! Логика мира voxelforge: BCC-воксели, тела, симуляция на GPU, запись мира.
//!
//! Движок один и работает только с решёткой BCC:
//! - `bcc` — ячейка (усечённый октаэдр), уровни, подразбиение, раскол;
//! - `types` — тело для солвера (масса, форма, ориентация);
//! - `sim` — Vulkan-солвер через C-ядро (`c/voxelforge_core.c`);
//! - `vfw` — формат `.vfw`, который читает вьюер.
//!
//! Кубических вокселей здесь нет: ячейка — ячейка Вороного решётки BCC.

pub mod bank_audit;
pub mod adaptive_field;
pub mod bcc;
pub mod bbox;
pub mod capacity;
pub mod ccd;
pub mod field;
pub mod convex;
pub mod parts;
pub mod perf;
pub mod sdf_contact;
pub mod slots;
pub mod snapshot;
pub mod collide;
pub mod config;
pub mod live;
pub mod lod;
pub mod loadlog;
pub mod memlog;
pub mod sim;
pub mod splitlog;
pub mod t1;
pub mod t1root;
pub mod tet;
pub mod tet_pack;
pub mod types;
pub mod vfw;

#[cfg(test)]
mod lod_tests;

#[cfg(test)]
mod mesh_rebuild_tests;
#[cfg(test)]
mod no_sleep_tests;
#[cfg(test)]
mod sdf_tex_tests;
#[cfg(test)]
mod mesh_coverage_tests;
#[cfg(test)]
mod mesh_pool_scale_tests;
#[cfg(test)]
mod shard_spike_tests;
#[cfg(test)]
mod mesh_cell_parity_tests;
#[cfg(test)]
mod adaptive_voxels_tests;
#[cfg(test)]
mod adaptive_field_tests;
mod body_aabb_tests;
