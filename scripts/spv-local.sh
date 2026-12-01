#!/usr/bin/env bash
# Собрать SPIR-V локально ровно теми же флагами, что и `nix build .#spirv`.
set -eu
cd "$(dirname "$0")/.."
out=shaders/spv-out
mkdir -p "$out"
for f in shaders/*.comp; do
  b=$(basename "$f" .comp)
  glslc -Ishaders -DVF_FIELD_TEX "$f" -o "$out/$b.spv"
done
for f in sdf_contact ccd marching_tets sdf_tex_probe; do
  glslc -Ishaders "shaders/$f.comp" -o "$out/${f}_ssbo.spv"
done
glslc -Ishaders -DVF_FIELD_TEX -DVF_FIELD_TEX_HYBRID shaders/sdf_contact.comp -o "$out/sdf_contact_hybrid.spv"
for f in shaders/view_*.vert shaders/view_*.frag; do
  b=$(basename "$f"); glslc -O "$f" -o "$out/${b%.*}.${b##*.}.spv"
done
n=0; for f in "$out"/*.spv; do [ -s "$f" ] || { echo "пустой: $f"; exit 1; }; n=$((n+1)); done
echo "шейдеров: $n"
