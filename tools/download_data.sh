#!/bin/bash
# Download the Unitree G1 description (BSD-3-Clause) and build the MJCF asset that both tasks simulate.
# With --lafan1, also download LAFAN1 (Ubisoft La Forge, CC BY-NC-ND 4.0): the public G1 retarget for the joint-space
# motion-tracking task, and the human BVH files for the LAFAN1 retargeting benchmark. Human motion data for retargeting (AMASS, BONES-SEED) needs a registration with
# its owners and is converted locally with tools/convert_motions.py (see the README).
# Usage: bash tools/download_data.sh [--lafan1]
set -euo pipefail
cd "$(dirname "$0")/.."
HF=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset
API=https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main
list() { curl -sf "$API/$1" | python3 -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]"; }
mkdir -p data/g1_description/meshes
curl -sfL -o data/g1_description/g1_29dof_rev_1_0.urdf "$HF/resolve/main/robot_description/g1/g1_29dof_rev_1_0.urdf"
for f in $(list robot_description/g1/meshes); do curl -sfL -o "data/g1_description/meshes/$(basename "$f")" "$HF/resolve/main/$f"; done
echo "G1 description: $(ls data/g1_description/meshes | wc -l) meshes"
if [ "${1:-}" = "--lafan1" ]; then
  mkdir -p data/lafan1_g1
  for f in $(list g1); do curl -sfL -o "data/lafan1_g1/$(basename "$f")" "$HF/resolve/main/$f"; done
  echo "LAFAN1 (G1 retarget): $(ls data/lafan1_g1 | wc -l) clips"
  # the human BVH files from Ubisoft La Forge's repository, for the LAFAN1 human -> G1 retargeting benchmark
  mkdir -p data/lafan1_bvh
  curl -sfL -o data/lafan1_bvh/lafan1.zip https://github.com/ubisoft/ubisoft-laforge-animation-dataset/raw/master/lafan1/lafan1.zip
  (cd data/lafan1_bvh && unzip -q -o -j lafan1.zip '*.bvh' && rm lafan1.zip)
  echo "LAFAN1 (human BVH): $(ls data/lafan1_bvh | wc -l) clips"
fi
uv run python tools/urdf_to_mjcf.py
