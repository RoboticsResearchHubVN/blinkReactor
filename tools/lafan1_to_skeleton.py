"""G1-retargeted LAFAN1 (joint space) -> compact skeleton files for the retargeting task, no registration needed.

The tracked bodies of the robot itself, played through forward kinematics, become the reference m_t, with identity
nominal offsets (R_nom = I, x_nom = 0, s = 1, nom_z = 0). The ideal targets are therefore reachable by construction:
a robot-to-robot sanity check of the whole bilevel pipeline (the upper level should keep p near zero) and a smoke test
of the training presets on real motion before AMASS / BONES-SEED are converted.

    bash tools/download_data.sh --lafan1
    uv run python tools/lafan1_to_skeleton.py                     # -> data/lafan1_skeleton/*.npz
    BLINKREACTOR_SKELETON_DIR=data/lafan1_skeleton bash scripts/train.sh blinkreactor
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch

from blinkreactor.g1.g1_constants import load_lafan1_csv
from blinkreactor.kinematics import Kinematics
from blinkreactor.robot import get_robot
from blinkreactor.rotations import mat_to_quat, quat_to_mat

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", default="data/lafan1_g1")
ap.add_argument("--out", default="data/lafan1_skeleton")
args = ap.parse_args()

robot = get_robot("g1_retarget")
kin = Kinematics(robot, "cpu")
n = len(robot.tracked_bodies)
os.makedirs(args.out, exist_ok=True)
files = sorted(glob.glob(os.path.join(args.src, "*.csv")))
if not files:
    raise SystemExit(f"no csv files in {args.src} (bash tools/download_data.sh --lafan1)")
frames = 0
for f in files:
    p, quat, j, fps = load_lafan1_csv(f)
    p, R, q = (torch.as_tensor(x, dtype=torch.float32) for x in (p, quat_to_mat(torch.as_tensor(quat)), j))
    z = torch.zeros_like(p)
    with torch.no_grad():
        bp, bR = kin.forward(p, R.float(), z, z, q, torch.zeros_like(q))[:2]
    np.savez(os.path.join(args.out, os.path.basename(f)[:-4] + ".npz"),
             body_pos_w=bp.numpy(), body_quat_w=mat_to_quat(bR).numpy(), fps=np.array(fps),
             nom_body_pos=np.zeros((n, 3), np.float32), nom_body_rot=np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)),
             nom_scale=np.array(1.0), nom_z=np.array(0.0), nom_body_names=np.array(robot.tracked_bodies))  # fmt: skip
    frames += len(p)
print(f"{len(files)} clips, {frames} frames at 30 fps -> {args.out}")
