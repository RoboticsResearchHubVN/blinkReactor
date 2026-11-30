"""Split the trajectories of a retargeting evaluation into one robot motion per clip.

``python -m blinkreactor.evaluate --run_dir <run> --ckpt <ckpt> --record rollout.npz`` plays every clip once from its
first frame with the trained policy (simulated, residual wrench included); this tool cuts the warm-up off each rollout
and writes ``<out_dir>/<clip>.npz`` with the 50 Hz robot motion: root position / quaternion (wxyz), joint positions
(``joint_names`` order), the residual wrench actually applied (heading frame, N and N m), whether the rollout survived
the whole clip, and the learned target offsets p.

    uv run python tools/export_retarget.py rollout.npz --out_dir retargeted/
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from blinkreactor.robot import get_robot

parser = argparse.ArgumentParser()
parser.add_argument("record", type=str, help="npz of evaluate.py --record (retargeting run)")
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--robot", type=str, default="g1_retarget")
args = parser.parse_args()

rc = get_robot(args.robot).retarget
with np.load(args.record, allow_pickle=False) as z:
    d = {k: z[k] for k in z.files}  # NpzFile decompresses on every access
assert "ref_body_p" in d, "not the record of a retargeting run"
names, f, alive, ep = d["names"], d["f"], d["alive"], d["ep_step"]  # (T, N) per rollout step; world i plays clip i % C
C, J = len(names), d["q"].shape[-1]
os.makedirs(args.out_dir, exist_ok=True)
n_ok = 0
for c in range(C):
    # steps after the warm-up while the clip plays (frame f is the reference of the state recorded at that step)
    run = ep[:, c] >= rc.warmup_steps
    new = np.concatenate(([True], (f[1:, c] != f[:-1, c]) | ~run[:-1]))  # finished clips keep stepping on their last frame
    keep = run & new
    idx = np.nonzero(keep)[0]
    survived = bool(alive[idx, c].all()) and len(idx) > 0
    n_ok += survived
    out = {
        "fps": np.float32(50.0),
        "root_pos": d["root_p"][idx, c],
        "root_quat": d["root_quat"][idx, c],
        "joint_pos": d["q"][idx, c],
        "joint_names": d["joint_names"],
        "frame": f[idx, c] - d["clip_start"][c],
        "alive": alive[idx, c],
        "survived": np.bool_(survived),
        "p_body_pos": d["p_body_pos"],
        "p_body_ori": d["p_body_ori"],
        "p_z": d["p_z"][c],
    }
    if "a" in d:
        w = d["a"][idx, c, J : J + 6]
        w = np.sign(w) * np.clip(np.abs(w) - rc.deadband, 0.0, None)
        out["wrench"] = np.concatenate((w[:, :3] * rc.force_scale, w[:, 3:] * rc.torque_scale), -1)
    path = os.path.join(args.out_dir, f"{names[c]}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
print(f"{C} clips written to {args.out_dir} ({n_ok} survived the whole clip)")
