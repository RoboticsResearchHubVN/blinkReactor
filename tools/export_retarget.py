"""Split the trajectories of a retargeting evaluation into one robot motion per clip.

``python -m blinkreactor.evaluate --run_dir <run> --ckpt <ckpt> --record rollout.npz`` plays every clip once from its
first frame with the trained policy (simulated, residual wrench included); this tool cuts the warm-up off each rollout
and writes ``<out_dir>/<clip>.npz`` with the 50 Hz robot motion: root position / quaternion (wxyz), joint positions
(``joint_names`` order), the residual wrench actually applied (heading frame, N and N m), whether the rollout survived
the whole clip, and the learned target offsets p.

    uv run python tools/export_retarget.py rollout.npz --out_dir retargeted/

``--csv_dir`` also writes every clip that survived (and, with ``--max_wrench_pct``, whose mean residual force stays
below that share of the robot's weight) as a motion-tracking reference in the LAFAN1 G1 CSV format read by
InstantTrack (``load_lafan1_csv``: 30 fps rows of root position, root quaternion xyzw, 29 joint angles in the same
joint order), resampled from 50 Hz and named after the source clip (``_retargeted`` dropped); ``<csv_dir>/manifest.txt`` (not .csv, so that motion loaders that glob ``*.csv`` skip it) lists every clip with its verdict.

    uv run python tools/export_retarget.py rollout.npz --out_dir retargeted/ --csv_dir retargeted_csv/ --max_wrench_pct 2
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
parser.add_argument("--csv_dir", type=str, default=None, help="also write InstantTrack / LAFAN1-format CSVs (30 fps)")
parser.add_argument("--csv_fps", type=float, default=30.0)
parser.add_argument("--max_wrench_pct", type=float, default=None,
                    help="with --csv_dir: skip clips whose mean residual force exceeds this % of the robot's weight")
args = parser.parse_args()


def resample(root_p, root_q, q, fps_in, fps_out):
    """Linear interpolation of positions and joint angles, normalized lerp of the (sign-aligned) wxyz quaternions."""
    T = len(root_p)
    t_out = np.arange(0.0, (T - 1) / fps_in + 1e-9, 1.0 / fps_out) * fps_in
    i0 = np.minimum(np.floor(t_out).astype(int), T - 1)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (t_out - i0)[:, None]
    lerp = lambda x: (1 - w) * x[i0] + w * x[i1]  # noqa: E731
    qa, qb = root_q[i0], root_q[i1]
    qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)
    rq = (1 - w) * qa + w * qb
    return lerp(root_p), rq / np.linalg.norm(rq, axis=-1, keepdims=True), lerp(q)


def robot_weight(spec) -> float:
    import mujoco

    return float(sum(mujoco.MjModel.from_xml_path(spec.mjcf_path).body_mass)) * 9.81

spec = get_robot(args.robot)
rc = spec.retarget
weight = robot_weight(spec) if args.csv_dir else None
manifest = []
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
    if args.csv_dir:
        F_pct = 100 * float(np.linalg.norm(out["wrench"][:, :3], axis=-1).mean()) / weight if "wrench" in out else 0.0
        ok = survived and (args.max_wrench_pct is None or F_pct <= args.max_wrench_pct)
        manifest.append(f"{names[c]},{int(survived)},{F_pct:.3f},{int(ok)}")
        if ok:
            p, rq, jq = resample(out["root_pos"], out["root_quat"], out["joint_pos"], 50.0, args.csv_fps)
            rows = np.concatenate((p, rq[:, 1:], rq[:, :1], jq), -1)  # quaternion wxyz -> xyzw
            stem = str(names[c])
            stem = stem[: -len("_retargeted")] if stem.endswith("_retargeted") else stem  # the source clip's name
            cpath = os.path.join(args.csv_dir, f"{stem}.csv")
            os.makedirs(os.path.dirname(cpath), exist_ok=True)
            np.savetxt(cpath, rows, delimiter=",", fmt="%.6f")
print(f"{C} clips written to {args.out_dir} ({n_ok} survived the whole clip)")
if args.csv_dir:
    os.makedirs(args.csv_dir, exist_ok=True)
    open(os.path.join(args.csv_dir, "manifest.txt"), "w").write("clip,survived,mean_force_pct_weight,exported\n" + "\n".join(manifest) + "\n")
    print(f"{sum(m.endswith(',1') for m in manifest)} clips written as CSV to {args.csv_dir}")
