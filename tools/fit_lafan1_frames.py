"""Fit ``blinkreactor.skeleton.sources.LAFAN1_K``: the constant per-joint rotation from LAFAN1 joint frames to the SMPL-X
convention, R_smplx = G K.

LAFAN1's rest pose (all rotations zero) is not a T-pose (every bone lies along its local +x), so the frames cannot be
read off the rest pose. They are fit, as SOMA_K, against paired data: the public G1 retarget of LAFAN1
(tools/download_data.sh --lafan1) has the same clips frame by frame, in the same world up to the converter's 90 deg yaw.
With the targets of blinkreactor.retarget at p = 0, R_g = R_yaw G K nom_rot, so each joint's K is the rotation
Procrustes solution of R_yaw G K nom_rot ~ R_G1(body) over all frames (a second pass drops frames beyond
--outlier_deg). Only constant frame offsets are fit: 3 parameters per joint, the motion itself comes from the BVH.
Joints without a tracked body follow the robot body they are rigid to at p = 0 (spine, neck, head, collars -> torso;
toes -> ankle). Prints the table (paste it into sources.py) and, as a check, how far the converted m_t of every
paired clip is from the G1 retarget.

    uv run python tools/fit_lafan1_frames.py
"""

import argparse
import glob
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from blinkreactor.g1.g1_constants import load_lafan1_csv
from blinkreactor.kinematics import Kinematics
from blinkreactor.robot import get_robot
from blinkreactor.rotations import quat_to_mat
from blinkreactor.skeleton import SkeletonClip, convert_skeleton, robot_skeleton
from blinkreactor.skeleton.sources import lafan1_world
from blinkreactor.skeleton.spark import _R_UPRIGHT, _R_YAW, JOINTS

EXTRA = {"spine1": "torso_link", "spine2": "torso_link", "neck": "torso_link", "head": "torso_link",
         "left_collar": "torso_link", "right_collar": "torso_link",
         "left_foot": "left_ankle_roll_link", "right_foot": "right_ankle_roll_link"}  # fmt: skip


def proj_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.ones((*M.shape[:-2], 3))
    D[..., -1] = np.sign(np.linalg.det(U @ Vt))
    return U @ (D[..., None] * Vt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh", default="data/lafan1_bvh")
    ap.add_argument("--g1", default="data/lafan1_g1")
    ap.add_argument("--outlier_deg", type=float, default=30.0)
    a = ap.parse_args()

    spec, robot = get_robot("g1_retarget"), robot_skeleton()
    kin = Kinematics(spec, "cpu")
    body_of = {j: b for b, j in robot.joint_of_body.items()} | EXTRA
    bodies = list(spec.tracked_bodies)
    Y = _R_YAW.as_matrix()
    R_LiBi = (_R_YAW * _R_UPRIGHT).as_matrix().T
    N = np.stack([R_LiBi @ robot.body_rot[body_of[j]] for j in JOINTS])  # (22, 3, 3) nom_rot of each joint's body

    pairs = [f for f in sorted(glob.glob(os.path.join(a.g1, "*.csv"))) if os.path.exists(os.path.join(a.bvh, os.path.basename(f)[:-4] + ".bvh"))]
    Gs, Rr, clips = [], [], []
    for f in pairs:
        G, pos, rest, fps = lafan1_world(os.path.join(a.bvh, os.path.basename(f)[:-4] + ".bvh"))
        p, quat, q, _ = load_lafan1_csv(f)
        T = min(len(G), len(p))
        pt, qt = torch.as_tensor(p[:T], dtype=torch.float32), torch.as_tensor(q[:T], dtype=torch.float32)
        Rt = quat_to_mat(torch.as_tensor(quat[:T], dtype=torch.float32))
        z = torch.zeros_like(pt)
        with torch.no_grad():
            bp, bR = kin.forward(pt, Rt, z, z, qt, torch.zeros_like(qt))[:2]
        bR = bR.double().numpy()
        Gs.append(np.einsum("ab,tjbc->tjac", Y, G[:T]))
        Rr.append(np.stack([bR[:, bodies.index(body_of[j])] for j in JOINTS], 1))
        clips.append((f, G, pos, rest, fps, bp.numpy(), bR))
    G, Rb = np.concatenate(Gs), np.concatenate(Rr)
    M = np.einsum("tjba,tjbc,jdc->tjad", G, Rb, N)  # (Y G)^T R_G1 N^T per frame

    def fit(w):
        K = proj_so3(np.einsum("tj,tjab->jab", w, M))
        E = np.einsum("tjab,jbc,jcd->tjad", G, K, N).transpose(0, 1, 3, 2) @ Rb
        return K, np.degrees(R.from_matrix(E.reshape(-1, 3, 3)).magnitude()).reshape(len(G), -1)

    K, err = fit(np.ones(G.shape[:2]))
    K, err = fit((err < a.outlier_deg).astype(float))
    print(f"{len(pairs)} paired clips, {len(G)} frames; rotation error per joint vs the G1 retarget (deg, median / 95th pct):")
    for j, n in enumerate(JOINTS):
        print(f"  {n:15s} -> {body_of[n]:24s} {np.median(err[:, j]):5.1f} {np.percentile(err[:, j], 95):5.1f}")
    q = R.from_matrix(K).as_quat(scalar_first=True)
    print("\n_LAFAN1_K_QUAT = np.array([")
    for j, n in enumerate(JOINTS):
        print(f"    [{q[j, 0]:.6f}, {q[j, 1]:.6f}, {q[j, 2]:.6f}, {q[j, 3]:.6f}],  # {n}")
    print("])\n")

    # check: converted m_t (tracked bodies relative to the pelvis, and their rotations) vs the G1 retarget
    dp, dr = [], []
    for f, Gc, pos, rest, fps, bp, bR in clips:
        arr = convert_skeleton(SkeletonClip.from_world(Gc, pos[:, 0], rest, K, fps), robot, output_fps=30, compact=True)
        T = min(len(arr["body_pos_w"]), len(bp))
        m = arr["body_pos_w"][:T] - arr["body_pos_w"][:T, :1]
        g = bp[:T] - bp[:T, :1]
        dp.append(np.linalg.norm(m - g, axis=-1).mean(0))
        Rm = R.from_quat(arr["body_quat_w"][:T].reshape(-1, 4), scalar_first=True).as_matrix().reshape(T, -1, 3, 3)
        Rg = Rm @ arr["nom_body_rot"][None]
        dr.append(np.degrees(R.from_matrix((Rg.transpose(0, 1, 3, 2) @ bR[:T]).reshape(-1, 3, 3)).magnitude()).reshape(T, -1).mean(0))
    print("targets at p = 0 vs the G1 retarget (mean over clips): position relative to the pelvis (cm) / rotation (deg)")
    for i, b in enumerate(bodies):
        print(f"  {b:24s} {100 * np.mean([d[i] for d in dp]):5.1f} {np.mean([d[i] for d in dr]):5.1f}")


if __name__ == "__main__":
    main()
