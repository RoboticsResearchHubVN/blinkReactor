"""Fit ``blinkreactor.skeleton.sources.SOMA_K``: the constant per-joint rotation from SOMA joint frames to the SMPL-X
convention, R_smplx = G K, on BONES-SEED clips that exist both as SOMA BVH and as SONIC's SMPL pkl. Prints the
table (paste it into sources.py) and, as a check, how far the robot targets m_t of the two versions differ.

    python tools/fit_soma_frames.py --bones_seed /path/to/bones-seed --smplx_models /path/to/smplx --n 60
"""

import argparse
import glob
import os

import numpy as np
from scipy.spatial.transform import Rotation as R


def proj_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.ones((*M.shape[:-2], 3))
    D[..., -1] = np.sign(np.linalg.det(U @ Vt))
    return U @ (D[..., None] * Vt)


def smpl_globals(clip):
    from blinkreactor.skeleton.spark import JOINTS, PARENTS

    n = len(clip.trans)
    pose = np.concatenate([clip.root_orient[:, None], clip.pose_body.reshape(n, -1, 3)[:, : len(JOINTS) - 1]], 1).astype(np.float64)
    rots = []
    for i in range(len(JOINTS)):
        loc = R.from_rotvec(pose[:, i])
        rots.append(loc if i == 0 else rots[PARENTS[i]] * loc)
    return np.stack([r.as_matrix() for r in rots], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bones_seed", required=True, help="BONES-SEED root (soma_uniform/bvh, smpl_filtered)")
    ap.add_argument("--smplx_models", required=True)
    ap.add_argument("--n", type=int, default=60, help="paired clips (spread over the dataset)")
    ap.add_argument("--outlier_deg", type=float, default=30.0, help="second pass: frames within this error only")
    a = ap.parse_args()

    from blinkreactor.skeleton import (
        BodyModels,
        convert,
        convert_skeleton,
        robot_skeleton,
    )
    from blinkreactor.skeleton.sources import load_bones_seed, soma_world
    from blinkreactor.skeleton.spark import JOINTS, SkeletonClip

    bvh = sorted(glob.glob(os.path.join(a.bones_seed, "soma_uniform", "bvh", "*", "*.bvh")))
    pkl = lambda f: os.path.join(a.bones_seed, "smpl_filtered", os.path.basename(f)[:-4] + ".pkl")
    pairs = [f for f in bvh[:: max(1, len(bvh) // (4 * a.n))] if os.path.exists(pkl(f))]
    pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, min(a.n, len(pairs))).astype(int)]
    data = []
    for f in pairs:
        G, pos, rest, fps = soma_world(f)
        c = load_bones_seed(pkl(f))
        k = np.clip(np.round(np.arange(len(c.trans)) / c.fps * fps).astype(int), 0, len(G) - 1)
        data.append((f, G[k], smpl_globals(c), pos, rest, fps, c))
    G = np.concatenate([d[1] for d in data])
    Rs = np.concatenate([d[2] for d in data])
    K = proj_so3(np.einsum("tjba,tjbc->jac", G, Rs))
    err = np.degrees(R.from_matrix((np.einsum("tjab,jbc->tjac", G, K).transpose(0, 1, 3, 2) @ Rs).reshape(-1, 3, 3)).magnitude()).reshape(len(G), -1)
    w = (err < a.outlier_deg).astype(float)
    K = proj_so3(np.einsum("tj,tjba,tjbc->jac", w, G, Rs))
    err = np.degrees(R.from_matrix((np.einsum("tjab,jbc->tjac", G, K).transpose(0, 1, 3, 2) @ Rs).reshape(-1, 3, 3)).magnitude()).reshape(len(G), -1)
    print(f"{len(data)} clips, {len(G)} frames; rotation error per joint (deg, median / 95th pct):")
    for j, n in enumerate(JOINTS):
        print(f"  {n:15s} {np.median(err[:, j]):5.1f} {np.percentile(err[:, j], 95):5.1f}")
    q = R.from_matrix(K).as_quat(scalar_first=True)
    print("\n_SOMA_K_QUAT = np.array([")
    for j, n in enumerate(JOINTS):
        print(f"    [{q[j, 0]:.6f}, {q[j, 1]:.6f}, {q[j, 2]:.6f}, {q[j, 3]:.6f}],  # {n}")
    print("])\n")

    # check: robot targets of the two versions (tracked bodies relative to the pelvis, and their rotations)
    bm, robot = BodyModels(a.smplx_models)("neutral"), robot_skeleton()
    dp, dr = [], []
    for f, _, _, pos, rest, fps, c in data:
        G_full = soma_world(f)[0]
        a1 = convert(c, bm, robot, target_fps=50, compact=True)
        a2 = convert_skeleton(SkeletonClip.from_world(G_full, pos[:, 0], rest, K, fps), robot, compact=True)
        T = min(len(a1["body_pos_w"]), len(a2["body_pos_w"]))
        p1 = a1["body_pos_w"][:T] - a1["body_pos_w"][:T, :1]
        p2 = a2["body_pos_w"][:T] - a2["body_pos_w"][:T, :1]
        dp.append(np.linalg.norm(p1 - p2, axis=-1).mean(0))
        q1, q2 = R.from_quat(a1["body_quat_w"][:T].reshape(-1, 4), scalar_first=True), R.from_quat(a2["body_quat_w"][:T].reshape(-1, 4), scalar_first=True)
        dr.append(np.degrees((q1.inv() * q2).magnitude()).reshape(T, -1).mean(0))
    print("m_t, SOMA vs SMPL pkl (mean over clips): body position relative to the pelvis (cm) / rotation (deg)")
    for i, b in enumerate(robot.joint_of_body):
        print(f"  {b:24s} {100 * np.mean([d[i] for d in dp]):5.1f} {np.mean([d[i] for d in dr]):5.1f}")


if __name__ == "__main__":
    main()
