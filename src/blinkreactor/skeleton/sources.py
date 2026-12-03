"""Motion datasets -> ``spark.SmplxClip`` (SMPL-X parameters in a Z-up world).

* AMASS (https://amass.is.tue.mpg.de), SMPL-X stage-II files ``*_stageii.npz``: root_orient, pose_body, trans,
  betas, gender, mocap_frame_rate. Used as is.
* BONES-SEED (https://huggingface.co/datasets/bones-studio/seed) in SONIC's SMPL version (``smpl_filtered/*.pkl``,
  joblib): pose_aa (T, 72) SMPL axis-angles, transl (T, 3), fps (50), Y-up, no body shape. As in the reference
  converter: rotated +90 deg about x into Z-up (root orientation R_x R_root, translation R_x t), SMPL
  joints 1..21 = the SMPL-X body joints, neutral SMPL-X with betas = 0, 50 fps in and out.
* LAFAN1 (https://github.com/ubisoft/ubisoft-laforge-animation-dataset, CC BY-NC-ND 4.0; ``lafan1/*.bvh``, 30 fps,
  Y-up, cm, one 22-joint rig): -> ``spark.SkeletonClip`` through ``LAFAN1_JOINTS`` and ``LAFAN1_K``. No registration.
* BONES-SEED in NVIDIA's SOMA rig (``soma_uniform/bvh/<date>/*.bvh``, 120 fps, Y-up, cm): -> ``spark.SkeletonClip``
  through the SOMA -> SMPL-X joint map and the per-joint frame correction ``SOMA_K`` (fit by tools/fit_soma_frames.py
  on clips that exist in both versions).
"""

from __future__ import annotations

import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from .spark import JOINTS, SkeletonClip, SmplxClip

_R_X = R.from_euler("x", 90.0, degrees=True)


def load_amass(path: str) -> SmplxClip:
    d = np.load(path, allow_pickle=True)
    return SmplxClip(
        root_orient=d["root_orient"],
        pose_body=d["pose_body"],
        trans=d["trans"],
        betas=d["betas"],
        gender=str(d["gender"]),
        fps=float(np.asarray(d["mocap_frame_rate"]).item()),
    )


def load_bones_seed(path: str) -> SmplxClip:
    import joblib  # SONIC's pkl files are joblib dumps (optional dependency: pip install joblib)

    d = joblib.load(path)
    pose = np.asarray(d["pose_aa"], dtype=np.float64).reshape(-1, 24, 3)
    T = len(pose)
    return SmplxClip(
        root_orient=(_R_X * R.from_rotvec(pose[:, 0])).as_rotvec().astype(np.float32),
        pose_body=pose[:, 1:22].reshape(T, 63).astype(np.float32),
        trans=_R_X.apply(np.asarray(d["transl"], dtype=np.float64)).astype(np.float32),
        betas=np.zeros(16, dtype=np.float32),
        gender="neutral",
        fps=float(d["fps"]),
    )


# ---------------------------------------------------------------- BVH / SOMA

# SMPL-X body joint -> SOMA joint (soma_base_skel_minimal.bvh)
SOMA_JOINTS = {
    "pelvis": "Hips", "left_hip": "LeftLeg", "right_hip": "RightLeg", "spine1": "Spine1", "left_knee": "LeftShin",
    "right_knee": "RightShin", "spine2": "Spine2", "left_ankle": "LeftFoot", "right_ankle": "RightFoot",
    "spine3": "Chest", "left_foot": "LeftToeBase", "right_foot": "RightToeBase", "neck": "Neck1",
    "left_collar": "LeftShoulder", "right_collar": "RightShoulder", "head": "Head", "left_shoulder": "LeftArm",
    "right_shoulder": "RightArm", "left_elbow": "LeftForeArm", "right_elbow": "RightForeArm", "left_wrist": "LeftHand",
    "right_wrist": "RightHand",
}  # fmt: skip
Y_UP_TO_Z_UP = R.from_euler("x", 90.0, degrees=True).as_matrix()
"""BVH (Y up) -> Z-up world, as Blender's BVH importer (forward -Z, up Y)."""
# fit by tools/fit_soma_frames.py (60 paired clips; robot targets of the two versions within 1.3-4.2 cm, 2.5-8.9 deg)
_SOMA_K_QUAT = np.array([
    [0.708520, -0.002423, 0.004150, -0.705675],  # pelvis
    [-0.014701, 0.711097, -0.698092, -0.082418],  # left_hip
    [0.709891, 0.030257, 0.107644, -0.695379],  # right_hip
    [0.713097, 0.108027, -0.051834, -0.690750],  # spine1
    [-0.013105, 0.701146, -0.696868, -0.150326],  # left_knee
    [-0.701059, -0.004849, -0.124764, 0.702087],  # right_knee
    [0.711480, 0.119910, -0.086673, -0.686954],  # spine2
    [-0.403460, 0.603369, -0.539484, 0.426758],  # left_ankle
    [0.603438, 0.418831, -0.422812, -0.530729],  # right_ankle
    [-0.704940, -0.052092, 0.015937, 0.707172],  # spine3
    [-0.413229, 0.601398, -0.599291, 0.329259],  # left_foot
    [-0.601815, -0.409045, 0.323578, 0.604812],  # right_foot
    [-0.648677, 0.309855, -0.211129, 0.662293],  # neck
    [0.993382, 0.068009, -0.066859, 0.064000],  # left_collar
    [0.022337, 0.991067, 0.058884, 0.117557],  # right_collar
    [-0.692610, -0.141433, 0.139133, 0.693491],  # head
    [0.994153, 0.093483, -0.025282, 0.047760],  # left_shoulder
    [-0.113346, 0.992308, 0.047508, 0.014879],  # right_shoulder
    [0.993203, 0.113014, 0.011150, -0.025519],  # left_elbow
    [-0.086564, 0.995674, -0.018262, -0.028397],  # right_elbow
    [0.994284, 0.086293, 0.048233, -0.040337],  # left_wrist
    [-0.081282, 0.993523, -0.021155, -0.076537],  # right_wrist
])
SOMA_K = R.from_quat(_SOMA_K_QUAT, scalar_first=True).as_matrix()
"""SOMA joint frame -> SMPL-X convention (R_smplx = G K), spark.JOINTS order."""


def parse_bvh(path: str):
    """BVH file -> (names, parents (J,), offsets (J, 3), channels per joint, motion (T, C), fps)."""
    with open(path) as fh:
        toks = fh.read().split()
    names, parents, offsets, chans, stack, last, i = [], [], [], [], [], -1, 0
    while toks[i] != "MOTION":
        t = toks[i]
        if t in ("ROOT", "JOINT"):
            names.append(toks[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            chans.append([])
            last, i = len(names) - 1, i + 2
        elif t == "End":  # End Site { OFFSET x y z }
            i += 2
            while toks[i] != "}":
                i += 1
            i += 1
        elif t == "{":
            stack.append(last)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            offsets[last] = [float(x) for x in toks[i + 1 : i + 4]]
            i += 4
        elif t == "CHANNELS":
            k = int(toks[i + 1])
            chans[last] = toks[i + 2 : i + 2 + k]
            i += 2 + k
        else:
            i += 1
    nf, ft = int(toks[i + 2]), float(toks[i + 5])
    motion = np.asarray(toks[i + 6 :], dtype=np.float64).reshape(nf, -1)
    return names, np.asarray(parents), np.asarray(offsets), chans, motion, 1.0 / ft


def bvh_fk(names, parents, offsets, chans, motion):
    """Global joint rotations (T, J, 3, 3) and positions (T, J, 3) in the BVH frame; rest = all rotations zero."""
    T, J = len(motion), len(names)
    Rg, P, c = np.zeros((T, J, 3, 3)), np.zeros((T, J, 3)), 0
    for j in range(J):
        loc = np.broadcast_to(offsets[j], (T, 3)).copy()
        axes, cols = "", []
        for k, ch in enumerate(chans[j]):
            if ch.endswith("position"):
                loc[:, "XYZ".index(ch[0])] = motion[:, c + k]
            else:
                axes, cols = axes + ch[0], cols + [c + k]
        c += len(chans[j])
        Rl = R.from_euler(axes, motion[:, cols], degrees=True).as_matrix() if axes else np.broadcast_to(np.eye(3), (T, 3, 3))
        if parents[j] < 0:
            Rg[:, j], P[:, j] = Rl, loc
        else:
            Rp = Rg[:, parents[j]]
            Rg[:, j], P[:, j] = Rp @ Rl, P[:, parents[j]] + np.einsum("tij,tj->ti", Rp, loc)
    return Rg, P


def bvh_world(path: str, joint_map: dict[str, str], scale: float):
    """BVH file (Y up) -> (G (T, 22, 3, 3) world rotations relative to the rig's rest pose, joint positions (T, 22, 3)
    and rest positions (22, 3), meters, Z-up), in spark.JOINTS order through ``joint_map`` (SMPL-X joint -> BVH joint),
    and the fps. ``scale``: BVH units -> meters."""
    names, parents, offsets, chans, motion, fps = parse_bvh(path)
    Rg, P = bvh_fk(names, parents, offsets, chans, motion)
    Rest = np.zeros((len(names), 3))
    for j in range(len(names)):
        Rest[j] = offsets[j] + (Rest[parents[j]] if parents[j] >= 0 else 0.0)
    k = [names.index(joint_map[n]) for n in JOINTS]
    A = Y_UP_TO_Z_UP
    G = A @ Rg[:, k] @ A.T
    return G, P[:, k] @ A.T * scale, Rest[k] @ A.T * scale, fps


def soma_world(path: str):
    """SOMA BVH (cm) -> ``bvh_world`` arrays."""
    return bvh_world(path, SOMA_JOINTS, 0.01)


def smplx_to_skeleton(clip: SmplxClip, body_model) -> SkeletonClip:
    """SMPL-X parameters -> ``SkeletonClip`` (global rotations by forward kinematics, no resampling)."""
    from .spark import PARENTS

    n = len(clip.root_orient)
    pose = np.concatenate([np.asarray(clip.root_orient)[:, None], np.asarray(clip.pose_body).reshape(n, -1, 3)[:, : len(JOINTS) - 1]], 1)
    rots = []
    for i in range(len(JOINTS)):
        loc = R.from_rotvec(pose[:, i].astype(np.float64))
        rots.append(loc if i == 0 else rots[PARENTS[i]] * loc)
    J = body_model.rest_joints(np.asarray(clip.betas, dtype=np.float32))
    return SkeletonClip(np.stack([r.as_matrix() for r in rots], 1), J[0] + np.asarray(clip.trans, dtype=np.float64), J, clip.fps,
                        calib_key=b"smplx" + J.tobytes())  # fmt: skip


def load_soma_bvh(path: str) -> SkeletonClip:
    G, pos, rest, fps = soma_world(path)
    return SkeletonClip.from_world(G, pos[:, 0], rest, SOMA_K, fps, calib_key=b"soma_uniform")


# ---------------------------------------------------------------- LAFAN1 (Ubisoft La Forge, BVH)

# SMPL-X body joint -> LAFAN1 joint (the 22 joints of every LAFAN1 file, one actor rig)
LAFAN1_JOINTS = {
    "pelvis": "Hips", "left_hip": "LeftUpLeg", "right_hip": "RightUpLeg", "spine1": "Spine", "left_knee": "LeftLeg",
    "right_knee": "RightLeg", "spine2": "Spine1", "left_ankle": "LeftFoot", "right_ankle": "RightFoot",
    "spine3": "Spine2", "left_foot": "LeftToe", "right_foot": "RightToe", "neck": "Neck",
    "left_collar": "LeftShoulder", "right_collar": "RightShoulder", "head": "Head", "left_shoulder": "LeftArm",
    "right_shoulder": "RightArm", "left_elbow": "LeftForeArm", "right_elbow": "RightForeArm", "left_wrist": "LeftHand",
    "right_wrist": "RightHand",
}  # fmt: skip
# fit by tools/fit_lafan1_frames.py against the public G1 retarget of the same 40 clips (frame-paired; targets at p = 0
# within 0.3-9 deg of it for the pelvis, legs, torso and wrists, 11-18 deg for shoulders and elbows)
_LAFAN1_K_QUAT = np.array([
    [0.707981, 0.029861, -0.021315, -0.705278],  # pelvis
    [0.710940, -0.001458, 0.009848, 0.703182],  # left_hip
    [0.717734, 0.029462, -0.020871, 0.695381],  # right_hip
    [0.707077, 0.029024, -0.028487, -0.705966],  # spine1
    [0.714981, 0.002228, 0.005639, 0.699118],  # left_knee
    [0.687308, 0.011713, -0.003596, 0.726263],  # right_knee
    [0.706411, -0.031363, 0.031365, -0.706411],  # spine2
    [0.582655, 0.401568, 0.393340, 0.586975],  # left_ankle
    [0.582482, 0.387986, 0.407639, 0.586525],  # right_ankle
    [-0.700890, 0.089551, -0.089022, 0.702004],  # spine3
    [0.499272, 0.503820, 0.494904, 0.501958],  # left_foot
    [0.496413, 0.490365, 0.508948, 0.504071],  # right_foot
    [0.700472, -0.103770, 0.105632, -0.698149],  # neck
    [0.111283, 0.991280, -0.069877, -0.009873],  # left_collar
    [0.010130, -0.097692, 0.988692, 0.113325],  # right_collar
    [0.711997, 0.011884, -0.001237, -0.702081],  # head
    [0.141550, 0.986208, 0.082229, 0.024397],  # left_shoulder
    [0.027983, 0.087391, 0.984886, 0.146901],  # right_shoulder
    [0.197839, 0.979737, 0.004978, -0.030837],  # left_elbow
    [-0.027292, 0.003674, 0.979869, 0.197735],  # right_elbow
    [0.000062, 1.000000, 0.000009, -0.000361],  # left_wrist
    [-0.000363, -0.000102, 1.000000, 0.000159],  # right_wrist
])
LAFAN1_K = R.from_quat(_LAFAN1_K_QUAT, scalar_first=True).as_matrix()
"""LAFAN1 joint frame -> SMPL-X convention (R_smplx = G K), spark.JOINTS order."""


def lafan1_world(path: str):
    """LAFAN1 BVH (cm) -> ``bvh_world`` arrays."""
    return bvh_world(path, LAFAN1_JOINTS, 0.01)


def load_lafan1_bvh(path: str) -> SkeletonClip:
    G, pos, rest, fps = lafan1_world(path)
    return SkeletonClip.from_world(G, pos[:, 0], rest, LAFAN1_K, fps, calib_key=b"lafan1")


# dataset name -> (file pattern, loader, output name of a source file relative to the source root, conversion fps)
AMASS_EXCLUDE = ("BMLrub", "EKUT", "crawl", "_lie", "upstairs", "downstairs")
"""Default AMASS exclusions (subsets without SMPL-X stage-II fits or with ground contact / stairs)."""
LAFAN1_EXCLUDE = ("ground", "fallAndGetUp", "obstacles")
"""Default LAFAN1 exclusions: lying / sitting on the floor and climbing onto obstacles (the task assumes flat ground)."""


def find_clips(dataset: str, root: str, exclude: tuple[str, ...] | None = None) -> list[tuple[str, str]]:
    """(source file, output path relative to the output root) of every clip of ``dataset`` under ``root``."""
    out = []
    if dataset == "amass":
        exclude = AMASS_EXCLUDE if exclude is None else exclude
        for dp, _, fs in os.walk(root):
            for f in fs:
                if not f.endswith(".npz") or f.endswith("_stagei.npz") or f == "shape.npz":
                    continue
                p = os.path.join(dp, f)
                if any(x in p for x in exclude):
                    continue
                rel = os.path.relpath(p, root)[:-4]
                out.append((p, rel + "_retargeted.npz"))
    elif dataset in ("bones_seed_soma", "lafan1"):
        exclude = (LAFAN1_EXCLUDE if dataset == "lafan1" else ()) if exclude is None else exclude
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f.endswith(".bvh") and not any(x in f for x in exclude):
                    out.append((os.path.join(dp, f), f[:-4] + "_retargeted.npz"))
    elif dataset == "bones_seed":
        exclude = () if exclude is None else exclude
        for f in os.listdir(root):
            if f.endswith(".pkl") and not any(x in f for x in exclude):
                out.append((os.path.join(root, f), f[:-4] + "_retargeted.npz"))
    else:
        raise ValueError(f"unknown dataset {dataset!r} (amass, bones_seed, bones_seed_soma, lafan1)")
    return sorted(out)


LOADERS = {"amass": load_amass, "bones_seed": load_bones_seed, "bones_seed_soma": load_soma_bvh, "lafan1": load_lafan1_bvh}
TARGET_FPS = {"amass": 30, "bones_seed": 50, "bones_seed_soma": 50, "lafan1": 30}
"""First resampling rate (as the reference converter: 30 for AMASS; the clip's own 50 fps for BONES-SEED)."""
