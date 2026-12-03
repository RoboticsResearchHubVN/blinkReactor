"""Human motion -> calibrated task-space skeleton of a robot (the motion files of the retargeting task).

SPARK human-URDF calibration (the human skeleton's links are refit to the robot's in a shared T-pose) followed by
forward kinematics of every frame on the calibrated links; the result is ReActor's task-space reference m_t plus the
nominal constants (nom_body_rot, nom_scale, nom_z) that ``blinkreactor.retarget.SkeletonMotionLib`` turns into the
targets g_t(p). This is an independent reimplementation of the SPARK calibration (Wang et al., arXiv:2603.11480),
vectorized over frames; its output matches a reference converter built on GMR's ``HumanURDF`` calibration (in
batch mode) to float tolerance:

* The SMPL-X rest skeleton comes from the body-model file in closed form (no mesh evaluation, no ``smplx`` / torch):
  J(betas) = J_regressor (v_template + shapedirs betas). Only the pelvis position and the 22 body-joint rotations
  of each frame matter; the pelvis is the root, so its position is J_0 + trans.
* The calibrated forward kinematics telescopes: link rotation R_src[i] R_LiBi[i] and
  p[i] = p[parent] + R_src[parent] R_LiBi[parent] offset[i], 22 batched steps for all frames.

Input of ``convert``: SMPL-X-style parameters in a Z-up world (``SmplxClip``); see ``sources.py`` for AMASS and
BONES-SEED.
"""

from __future__ import annotations

import dataclasses
import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

# the 22 SMPL-X body joints and their parents (smplx JOINT_NAMES order)
JOINTS = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
    "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)  # fmt: skip
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
IDX = {n: i for i, n in enumerate(JOINTS)}
YAW_CORRECTION_DEG = 90.0  # reference converter: every frame (and the rest pose) is turned 90 deg about world z
_R_YAW = R.from_euler("z", YAW_CORRECTION_DEG, degrees=True)
_R_UPRIGHT = R.from_euler("x", 90.0, degrees=True)  # SMPL-X rest pose (body Y up) standing in a Z-up world

# SPARK calibration groups (GMR HumanURDF.default_smplx_calibration_groups)
LEG = ("left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle")
ARM = ("left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist")
TORSO = ("spine1", "spine2", "spine3", "neck", "head", "left_collar", "right_collar")
TORSO_FIT_REFS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
STANCE_FOOT = "left_ankle"


# ---------------------------------------------------------------- SMPL-X body model


class SmplxBodyModel:
    """The rest-joint regression of one SMPL-X body model file (SMPLX_{NEUTRAL,MALE,FEMALE}.npz, from
    https://smpl-x.is.tue.mpg.de; not redistributed)."""

    def __init__(self, path: str):
        m = np.load(path, allow_pickle=True)
        Jr = np.asarray(m["J_regressor"], dtype=np.float64)[: len(JOINTS)]
        self.J_template = Jr @ np.asarray(m["v_template"], dtype=np.float64)  # (22, 3)
        sd = np.asarray(m["shapedirs"], dtype=np.float64)
        self.n_shape = min(sd.shape[-1], 300)  # SMPL-X: 300 shape + 100 expression components
        self.J_shapedirs = np.einsum("jv,vcb->jcb", Jr, sd[..., : self.n_shape])  # (22, 3, n_shape)

    def rest_joints(self, betas: np.ndarray) -> np.ndarray:
        b = np.asarray(betas, dtype=np.float64).reshape(-1)[: self.n_shape]
        return self.J_template + self.J_shapedirs[..., : len(b)] @ b


class BodyModels:
    """SMPL-X body models by gender, loaded on first use from ``model_dir`` (SMPLX_<GENDER>.npz, or smplx/...)."""

    def __init__(self, model_dir: str):
        self.dir, self.models = model_dir, {}

    def __call__(self, gender: str) -> SmplxBodyModel:
        g = gender.lower() if gender.lower() in ("male", "female") else "neutral"
        if g not in self.models:
            for p in (os.path.join(self.dir, f"SMPLX_{g.upper()}.npz"), os.path.join(self.dir, "smplx", f"SMPLX_{g.upper()}.npz")):
                if os.path.exists(p):
                    self.models[g] = SmplxBodyModel(p)
                    break
            else:
                raise FileNotFoundError(f"SMPLX_{g.upper()}.npz not found in {self.dir} (download it from https://smpl-x.is.tue.mpg.de)")
        return self.models[g]


# ---------------------------------------------------------------- robot side


@dataclasses.dataclass
class RobotSkeleton:
    """The robot's tracked bodies in its calibration T-pose and the npz layout of the motion files."""

    joint_of_body: dict[str, str]
    """Tracked robot body -> SMPL-X joint, in the npz nom_body_names order (the first one is the root)."""
    body_pos: dict[str, np.ndarray]
    body_rot: dict[str, np.ndarray]
    num_bodies: int
    """Bodies in the npz body arrays (GMR's robot model; the untracked ones stay at the origin / identity)."""
    body_index: dict[str, int]
    num_dofs: int
    ankle_height: float = 0.0
    """Height of the stance ankle body (STANCE_FOOT) above its lowest contact geom, foot flat (nom_z "stance")."""

    @classmethod
    def from_mjcf(cls, mjcf_path: str, joint_of_body: dict[str, str], body_index: dict[str, int], num_bodies: int):
        """T-pose of the reference converter: all joints 0, shoulder roll +-90 deg, elbows 90 deg."""
        model = mujoco.MjModel.from_xml_path(mjcf_path)
        data = mujoco.MjData(model)
        data.qpos[:] = 0.0
        data.qpos[3] = 1.0
        for j in range(model.njnt):
            name, adr = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "", model.jnt_qposadr[j]
            if "left_shoulder_roll" in name:
                data.qpos[adr] = np.pi / 2
            elif "right_shoulder_roll" in name:
                data.qpos[adr] = -np.pi / 2
            elif "left_elbow" in name or "right_elbow" in name:
                data.qpos[adr] = np.pi / 2
        mujoco.mj_kinematics(model, data)
        bid = lambda b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
        ankle = bid({j: b for b, j in joint_of_body.items()}[STANCE_FOOT])
        low = [data.geom_xpos[g][2] - model.geom_rbound[g] * (model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)
               for g in range(model.ngeom) if model.geom_bodyid[g] == ankle and model.geom_contype[g]]  # fmt: skip
        return cls(
            joint_of_body=dict(joint_of_body),
            body_pos={b: data.xpos[bid(b)].copy() for b in joint_of_body},
            body_rot={b: data.xmat[bid(b)].reshape(3, 3).copy() for b in joint_of_body},
            num_bodies=num_bodies,
            body_index=dict(body_index),
            num_dofs=model.nq - 7,
            ankle_height=float(data.xpos[ankle][2] - min(low)) if low else 0.0,
        )


# ---------------------------------------------------------------- SPARK calibration


@dataclasses.dataclass
class Calibration:
    offsets: np.ndarray
    """Calibrated link offsets (22, 3) in the rest frame."""
    s_root: float
    R_LiBi: np.ndarray
    """(22, 3, 3) bone -> link rotations, (R_rest)^T."""
    nom_rot: np.ndarray
    """(n_tracked, 3, 3) R_LiBi @ R_robot_rest per tracked body."""


def calibrate(rest_joints: np.ndarray, robot: RobotSkeleton, exact_link_calib: bool = True) -> Calibration:
    """SPARK calibration of one subject (same result as GMR HumanURDF.calibrate_to_robot with the default SMPL-X groups, then
    optionally human_urdf_exact.match_mapped_links_to_robot)."""
    # rest frame (get_smplx_rest_frame): zero body pose, upright root, at the origin; then the yaw correction
    J = np.asarray(rest_joints, dtype=np.float64)
    rest_rot = _R_YAW * _R_UPRIGHT
    pos = _R_YAW.apply(_R_UPRIGHT.apply(J - J[0]) + J[0])
    R_rest = rest_rot.as_matrix()
    R_LiBi = np.broadcast_to(R_rest.T, (len(JOINTS), 3, 3)).copy()
    link = np.zeros((len(JOINTS), 3))
    for i in range(1, len(JOINTS)):
        link[i] = pos[i] - pos[PARENTS[i]]
    cal = link.copy()
    robot_of = {j: b for b, j in robot.joint_of_body.items()}
    rp = {j: np.asarray(robot.body_pos[b], dtype=np.float64) for j, b in robot_of.items()}

    def robot_offset(i):
        n, p = JOINTS[i], JOINTS[PARENTS[i]]
        return rp[n] - rp[p] if n in rp and p in rp else None

    for n in LEG:  # direct offset copy
        o = robot_offset(IDX[n])
        if o is not None:
            cal[IDX[n]] = o
    for n in ARM:  # length scaling, human direction kept
        i, o = IDX[n], robot_offset(IDX[n])
        if o is not None and np.linalg.norm(link[i]) > 1e-8 and np.linalg.norm(o) > 1e-8:
            cal[i] = link[i] * (np.linalg.norm(o) / np.linalg.norm(link[i]))
    # torso: affine M = [[1, 0, kx], [0, sy, 0], [0, 0, sz]] fit (lstsq) on the long-range pelvis -> ref vectors
    rows, tgt = [], []
    for n in TORSO_FIT_REFS:
        if n not in rp:
            continue
        h, r = pos[IDX[n]] - pos[0], rp[n] - rp["pelvis"]
        rows += [[h[2], 0, 0], [0, h[1], 0], [0, 0, h[2]]]
        tgt += [r[0] - h[0], r[1], r[2]]
    if len(rows) >= 3:
        kx, sy, sz = np.linalg.lstsq(np.asarray(rows, dtype=float), np.asarray(tgt, dtype=float), rcond=None)[0]
        M = np.array([[1.0, 0.0, kx], [0.0, sy, 0.0], [0.0, 0.0, sz]])
        for n in TORSO:
            cal[IDX[n]] = M @ link[IDX[n]]
    # root scale: the stance ankle stays on the ground (ratio of the calibrated / original root -> ankle chains)
    chain, i = [], IDX[STANCE_FOOT]
    while i != 0:
        chain.append(i)
        i = PARENTS[i]
    c, o = np.linalg.norm(cal[chain].sum(0)), np.linalg.norm(link[chain].sum(0))
    s_root = float(c / o) if o > 1e-8 and c > 1e-6 else 1.0
    if exact_link_calib:  # every mapped joint on its robot body: rigid to the nearest mapped ancestor
        mapped = {IDX[j] for j in rp}
        for i in range(1, len(JOINTS)):
            if i not in mapped:
                continue
            a = PARENTS[i]
            while a not in mapped:
                cal[a] = 0.0
                a = PARENTS[a]
            cal[i] = rp[JOINTS[i]] - rp[JOINTS[a]]
    nom_rot = np.stack([R_LiBi[IDX[j]] @ robot.body_rot[b] for b, j in robot.joint_of_body.items()]).astype(np.float32)
    return Calibration(cal, s_root, R_LiBi, nom_rot)


# ---------------------------------------------------------------- motion


@dataclasses.dataclass
class SmplxClip:
    """SMPL-X parameters of one clip in a Z-up world (AMASS convention)."""

    root_orient: np.ndarray  # (n, 3) axis-angle
    pose_body: np.ndarray  # (n, 63) axis-angle of the 21 body joints
    trans: np.ndarray  # (n, 3)
    betas: np.ndarray
    gender: str
    fps: float


def _slerp_rotvec(r1, r2, t):
    """Quaternion slerp with the same conventions as GMR's utils.smpl.slerp, vectorized (rotation vectors in and out)."""
    sh = r1.shape
    q1 = R.from_rotvec(r1.reshape(-1, 3)).as_quat()
    q2 = R.from_rotvec(r2.reshape(-1, 3)).as_quat()
    t = np.broadcast_to(t, sh[:-1]).reshape(-1, 1)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    q2 = q2 / np.linalg.norm(q2, axis=-1, keepdims=True)
    dot = (q1 * q2).sum(-1, keepdims=True)
    q2 = np.where(dot < 0.0, -q2, q2)
    dot = np.abs(dot)
    close = dot > 0.9995
    th0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin0 = np.where(close, 1.0, np.sin(th0))
    th = th0 * t
    q = np.where(close, q1 + t * (q2 - q1), (np.cos(th) - dot * np.sin(th) / sin0) * q1 + np.sin(th) / sin0 * q2)
    return R.from_quat(q).as_rotvec().reshape(sh)


def _resample(pose, pelvis, tt):
    n = len(pose)
    i1 = np.floor(tt).astype(int)
    i2 = np.minimum(i1 + 1, n - 1)
    a = tt - i1
    pel = pelvis[i1].astype(np.float64) * (1 - a[:, None]) + pelvis[i2].astype(np.float64) * a[:, None]
    return _slerp_rotvec(pose[i1], pose[i2], a[:, None]), pel


def _ang_vel(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Body angular velocity as in the reference converter, vectorized over bodies: R_t rotvec(R_{t-1}^T R_{t+1}) / dt_eff."""
    T, N, _ = quat_wxyz.shape
    q = quat_wxyz.reshape(T, N, 4)[..., [1, 2, 3, 0]]
    prev = np.concatenate([q[:1], q[:-1]], 0).reshape(-1, 4)
    nxt = np.concatenate([q[1:], q[-1:]], 0).reshape(-1, 4)
    dt_eff = np.full(T, 2.0 * dt)
    dt_eff[0] = dt_eff[-1] = dt
    delta = (R.from_quat(prev).inv() * R.from_quat(nxt)).as_rotvec().reshape(T, N, 3) / dt_eff[:, None, None]
    return R.from_quat(q.reshape(-1, 4)).apply(delta.reshape(-1, 3)).reshape(T, N, 3).astype(np.float32)


@dataclasses.dataclass
class SkeletonClip:
    """Any human rig reduced to the 22 SMPL-X body joints, in a Z-up world (meters).

    ``rot`` holds global joint rotations in the SMPL-X convention: the standing zero pose (T-pose, facing -y) has
    R = R_x(90 deg) for every joint, as in AMASS. Build it with ``from_world`` from a rig's world rotations relative to
    its own rest pose (Blender pose bones, BVH joints)."""

    rot: np.ndarray  # (n, 22, 3, 3)
    pelvis: np.ndarray  # (n, 3) world position of the pelvis joint
    rest_joints: np.ndarray  # (22, 3) zero-pose joint positions in the SMPL-X body frame (y up), for the calibration
    fps: float
    calib_key: bytes = b""
    """Clips with the same key share one calibration (same rig and body shape)."""

    @classmethod
    def from_world(cls, G: np.ndarray, pelvis: np.ndarray, rest_world: np.ndarray, K: np.ndarray, fps: float,
                   calib_key: bytes = b"") -> SkeletonClip:  # fmt: skip
        """``G`` (n, 22, 3, 3): world rotation of each joint relative to the rig's rest pose; ``rest_world`` (22, 3):
        rest-pose joint positions; ``K`` (22, 3, 3): the rig's constant joint-frame correction, R_smplx = G K (R_x(90)
        for a rig whose rest pose is the SMPL-X T-pose, e.g. sources.SOMA_K for SOMA). The calibration's rest
        skeleton is the rig posed so that every R_smplx = R_x(90), with each joint's rest offset from its parent turned
        by the parent's rest-to-T-pose rotation."""
        K = np.asarray(K, dtype=np.float64)
        G_T = _R_UPRIGHT.as_matrix() @ K.transpose(0, 2, 1)  # (22, 3, 3) world rotation rest -> T-pose
        rw = np.asarray(rest_world, dtype=np.float64)
        P = np.zeros((len(JOINTS), 3))
        P[0] = rw[0]
        for i in range(1, len(JOINTS)):
            P[i] = P[PARENTS[i]] + G_T[PARENTS[i]] @ (rw[i] - rw[PARENTS[i]])
        rest = _R_UPRIGHT.inv().apply(P)
        return cls(np.asarray(G, dtype=np.float64) @ K, np.asarray(pelvis, dtype=np.float64), rest, float(fps), calib_key)


def _calibration(key, rest_joints, robot, exact_link_calib, calib_cache):
    key = (key, exact_link_calib)
    if calib_cache is not None and key in calib_cache:
        return calib_cache[key]
    cal = calibrate(rest_joints, robot, exact_link_calib)
    if calib_cache is not None:
        calib_cache[key] = cal
    return cal


def _quat_slerp(q1, q2, t):
    """Shortest-path slerp of wxyz quaternions (..., 4), t (..., 1)."""
    dot = (q1 * q2).sum(-1, keepdims=True)
    q2 = np.where(dot < 0.0, -q2, q2)
    dot = np.abs(dot).clip(max=1.0)
    th = np.arccos(dot)
    s = np.sin(th)
    small = s < 1e-6
    w1 = np.where(small, 1.0 - t, np.sin((1.0 - t) * th) / np.where(small, 1.0, s))
    w2 = np.where(small, t, np.sin(t * th) / np.where(small, 1.0, s))
    q = w1 * q1 + w2 * q2
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def convert_skeleton(clip: SkeletonClip, robot: RobotSkeleton, calib_cache: dict | None = None,
                     exact_link_calib: bool = True, output_fps: int = 50, compact: bool = False,
                     nom_z_mode: str = "min") -> dict:  # fmt: skip
    """``convert`` for a ``SkeletonClip`` (any rig): resampled straight to ``output_fps`` (slerp of the global
    rotations, linear pelvis), then the same calibration, forward kinematics and npz arrays. ``nom_z_mode``: see
    ``_skeleton_arrays``."""
    cal = _calibration(("skeleton", clip.calib_key), clip.rest_joints, robot, exact_link_calib, calib_cache)
    n = len(clip.rot)
    quat = R.from_matrix(clip.rot.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(n, len(JOINTS), 4)
    pelvis = np.asarray(clip.pelvis, dtype=np.float64)
    if abs(clip.fps - output_fps) > 1e-6 and n > 1:
        m = int(np.floor((n - 1) * output_fps / clip.fps + 1e-9)) + 1
        tt = np.arange(m) * (clip.fps / output_fps)
        i1 = np.minimum(np.floor(tt).astype(int), n - 2)
        a = (tt - i1)[:, None]
        pelvis = pelvis[i1] * (1 - a) + pelvis[i1 + 1] * a
        quat = _quat_slerp(quat[i1], quat[i1 + 1], a[:, None])
    T = len(quat)
    rots = R.from_quat(quat.reshape(-1, 4), scalar_first=True)
    quat = (_R_YAW * rots).as_quat(scalar_first=True).reshape(T, len(JOINTS), 4)
    return _skeleton_arrays(quat, _R_YAW.apply(pelvis), cal, float(output_fps), robot, output_fps, compact, nom_z_mode)


def convert(clip: SmplxClip, body_model: SmplxBodyModel, robot: RobotSkeleton, calib_cache: dict | None = None,
            exact_link_calib: bool = True, target_fps: int = 30, output_fps: int = 50, direct_resample: bool = False,
            compact: bool = False) -> dict:  # fmt: skip
    """One clip -> the arrays of a motion npz (the reference converter's keys, shapes and dtypes).

    Resampling as the reference converter: source -> ``target_fps`` (GMR's slerp of the local poses; skipped if the source
    is not faster) -> ``output_fps`` (linear / Slerp of the stored bodies). ``direct_resample``: source ->
    ``output_fps`` in one step instead. ``compact``: only the tracked bodies' positions / orientations (in
    nom_body_names order) and the nominal constants, no velocities or joint arrays (what blinkreactor reads; about 7x
    smaller)."""
    betas = np.asarray(clip.betas, dtype=np.float32)
    J = body_model.rest_joints(betas)
    cal = _calibration(("smplx", clip.gender, betas.tobytes()), J, robot, exact_link_calib, calib_cache)
    root = np.asarray(clip.root_orient, dtype=np.float32).astype(np.float64)
    n = len(root)
    body = np.asarray(clip.pose_body, dtype=np.float32).astype(np.float64).reshape(n, -1, 3)[:, : len(JOINTS) - 1]
    pose = np.concatenate([root[:, None], body], 1)
    pelvis = J[0].astype(np.float32)[None] + np.asarray(clip.trans, dtype=np.float32)  # as smplx's joints + transl
    src = float(clip.fps)
    if direct_resample:
        m = int(np.floor((n - 1) * output_fps / src)) + 1
        pose, pelvis = _resample(pose, pelvis, np.arange(m) * (src / output_fps))
        aligned = float(output_fps)
    elif target_fps < src:
        m = n // int(src / target_fps)
        pose, pelvis = _resample(pose, pelvis, np.linspace(0, n - 1, m))
        aligned = m / n * src
    else:
        pelvis, aligned = pelvis.astype(np.float64), float(target_fps)

    rots = []  # global joint rotations (scipy, as GMR's per-frame chain), then the yaw correction
    for i in range(len(JOINTS)):
        loc = R.from_rotvec(pose[:, i])
        rots.append(loc if i == 0 else rots[PARENTS[i]] * loc)
    rots = [_R_YAW * r for r in rots]
    pelvis = _R_YAW.apply(pelvis)
    quat = np.stack([r.as_quat(scalar_first=True) for r in rots], 1)  # (T, 22, 4)
    return _skeleton_arrays(quat, pelvis, cal, aligned, robot, output_fps, compact)


def _skeleton_arrays(quat, pelvis, cal, aligned, robot, output_fps, compact, nom_z_mode="min"):
    """Calibrated FK of the yaw-corrected global joint rotations (T, 22, 4 wxyz) and pelvis (T, 3) at ``aligned`` fps,
    then the npz arrays at ``output_fps``.

    ``nom_z_mode``: "min" (the reference converter) lifts the clip so that its lowest tracked body touches the floor
    once; "stance" puts the median stance ankle (the lower ankle of each frame) at the robot's ankle height, so a clip
    with a few kneeling or crouching frames is not lifted as a whole (those frames then go below the floor)."""
    T = len(quat)
    Rs = R.from_quat(quat.reshape(-1, 4), scalar_first=True).as_matrix().reshape(T, len(JOINTS), 3, 3)
    L = Rs @ cal.R_LiBi[None]
    pos = np.zeros((T, len(JOINTS), 3))
    pos[:, 0] = cal.s_root * pelvis
    for i in range(1, len(JOINTS)):
        pos[:, i] = pos[:, PARENTS[i]] + L[:, PARENTS[i]] @ cal.offsets[i]

    nb = robot.num_bodies
    body_pos_w = np.zeros((T, nb, 3), dtype=np.float32)
    body_quat_w = np.zeros((T, nb, 4), dtype=np.float32)
    body_quat_w[..., 0] = 1.0
    jt = [IDX[j] for j in robot.joint_of_body.values()]
    for b, j in robot.joint_of_body.items():
        body_pos_w[:, robot.body_index[b]] = pos[:, IDX[j]]
        body_quat_w[:, robot.body_index[b]] = quat[:, IDX[j]]
    if nom_z_mode == "stance":
        ank = [IDX[j] for j in ("left_ankle", "right_ankle")]
        nom_z = np.float32(robot.ankle_height - np.median(pos[:, ank, 2].min(1)))
    elif nom_z_mode == "min":
        nom_z = np.float32(-pos[:, jt, 2].min())
    else:
        raise ValueError(f"nom_z_mode {nom_z_mode!r} (min, stance)")
    joint_pos = np.zeros((T, robot.num_dofs), dtype=np.float32)
    dt = 1.0 / aligned
    if aligned != output_fps:
        t_old = np.linspace(0.0, 1.0, T)
        T = max(2, round(T * output_fps / aligned))
        t_new = np.linspace(0.0, 1.0, T)
        i1 = np.minimum(np.searchsorted(t_old, t_new, side="right") - 1, len(t_old) - 2)
        w = ((t_new - t_old[i1]) / (t_old[i1 + 1] - t_old[i1]))[:, None, None]
        body_pos_w = (body_pos_w[i1] * (1 - w) + body_pos_w[i1 + 1] * w).astype(np.float32)
        joint_pos = np.zeros((T, robot.num_dofs), dtype=np.float32)
        q_new = np.zeros((T, nb, 4), dtype=np.float32)
        q_new[..., 0] = 1.0  # untracked bodies: identity (the original slerps constant identities)
        for b in robot.joint_of_body:
            k = robot.body_index[b]
            q_new[:, k] = Slerp(t_old, R.from_quat(body_quat_w[:, k, [1, 2, 3, 0]]))(t_new).as_quat(scalar_first=True)
        body_quat_w = q_new
        dt = 1.0 / output_fps
    fps = np.float32(output_fps if aligned != output_fps else aligned)
    nom = {
        "nom_body_pos": np.zeros((len(jt), 3), dtype=np.float32),
        "nom_body_rot": cal.nom_rot,
        "nom_scale": np.float32(1.0),
        "nom_z": nom_z,
        "nom_body_names": np.array(list(robot.joint_of_body)),
    }
    if compact:
        k = [robot.body_index[b] for b in robot.joint_of_body]
        return {"fps": fps, "body_pos_w": body_pos_w[:, k], "body_quat_w": body_quat_w[:, k], **nom}
    return {
        "fps": fps,
        "joint_pos": joint_pos,
        "joint_vel": np.zeros_like(joint_pos),
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "body_lin_vel_w": np.gradient(body_pos_w, dt, axis=0).astype(np.float32),
        "body_ang_vel_w": _ang_vel(body_quat_w, dt),
        **nom,
    }
