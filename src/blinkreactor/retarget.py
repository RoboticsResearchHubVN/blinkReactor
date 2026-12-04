"""Retargeting task (ReActor-style, flat ground) for the world-model trainer of InstantTrack / BlinkMimic.

The reference is a calibrated human skeleton m_t of the tracked bodies, without joint angles. The task-space targets are

    x_g = a + s (x_m - a) + R_m (R_nom p_pos + x_nom) + (nom_z + p_z) e_z,    R_g = R_m R_nom Exp(p_ori)

with a the skeleton's anchor (pelvis) position, (x_nom, R_nom, s, nom_z) the SPARK nominal constants of the npz files
and p the learned offsets of the upper level (written in the anchor-yaw frame, which cancels out of these
expressions). The root reference is the g_t pelvis.

Episodes start at the robot's default pose on the g_t pelvis and the reference is paused for ``warmup_steps`` control
steps while the phase psi = min(ep / W, 1) ramps up; body tracking and wrench penalties are gated by psi; the
terminations (root height error > 1 m, root rotation error > 45 deg) apply only at psi = 1. The
policy also outputs a residual root wrench (6 values, pelvis heading frame).

World model and training follow supermimic_vibed (scripts/presets.sh, PRESET[retarget]); the world model's action input
includes the wrench.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .kinematics import Kinematics
from .mdp import CONTACT_Z, MDP, invariant_features, unflatten_state
from .motion import CONTROL_DT, MotionLib
from .robot import RetargetCfg, RobotSpec
from .rotations import mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, rot_angle_sq, so3_exp, so3_log, yaw_mat

CHUNK = 1 << 18  # frames per chunk when materializing the targets


WRENCH_GAIN: torch.Tensor | None = None
"""Multiplier of the residual wrench (``set_wrench_gain``), a device tensor updated in place so that CUDA graphs see
it: training anneals it to 0 (``--wrench_anneal``) so that the final policy retargets without assistance; evaluation
uses the checkpoint's value. A (N, 1) tensor sets it per world. None: 1."""


def set_wrench_gain(value, device=None, n: int | None = None):
    """Set the residual-wrench multiplier (a float, or a tensor broadcast against the (..., 3) force)."""
    global WRENCH_GAIN
    v = torch.as_tensor(value, dtype=torch.float32, device=device)
    v = v.reshape(-1, 1) if v.dim() == 1 else v.reshape(())
    if WRENCH_GAIN is None or WRENCH_GAIN.shape != v.shape or WRENCH_GAIN.device != v.device:
        WRENCH_GAIN = v.clone()
    else:
        WRENCH_GAIN.copy_(v)


GAIN_IN_ENV = True
"""Whether wrench_from_action applies WRENCH_GAIN. Training with --wrench_anneal gates the actions themselves instead
(gate_action, at every place an action is produced), so that the replay buffer and the world model see the wrench that
was actually applied; otherwise the world model keeps predicting the effect of a wrench that no longer acts and the
policy keeps leaning on it in imagination."""


def gate_action(a: torch.Tensor, J: int) -> torch.Tensor:
    """The action with its 6 wrench values times WRENCH_GAIN (unchanged when no gain is set)."""
    if WRENCH_GAIN is None or GAIN_IN_ENV:
        return a
    return torch.cat((a[..., :J], a[..., J : J + 6] * WRENCH_GAIN, a[..., J + 6 :]), -1)


def wrench_from_action(a: torch.Tensor, rc: RetargetCfg, J: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual root force and torque (heading frame) from the last 6 action values: element-wise deadband, then
    scale (ReActor's residual wrench action), times WRENCH_GAIN."""
    w = a[..., J : J + 6]
    w = torch.sign(w) * torch.clamp(w.abs() - rc.deadband, min=0.0)
    if WRENCH_GAIN is not None and GAIN_IN_ENV:
        w = w * WRENCH_GAIN
    return w[..., :3] * rc.force_scale, w[..., 3:] * rc.torque_scale


def rot_err_sq(R_ref: torch.Tensor, R: torch.Tensor, swing: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Squared orientation error per body (..., n); bodies with ``swing`` (n,) ignore the twist about ``axis`` (body
    frame of the reference): the swing angle is the angle between R_ref a and R a (Dobrowolski 2015)."""
    full = rot_angle_sq(R_ref, R)
    c = (mv3(R_ref, axis) * mv3(R, axis)).sum(-1)
    sw = torch.acos(torch.clamp(c, -1 + 1e-6, 1 - 1e-6)) ** 2
    return torch.where(swing, sw, full)


def _load_npz(path: str | dict, idx: list[int], names: tuple[str, ...]):
    d = path if isinstance(path, dict) else np.load(path, allow_pickle=False)  # dict: arrays of skeleton.convert
    if "nom_body_names" in d and tuple(d["nom_body_names"].tolist()) != names:
        raise ValueError(f"nom_body_names {d['nom_body_names'].tolist()} != tracked bodies")
    if d["body_pos_w"].shape[1] == len(names):  # compact files (convert_motions.py --compact): the tracked bodies only
        idx = list(range(len(names)))
    pos, quat = d["body_pos_w"][:, idx].astype(np.float32), d["body_quat_w"][:, idx].astype(np.float32)
    if pos.shape[0] < 2 or not (np.isfinite(pos).all() and np.isfinite(quat).all()):
        raise ValueError("fewer than 2 frames or non-finite values")
    nom = {k: d[k].astype(np.float32) for k in ("nom_body_pos", "nom_body_rot")}
    nom["nom_scale"] = float(d["nom_scale"]) if "nom_scale" in d else 1.0
    nom_z = float(d["nom_z"]) if "nom_z" in d else 0.0
    return pos, quat, float(d["fps"]), nom, nom_z if math.isfinite(nom_z) else 0.0


def _to_control_rate(pos: np.ndarray, quat: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample tracked-body positions (T, n, 3) / quaternions (T, n, 4) to the 50 Hz control rate."""
    if abs(fps - 1 / CONTROL_DT) <= 1e-3:
        return pos, quat
    p_t, q_t = torch.from_numpy(pos), torch.from_numpy(quat)
    T_src, n = p_t.shape[0], p_t.shape[1]
    m = int(np.floor((T_src - 1) / fps / CONTROL_DT)) + 1
    t = torch.arange(m, dtype=torch.float32) * CONTROL_DT * fps
    i0 = torch.clamp(t.floor().long(), max=T_src - 2)
    al = (t - i0.float()).clamp(0, 1)[:, None, None]
    return (p_t[i0] * (1 - al) + p_t[i0 + 1] * al).numpy(), quat_slerp(q_t[i0], q_t[i0 + 1], al[..., 0].expand(-1, n)).numpy()


class SkeletonMotionLib(MotionLib):
    """Reference library of the retargeting task. The arrays of MotionLib (root_*, body_*) hold the targets g_t(p); they
    are rewritten in place by ``materialize`` whenever p changes, so compiled functions and CUDA graphs that read them
    stay valid. There are no reference joint angles (``q`` / ``qd``)."""

    def __init__(self, files: list[str | dict], robot: RobotSpec, kin: Kinematics, device: str):
        """``files``: motion npz paths, or in-memory clips (dicts of the npz arrays plus "name")."""
        rc = robot.retarget
        assert rc is not None
        self.device, self.rc = device, rc
        self.W = rc.warmup_steps
        self.default_q = torch.tensor(robot.default_joint_pos_list(), device=device)
        idx, tracked = list(rc.skeleton_body_index), tuple(robot.tracked_bodies)
        assert len(idx) == len(tracked)
        n = len(tracked)
        pos_l, quat_l, nomz_l, names, skipped, nom = [], [], [], [], [], None
        for f in files:
            if isinstance(f, dict):
                f, arrays = str(f.get("name", "clip")), f
            else:
                arrays = f
            try:
                pos, quat, fps, nom_f, nom_z = _load_npz(arrays, idx, tracked)
            except Exception as e:  # corrupt / empty files of the dataset
                skipped.append(f"{os.path.basename(f)}: {e}")
                continue
            if nom is None:
                nom = nom_f
            elif not all(np.allclose(nom[k], nom_f[k], atol=1e-4) for k in ("nom_body_pos", "nom_body_rot", "nom_scale")):
                skipped.append(f"{os.path.basename(f)}: nominal constants differ from the first file's")
                continue
            if float((pos[:, 0, 2] + nom_z).min()) < rc.min_anchor_height:
                skipped.append(f"{os.path.basename(f)}: pelvis below min_anchor_height")
                continue
            pos, quat = _to_control_rate(pos, quat, fps)
            if pos.shape[0] < 2:
                skipped.append(f"{os.path.basename(f)}: shorter than 2 frames at 50 Hz")
                continue
            pos_l.append(pos), quat_l.append(quat), nomz_l.append(nom_z)
            if arrays is not f:
                names.append(f)
            else:
                rel = os.path.relpath(f, robot.motion_dir) if f.startswith(robot.motion_dir) else os.path.basename(f)
                names.append(os.path.splitext(rel)[0])
        print(f"[SkeletonMotionLib] {len(pos_l)} clips loaded, {len(skipped)} skipped", flush=True)
        for s in skipped[:10]:
            print(f"  skipped {s}", flush=True)
        if not pos_l:
            raise RuntimeError("no valid skeleton motion files")
        self.names, self.names_tracked = names, tracked
        lens = [p.shape[0] for p in pos_l]
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.clip_cap = self.clip_len.clone()  # frames reserved per clip (set_clip)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((m,), i, dtype=torch.long) for i, m in enumerate(lens)]).to(device)
        # static parts of g_t: x_m (F,n,3) with the scale and nom_z folded in, R_m (F,n,3,3). Kept in pinned CPU memory
        # (5.1 GB for all of AMASS): only materialize() and the upper-level step read them, the per-step arrays stay on the GPU
        x_m = torch.from_numpy(np.concatenate(pos_l))
        self.R_m = quat_to_mat(torch.from_numpy(np.concatenate(quat_l)))
        del pos_l, quat_l
        s = nom["nom_scale"]
        anc = x_m[:, :1]
        self.nom_z = torch.tensor(nomz_l, device=device)
        self.x_base = anc + s * (x_m - anc)
        self.x_base[..., 2] += self.nom_z.cpu()[self.clip_id.cpu()].unsqueeze(-1)
        del x_m, anc
        if torch.device(device).type == "cuda":
            self.x_base, self.R_m = self.x_base.pin_memory(), self.R_m.pin_memory()
        self.x_nom = torch.from_numpy(nom["nom_body_pos"]).to(device)
        self.R_nom = torch.from_numpy(nom["nom_body_rot"]).to(device)
        self.nom_scale = s
        # learned offsets (upper level)
        C = len(names)
        self.p_body_pos = torch.zeros(n, 3, device=device, requires_grad=True)
        self.p_body_ori = torch.zeros(n, 3, device=device, requires_grad=True)
        self.p_z = torch.zeros(C, device=device, requires_grad=True)
        F = self.num_frames
        self.body_p = torch.zeros(F, n, 3, device=device)
        self.body_R = torch.zeros(F, n, 3, 3, device=device)
        self.body_v = torch.zeros(F, n, 3, device=device)
        self.body_w = torch.zeros(F, n, 3, device=device)
        self.root_p = torch.zeros(F, 3, device=device)
        self.root_R = torch.zeros(F, 3, 3, device=device)
        self.root_v = torch.zeros(F, 3, device=device)
        self.root_w = torch.zeros(F, 3, device=device)
        self.root_v_local = torch.zeros(F, 3, device=device)
        self.root_w_local = torch.zeros(F, 3, device=device)
        self.root_gz = torch.zeros(F, device=device)
        self.materialize()
        self._make_bins(lens)

    # ---------------- targets g_t(p) ----------------
    def targets(self, f: torch.Tensor):
        """g_t(p) of the tracked bodies at frames f: positions (..., n, 3), rotations (..., n, 3, 3); differentiable in p."""
        fc = f.cpu()  # the static parts live on the CPU (host sync; eager callers only)
        return self._targets(self.x_base[fc].to(self.device), self.R_m[fc].to(self.device), f)

    def _targets(self, xb: torch.Tensor, Rm: torch.Tensor, f: torch.Tensor):
        """targets() from the static parts x_base[f], R_m[f] already on the device."""
        off = self.x_nom + mv3(self.R_nom, self.p_body_pos)  # (n,3)
        R_off = mm3(self.R_nom, so3_exp(self.p_body_ori))  # (n,3,3)
        p = xb + mv3(Rm, off)
        z = self.p_z[self.clip_id[f]].unsqueeze(-1)
        p = torch.cat((p[..., :2], p[..., 2:] + z.unsqueeze(-1)), -1)
        return p, mm3(Rm, R_off)

    @torch.no_grad()
    def materialize(self) -> None:
        """Write g_t(p) and its velocities (central differences within each clip) into the reference arrays, in place."""
        F = self.num_frames
        for s in range(0, F, CHUNK):
            e = min(s + CHUNK, F)
            f = torch.arange(s, e, device=self.device)
            xb, Rm = self.x_base[s:e].to(self.device, non_blocking=True), self.R_m[s:e].to(self.device, non_blocking=True)
            p, R = self._targets(xb, Rm, f)
            self.body_p[s : s + len(f)] = p
            self.body_R[s : s + len(f)] = R
        for s in range(0, F, CHUNK):
            f = torch.arange(s, min(s + CHUNK, F), device=self.device)
            c = self.clip_id[f]
            prv, nxt = torch.maximum(f - 1, self.clip_start[c]), torch.minimum(f + 1, self.clip_end[c])
            dt = ((nxt - prv).float() * CONTROL_DT).view(-1, 1, 1)
            self.body_v[f] = (self.body_p[nxt] - self.body_p[prv]) / dt
            self.body_w[f] = so3_log(mm3(self.body_R[nxt], self.body_R[prv].transpose(-1, -2))) / dt
        self.root_p.copy_(self.body_p[:, 0])
        self.root_R.copy_(self.body_R[:, 0])
        self.root_v.copy_(self.body_v[:, 0])
        self.root_w.copy_(self.body_w[:, 0])
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local.copy_(mv3(Rt, self.root_v))
        self.root_w_local.copy_(mv3(Rt, self.root_w))
        self.root_gz.copy_(self.root_R[:, 2, 2])

    @torch.no_grad()
    def set_clip(self, c: int, arrays: dict, p_z: float | None = None) -> int:
        """Replace clip ``c`` in place (live editing, blinkreactor.live): the new clip (arrays of skeleton.convert) may be
        at most as long as the frames reserved for it; the rest of them repeat its last frame. Frame and bin layout
        stay fixed, so environments and compiled functions built on this library stay valid. Returns the new length."""
        pos, quat, fps, _, nom_z = _load_npz(arrays, list(self.rc.skeleton_body_index), tuple(self.names_tracked))
        pos, quat = _to_control_rate(pos, quat, fps)
        s0 = int(self.clip_start[c])
        cap = int(self.clip_cap[c])
        T = min(len(pos), cap)
        if T < len(pos):
            print(f"[SkeletonMotionLib] clip {c} cut to its {cap} reserved frames", flush=True)
        x_m = torch.from_numpy(pos[:T])
        pad = cap - T
        x_m = torch.cat((x_m, x_m[-1:].expand(pad, -1, -1))) if pad else x_m
        R_m = quat_to_mat(torch.from_numpy(quat[:T]))
        R_m = torch.cat((R_m, R_m[-1:].expand(pad, -1, -1, -1))) if pad else R_m
        anc = x_m[:, :1]
        xb = anc + self.nom_scale * (x_m - anc)
        xb[..., 2] += nom_z
        self.x_base[s0 : s0 + cap] = xb
        self.R_m[s0 : s0 + cap] = R_m
        self.nom_z[c] = nom_z
        self.clip_len[c] = T
        self.clip_end[c] = s0 + T - 1
        if p_z is not None:
            self.p_z[c] = p_z
        self.materialize()
        return T

    def p_state(self) -> dict:
        return {"p_body_pos": self.p_body_pos.detach().cpu(), "p_body_ori": self.p_body_ori.detach().cpu(),
                "p_z": self.p_z.detach().cpu(), "names": list(self.names)}  # fmt: skip

    @torch.no_grad()
    def load_p(self, st: dict) -> None:
        """Offsets of a checkpoint; p_z is matched by clip name (other clips keep 0). Rematerializes the targets."""
        self.p_body_pos.copy_(st["p_body_pos"]), self.p_body_ori.copy_(st["p_body_ori"])
        idx = {n: i for i, n in enumerate(st["names"])}
        hit = [(i, idx[n]) for i, n in enumerate(self.names) if n in idx]
        if hit:
            dst, src = zip(*hit)
            self.p_z[list(dst)] = st["p_z"].to(self.device)[list(src)]
        print(f"[SkeletonMotionLib] offsets p loaded; p_z of {len(hit)}/{len(self.names)} clips", flush=True)
        self.materialize()

    # ---------------- MotionLib interface ----------------
    def advance(self, f: torch.Tensor, ep: torch.Tensor) -> torch.Tensor:
        return f + (ep >= self.W).long()

    def ref_state(self, f: torch.Tensor):
        """Episode start: g_t pelvis root (and velocity), the robot's default joint pose at rest."""
        q = self.default_q.expand(f.shape[0], -1)
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], q, torch.zeros_like(q)

    def goal_dim(self, K: int) -> int:
        return K * (3 + 6 + 3 + 3 + 9 * self.body_p.shape[1]) + 1

    def future_frames(self, f: torch.Tensor, K: int, ep: torch.Tensor | None = None) -> torch.Tensor:
        """Frames of the next K steps (the reference stays paused for the rest of the warm-up), clamped to the clip."""
        k = torch.arange(1, K + 1, device=f.device)
        if ep is not None:
            pause = torch.clamp(self.W - ep, min=0).unsqueeze(-1)
            k = torch.clamp(k - pause, min=0)
        end = self.clip_end[self.clip_id[f]]
        return torch.minimum(f.unsqueeze(-1) + k, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int, ep: torch.Tensor | None = None) -> torch.Tensor:
        """Per future frame: root dp, rotation (6D), local velocities, then the targets of every tracked body
        (position, rotation 6D) in the current reference root's heading frame; last, the phase psi."""
        fut = self.future_frames(f, K, ep)
        B = f.shape[0]
        H = yaw_mat(self.root_R[f])
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        Htb = Ht.unsqueeze(2)
        bp = mv3(Htb, self.body_p[fut] - self.root_p[f][:, None, None]).flatten(-2)
        bR = mat_to_6d(mm3(Htb, self.body_R[fut])).flatten(-2)
        feats = torch.cat((dp, rot, self.root_v_local[fut], self.root_w_local[fut], bp, bR), -1)
        psi = torch.ones(B, 1, device=f.device) if ep is None else torch.clamp(ep.float() / max(self.W, 1), 0, 1).unsqueeze(-1)
        return torch.cat((feats.reshape(B, -1), psi), -1)


class RetargetMDP(MDP):
    """Reward, termination, observation and critic features of the retargeting task (ReActor, Table 1)."""

    def __init__(self, robot: RobotSpec, kin: Kinematics, motion: SkeletonMotionLib, default_q: torch.Tensor, xi_dim: int):
        super().__init__(kin, motion, default_q, xi_dim, robot.sensing, num_actions=robot.num_actions)
        rc = self.rc = robot.retarget
        dev = default_q.device
        n = len(kin.tracked_idx)
        self.W = rc.warmup_steps
        self.max_step_reward = rc.w_survival * CONTROL_DT  # every other term is a penalty
        self.swing = torch.tensor([b in rc.swing_bodies for b in robot.tracked_bodies], device=dev)
        self.axis = torch.tensor(rc.swing_axis, device=dev)
        self.critic_extra = n * 3 + 3 + 6 + xi_dim
        self.feet = torch.tensor([list(robot.tracked_bodies).index(b) for b in rc.feet_bodies], device=motion.device)  # tensor: capturable
        self.sole = torch.tensor((rc.sole_toe, rc.sole_heel), device=dev)
        # PD model of the actuators for the joint-torque penalty
        acts = {a.target_names_expr[0]: a for a in robot.robot_cfg().articulation.actuators}
        jn = robot.joint_names
        self.kp = torch.tensor([acts[j].stiffness for j in jn], device=dev)
        self.kd = torch.tensor([acts[j].damping for j in jn], device=dev)
        self.tau_max = torch.tensor([acts[j].effort_limit for j in jn], device=dev)
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)

    def phase(self, ep, like: torch.Tensor) -> torch.Tensor:
        if ep is None:
            return torch.ones_like(like)
        return torch.clamp(ep.float() / max(self.W, 1), 0.0, 1.0)

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, S0=None, ep=None):
        """ReActor reward x dt: survival, root position/height/orientation/velocity L2, psi-gated body position and
        (swing-aware) orientation L2 summed over bodies, psi-gated wrench L1, joint torque, action rate, joint
        acceleration. ``ep``: episode step after the transition (phase); ``S0``: the state before it."""
        rc, m, J = self.rc, self.motion, self.num_j
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        psi = self.phase(ep, p[..., 0])
        rp, rR = m.root_p[f], m.root_R[f]
        e_xy = ((rp[..., :2] - p[..., :2]) ** 2).sum(-1)
        e_z = (rp[..., 2] - p[..., 2]) ** 2
        e_ro = rot_angle_sq(rR, R)
        e_v = ((m.root_v[f] - v) ** 2).sum(-1)
        e_w = ((m.root_w[f] - w) ** 2).sum(-1)
        e_bp = ((m.body_p[f] - bp) ** 2).sum(-1)
        e_bo = rot_err_sq(m.body_R[f], bR, self.swing, self.axis)
        force, torque = wrench_from_action(a, rc, J)
        f_l1, t_l1 = force.abs().sum(-1), torque.abs().sum(-1)
        aj = a[..., :J]
        tau = torch.clamp(self.kp * (self.default_q + self.alpha * aj - q) - self.kd * qd, -self.tau_max, self.tau_max)
        r_rate = ((aj - a_prev[..., :J]) ** 2).sum(-1)
        r_acc = (((qd - S0[5]) / CONTROL_DT) ** 2).sum(-1) if S0 is not None else torch.zeros_like(e_z)
        stumble = self._feet(bp, bR, bv, bw)
        r = (
            rc.w_survival
            + rc.w_root_xy * e_xy + rc.w_root_z * e_z + rc.w_root_ori * e_ro
            + rc.w_root_lin_vel * e_v + rc.w_root_ang_vel * e_w
            + psi * (rc.w_body_pos * e_bp.sum(-1) + rc.w_body_ori * e_bo.sum(-1) + rc.w_force * f_l1 + rc.w_torque * t_l1)
            + rc.w_joint_torque * (tau**2).sum(-1) + rc.w_action_rate * r_rate + rc.w_joint_acc * r_acc
            + rc.w_feet_stumble * stumble
        ) * CONTROL_DT  # fmt: skip
        if w_contact > 0:  # InstantTrack contact term against the g_t feet (training only)
            fz = bp[..., self.feet, 2]
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            rc_ = getattr(m, "ref_contact", None)
            c_ref = rc_[f] if rc_ is not None else (m.body_p[f][..., self.feet, 2] < CONTACT_Z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r = r + w_contact * ((1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)).mean(-1) * CONTROL_DT
        if terms:
            return r, {
                "e_body_pos": e_bp.mean(-1),
                "e_body_ori": e_bo.mean(-1),
                "e_root_pos": e_xy + e_z,
                "action_rate": r_rate,
                "wrench_force": f_l1,
                "wrench_torque": t_l1,
                "feet_stumble": stumble,
                "phase": psi,
            }
        return r

    def _feet(self, bp, bR, bv, bw):
        """Foot stumble cost (summed over feet) from the toe/heel sole points: smooth ground contact c of each point;
        stumble = c_toe (1 - c_heel) |v_toe,xy|^2 + c_heel (1 - c_toe) |v_heel,xy|^2."""
        fp, fv, fw = (x[..., self.feet, :] for x in (bp, bv, bw))
        fR = bR[..., self.feet, :, :]
        r = mv3(fR.unsqueeze(-3), self.sole)  # (..., feet, [toe, heel], 3) world-frame offsets
        z = fp[..., 2].unsqueeze(-1) + r[..., 2]
        v = fv.unsqueeze(-2) + torch.linalg.cross(fw.unsqueeze(-2).expand_as(r), r)
        c = torch.sigmoid((self.rc.sole_contact_z - z) / 0.003)
        ct, ch = c[..., 0], c[..., 1]
        v2 = (v[..., :2] ** 2).sum(-1)
        stumble = (ct * (1 - ch) * v2[..., 0] + ch * (1 - ct) * v2[..., 1]).sum(-1)
        return stumble

    def _term_errors(self, S, f):
        """Root height error and the cosine of the full root rotation error, against the g_t pelvis."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        cos_rot = ((R * rR).sum((-1, -2)) - 1) / 2  # (trace(R rR^T) - 1) / 2
        return e_z, cos_rot

    def termination(self, S, f, ep=None) -> torch.Tensor:
        """ReActor: root height error > term_height or root rotation error > term_ori, only after the warm-up (while the
        robot moves from its default pose)."""
        e_z, cos_rot = self._term_errors(S, f)
        bad = (e_z > self.rc.term_height) | (cos_rot < math.cos(self.rc.term_ori))
        return bad & (self.phase(ep, e_z) >= 1.0)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04, ep=None) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts, zero during the warm-up."""
        e_z, cos_rot = self._term_errors(S, f)
        alive = (1 - torch.sigmoid((e_z - self.rc.term_height) / tz)) * (1 - torch.sigmoid((math.cos(self.rc.term_ori) - cos_rot) / tt))
        return (1 - alive) * (self.phase(ep, e_z) >= 1.0).float()

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Invariant state, sim context, and the robot's errors to the targets in its heading frame."""
        m = self.motion
        p, R, v, w, q, qd = S
        Ht = yaw_mat(R).transpose(-1, -2)
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        e_body = mv3(Ht.unsqueeze(-3), m.body_p[f] - bp).flatten(-2)
        e_root = mv3(Ht, m.root_p[f] - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), m.root_R[f]))
        return torch.cat((invariant_features(S), e_body, e_root, rel, xi), -1)


class UpperLevel:
    """Bilevel step on the offsets p (ReActor's upper level): minimize
    w_pos sum_b |x_g(p) - x_s|^2 + w_rot sum_b |Log(R_s^T R_g(p))|^2 over simulator states after the warm-up, Adam step,
    projection onto the feasible set, then rematerialize the targets."""

    def __init__(self, motion: SkeletonMotionLib, mdp: RetargetMDP, robot: RobotSpec, lr: float, prox: float = 0.0,
                 prox_pos: float | None = None):
        """``prox``: weight of the proximal term prox_pos w_pos |p_pos|^2 + prox w_rot |p_ori|^2, summed over the bodies,
        which anchors the shared offsets at the SPARK nominal (0 = ReActor: only the bounds); ``prox_pos`` defaults to
        ``prox`` (0: anchor the orientation offsets only)."""
        self.m, self.mdp, self.rc, self.prox = motion, mdp, robot.retarget, prox
        self.prox_pos = prox if prox_pos is None else prox_pos
        self.params = [motion.p_body_pos, motion.p_body_ori, motion.p_z]
        self.opt = torch.optim.Adam(self.params, lr=lr)
        tb = list(robot.tracked_bodies)
        self.tied = (tb.index(self.rc.ul_tied[0]), tb.index(self.rc.ul_tied[1])) if self.rc.ul_tied else None

    def loss(self, s: torch.Tensor, f: torch.Tensor, ep: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            bp, bR = self.mdp.kin.forward(*unflatten_state(s))[:2]
        gp, gR = self.m.targets(f)
        l = self.rc.ul_w_pos * ((gp - bp) ** 2).sum((-1, -2)) + self.rc.ul_w_rot * rot_err_sq(gR, bR, self.mdp.swing, self.mdp.axis).sum(-1)
        mask = (ep >= self.mdp.W).float()
        loss = (l * mask).sum() / mask.sum().clamp(min=1)
        if self.prox > 0 or self.prox_pos > 0:
            m = self.m
            loss = loss + self.prox_pos * self.rc.ul_w_pos * (m.p_body_pos**2).sum() + self.prox * self.rc.ul_w_rot * (m.p_body_ori**2).sum()
        return loss

    def step(self, s: torch.Tensor, f: torch.Tensor, ep: torch.Tensor) -> torch.Tensor:
        loss = self.loss(s, f, ep)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        self.project()
        self.m.materialize()
        return loss.detach()

    @torch.no_grad()
    def project(self) -> None:
        rc, m = self.rc, self.m
        for t, d in ((m.p_body_pos, rc.ul_delta_pos), (m.p_body_ori, rc.ul_delta_ori)):
            nrm = t.norm(dim=-1, keepdim=True)
            t.mul_(torch.where(nrm > d, d / nrm.clamp(min=1e-12), torch.ones_like(nrm)))
        m.p_z.clamp_(-rc.ul_delta_z, rc.ul_delta_z)
        if self.tied is not None:
            b, par = self.tied
            m.p_body_pos[b] = m.p_body_pos[par]
            m.p_body_ori[b, :2] = 0.0

    def state_dict(self) -> dict:
        return {"p": self.m.p_state(), "opt": self.opt.state_dict()}

    def load_state_dict(self, st: dict) -> None:
        self.m.load_p(st["p"])
        if list(st["p"]["names"]) == list(self.m.names):
            self.opt.load_state_dict(st["opt"])
