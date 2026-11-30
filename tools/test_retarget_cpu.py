"""CPU checks of the retargeting reference and upper level on synthetic clips (no simulator, no GPU, no motion data).

1. batched goals (train.py --batch_goal_enc) == the goals of the step-by-step imagined rollout, warm-up included
2. materialize() == targets(); the goal features have goal_dim() values
3. one upper-level step moves p, keeps it inside its bounds and rewrites the reference arrays in place

    PYTHONPATH=src CUDA_VISIBLE_DEVICES= uv run python tools/test_retarget_cpu.py
"""

from __future__ import annotations

import dataclasses
import os
import tempfile

import numpy as np
import torch

from blinkreactor.kinematics import Kinematics
from blinkreactor.mdp import flatten_state
from blinkreactor.retarget import RetargetMDP, SkeletonMotionLib, UpperLevel
from blinkreactor.robot import get_robot
from blinkreactor.rotations import mat_to_quat, quat_to_mat, so3_exp

torch.manual_seed(0)
dev = "cpu"
robot = get_robot("g1_retarget")
rc = robot.retarget
kin = Kinematics(robot, dev)
J, n = robot.num_joints, len(robot.tracked_bodies)
q0 = torch.tensor(robot.default_joint_pos_list())
ok = True


def check(name: str, err: float, tol: float) -> None:
    global ok
    good = err <= tol
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] {name}: {err:.3g} (tol {tol:g})", flush=True)


def synthetic_clip(T: int, seed: int) -> dict:
    """The tracked bodies of the robot itself walking forward and turning, as a compact skeleton file."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T, dtype=torch.float32) / 50.0
    yaw = 0.3 * torch.sin(t + seed)
    p = torch.stack((0.5 * t, 0.1 * torch.sin(2 * t), 0.78 + 0.02 * torch.sin(4 * t)), -1)
    R = so3_exp(torch.stack((torch.zeros(T), torch.zeros(T), yaw), -1))
    q = q0 + 0.2 * torch.sin(t[:, None] * (1 + torch.rand(J, generator=g)))
    z = torch.zeros(T, 3)
    bp, bR = kin.forward(p, R, z, z, q, torch.zeros_like(q))[:2]
    return {"body_pos_w": bp.numpy(), "body_quat_w": mat_to_quat(bR).numpy(), "fps": np.array(50.0),
            "nom_body_pos": (0.02 * torch.randn(n, 3, generator=g)).numpy(),
            "nom_body_rot": so3_exp(0.05 * torch.randn(n, 3, generator=g)).numpy(),
            "nom_scale": np.array(0.95), "nom_z": np.array(0.01), "nom_body_names": np.array(robot.tracked_bodies)}  # fmt: skip


tmp = tempfile.mkdtemp()
files, first = [], synthetic_clip(180, 0)
for i, T in enumerate((180, 260, 120)):
    d = synthetic_clip(T, i)
    for k in ("nom_body_pos", "nom_body_rot", "nom_scale"):  # every file of a set shares the nominal constants
        d[k] = first[k]
    files.append(os.path.join(tmp, f"clip{i}.npz"))
    np.savez(files[-1], **d)
robot = dataclasses.replace(robot, motion_dir=tmp)
motion = SkeletonMotionLib(files, robot, kin, dev)
W, K, HZ, B = motion.W, 5, 32, 256

# ---- 1. batched goals == the step-by-step rollout's
c = torch.randint(0, 3, (B,))  # starts as train.py samples them: f + HZ <= the clip's last frame
f = motion.clip_start[c] + (torch.rand(B) * (motion.clip_len[c] - HZ).float()).long()
ep = torch.randint(0, 2 * W, (B,))
t_ = torch.arange(HZ).unsqueeze(1)
F = f.unsqueeze(0) + torch.clamp(t_ - torch.clamp(W - ep, min=0).unsqueeze(0), min=0)  # as train.py policy_update
EP = ep.unsqueeze(0) + t_
G_all = motion.goal(F.flatten(), K, EP.flatten()).view(HZ, B, -1)
err, ff, ee = 0.0, f.clone(), ep.clone()
for t in range(HZ):
    err = max(err, float((motion.goal(ff, K, ee) - G_all[t]).abs().max()))
    ff, ee = motion.advance(ff, ee), ee + 1
check("batched goals vs step-by-step goals (warm-up included)", err, 0.0)
check("goal feature size == goal_dim()", abs(G_all.shape[-1] - motion.goal_dim(K)), 0)

# ---- 2. materialize() == targets()
with torch.no_grad():
    motion.p_body_pos.copy_(0.05 * torch.randn_like(motion.p_body_pos))
    motion.p_body_ori.copy_(0.05 * torch.randn_like(motion.p_body_ori))
    motion.p_z.copy_(0.02 * torch.randn_like(motion.p_z))
motion.materialize()
fr = torch.randint(0, motion.num_frames, (512,))
gp, gR = (x.detach() for x in motion.targets(fr))
check("materialize() vs targets(), positions (m)", float((motion.body_p[fr] - gp).abs().max()), 1e-5)
check("materialize() vs targets(), rotations", float((motion.body_R[fr] - gR).abs().max()), 1e-5)

# ---- 3. upper level
mdp = RetargetMDP(robot, kin, motion, q0, xi_dim=1)
ul = UpperLevel(motion, mdp, robot, lr=1e-2)
body_p_ptr = motion.body_p.data_ptr()
fs = torch.randint(0, motion.num_frames, (1024,))
rp, rR = motion.root_p[fs] + 0.03 * torch.randn(1024, 3), quat_to_mat(mat_to_quat(motion.root_R[fs]))
qs = q0 + 0.1 * torch.randn(1024, J)
z = torch.zeros(1024, 3)
s = flatten_state((rp, rR, z, z, qs, torch.zeros_like(qs)))
p_before = [p.detach().clone() for p in ul.params]
ref_before = motion.body_p.clone()
l0 = float(ul.step(s, fs, torch.full((1024,), W + 1)))
moved = sum(float((p.detach() - b).abs().max()) for p, b in zip(ul.params, p_before))
check("upper level: loss finite (1 = not finite)", 0.0 if np.isfinite(l0) else 1.0, 0.0)
check("upper level: p moved (1 = unchanged)", 0.0 if moved > 0 else 1.0, 0.0)
check("upper level: |p_pos| within bound (excess, m)", max(0.0, float(motion.p_body_pos.norm(dim=-1).max()) - rc.ul_delta_pos), 1e-6)
check("upper level: |p_ori| within bound (excess, rad)", max(0.0, float(motion.p_body_ori.norm(dim=-1).max()) - rc.ul_delta_ori), 1e-6)
check("upper level: reference rewritten in place (1 = reallocated)", 0.0 if motion.body_p.data_ptr() == body_p_ptr else 1.0, 0.0)
check("upper level: reference changed (1 = unchanged)", 0.0 if not torch.equal(ref_before, motion.body_p) else 1.0, 0.0)
print("ALL OK" if ok else "SOME CHECKS FAILED", flush=True)
raise SystemExit(0 if ok else 1)
