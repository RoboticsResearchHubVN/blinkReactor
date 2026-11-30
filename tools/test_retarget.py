"""Checks of the retargeting task (blinkreactor.retarget) on a few skeleton clips.

1. targets g_t(p) == ReActor's target formula written independently in the anchor-yaw frame (numpy/scipy), p = 0 and random p
2. materialize() == targets(); gradients reach p
3. episode start: default joint pose on the g_t pelvis; the reference stays paused for the warm-up
4. the residual wrench: an upward force m g (heading frame) cancels gravity in the air
5. left-right mirror of state + action (wrench included) gives the mirrored next state
6. one upper-level step changes p within its bounds
7. feet stumble: toe and heel points match MuJoCo's foot spheres; flat slide, toe-off pivot, toe scuff, swing foot

    uv run python tools/test_retarget.py --motion_dir /path/to/g1_skeleton/CMU --n 8
"""

from __future__ import annotations

import argparse
import glob
import math
import os

parser = argparse.ArgumentParser()
parser.add_argument("--motion_dir", type=str, default=None)
parser.add_argument("--n", type=int, default=8, help="clips")
args = parser.parse_args()

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from blinkreactor.dr import XiLayout
from blinkreactor.env import TrackingSim, make_sim
from blinkreactor.kinematics import Kinematics
from blinkreactor.mdp import flatten_state, make_mdp, unflatten_state
from blinkreactor.mirror import Mirror
from blinkreactor.retarget import SkeletonMotionLib, UpperLevel
from blinkreactor.robot import get_robot
from blinkreactor.rotations import yaw_mat

dev = "cuda:0"
torch.manual_seed(0)
robot = get_robot("g1_retarget")
rc = robot.retarget
kin = Kinematics(robot, dev)
files = sorted(glob.glob(os.path.join(args.motion_dir or robot.motion_dir, "**/*.npz"), recursive=True))[: args.n]
motion = SkeletonMotionLib(files, robot, kin, dev)
mdp = make_mdp(robot, kin, motion, XiLayout(robot, dev).dim)
ok = True


def check(name, err, tol):
    global ok
    good = err <= tol
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] {name}: {err:.3g} (tol {tol:g})", flush=True)


def reference_targets(path, p_pos, p_ori, p_z):
    """ReActor's targets g_t(p) in the anchor-yaw frame (+ p_z), numpy."""
    d = np.load(path)
    idx = list(rc.skeleton_body_index) if d["body_pos_w"].shape[1] != len(rc.skeleton_body_index) else list(range(len(rc.skeleton_body_index)))
    x, q = d["body_pos_w"][:, idx].astype(np.float64), d["body_quat_w"][:, idx].astype(np.float64)
    T, n = x.shape[:2]
    Rb = Rot.from_quat(q.reshape(-1, 4), scalar_first=True)
    yaw = Rot.from_euler("z", Rot.from_quat(q[:, 0], scalar_first=True).as_euler("ZYX")[:, :1])
    yaw_n = Rot.from_quat(np.repeat(yaw.as_quat(), n, 0))
    x_loc = yaw_n.inv().apply((x - x[:, :1]).reshape(-1, 3))
    R_loc = yaw_n.inv() * Rb
    off = np.einsum("nij,nj->ni", d["nom_body_rot"], p_pos) + d["nom_body_pos"]
    xg = R_loc.apply(np.tile(off, (T, 1))) + float(d["nom_scale"]) * x_loc
    xg[:, 2] += float(d["nom_z"]) + p_z
    pos = x[:, :1] + yaw_n.apply(xg).reshape(T, n, 3)
    R_nom_p = Rot.from_matrix(d["nom_body_rot"]) * Rot.from_rotvec(p_ori)
    R = (yaw_n * R_loc * Rot.from_quat(np.tile(R_nom_p.as_quat(), (T, 1)))).as_matrix().reshape(T, n, 3, 3)
    return pos, R


# ---- 1, 2: targets ----
for label, scale in (("p=0", 0.0), ("random p", 1.0)):
    with torch.no_grad():
        motion.p_body_pos.copy_(scale * 0.1 * torch.randn_like(motion.p_body_pos))
        motion.p_body_ori.copy_(scale * 0.2 * torch.randn_like(motion.p_body_ori))
        motion.p_z.copy_(scale * 0.05 * torch.randn_like(motion.p_z))
    motion.materialize()
    ep, eR = 0.0, 0.0
    for c, name in enumerate(motion.names):
        path = next(f for f in files if os.path.splitext(f)[0].endswith(name))
        pos, R = reference_targets(path, motion.p_body_pos.detach().cpu().double().numpy(), motion.p_body_ori.detach().cpu().double().numpy(),
                                  float(motion.p_z[c].detach()))  # fmt: skip
        s, e = int(motion.clip_start[c]), int(motion.clip_end[c]) + 1
        ep = max(ep, float(np.abs(motion.body_p[s:e].cpu().numpy() - pos).max()))
        eR = max(eR, float(np.abs(motion.body_R[s:e].cpu().numpy() - R).max()))
    check(f"g_t positions vs reference formula, {label} (m)", ep, 1e-4)
    check(f"g_t rotations vs reference formula, {label}", eR, 1e-4)
f = torch.randint(0, motion.num_frames, (512,), device=dev)
gp, gR = motion.targets(f)
check("targets() vs materialized arrays", float((gp - motion.body_p[f]).abs().max() + (gR - motion.body_R[f]).abs().max()), 1e-5)
(gp.sum() + gR.sum()).backward()
check("p gradients are finite and non-zero (missing = 1)", float(not all(t.grad is not None and t.grad.abs().sum() > 0 for t in
      (motion.p_body_pos, motion.p_body_ori, motion.p_z))), 0)  # fmt: skip
for t in (motion.p_body_pos, motion.p_body_ori, motion.p_z):
    t.grad = None
with torch.no_grad():
    for t in (motion.p_body_pos, motion.p_body_ori, motion.p_z):
        t.zero_()
motion.materialize()

# ---- 3: episode start and warm-up ----
C = len(motion.names)
env = TrackingSim(make_sim(robot), C, robot, motion, mdp, dev, eval_mode=True, randomize=False)
ids = torch.arange(C, device=dev)
env.reset(ids, motion.clip_start.clone())
env.refresh()
S = env.state()
check("start: joints at the default pose (rad)", float((S[4] - mdp.default_q).abs().max()), 1e-5)
check("start: root on the g_t pelvis (m)", float((S[0] - motion.root_p[motion.clip_start]).abs().max()), 1e-4)
f0 = env.f.clone()
a0 = torch.zeros(C, robot.num_actions, device=dev)
term_warm = torch.zeros(C, dtype=torch.bool, device=dev)
for k in range(rc.warmup_steps - 1):
    term_warm |= env.step(a0)["term"]
check(f"frame paused for {rc.warmup_steps} steps (frames moved)", float((env.f - f0).abs().max()), 0)
check("no termination during the warm-up (terminated worlds)", float(term_warm.sum()), 0)
out = env.step(a0)  # first step at psi = 1: zero actions, so the robots have fallen over by now
S1 = unflatten_state(out["s1"])
expect = mdp.termination(S1, env.f, ep=torch.full_like(env.ep_step, rc.warmup_steps))
check("termination after the warm-up == ReActor's checks (mismatches)", float((out["term"] != expect).sum()), 0)
print(f"  {int(out['term'].sum())}/{C} worlds terminated at the end of the warm-up (zero actions)", flush=True)
env.reset(ids, motion.clip_start.clone())
f0 = env.f.clone()
for k in range(rc.warmup_steps + 1):
    env.step(a0)
check("frame advances after the warm-up (1 = ok)", float(((env.f - f0) != 1).any()), 0)

# ---- 4: wrench against gravity, robot in the air ----
mass = float(env.sim.mj_model.body_subtreemass[env.wrench_gid])


def put(env, ids, S):
    """Write a state (root, joints) into worlds ids."""
    p, R, v, w, q, qd = S
    from blinkreactor.rotations import mat_to_quat

    env.sim.reset(ids)
    env.scene.reset(ids)
    env.robot.write_root_link_pose_to_sim(torch.cat((p + env.scene.env_origins[ids], mat_to_quat(R)), -1), env_ids=ids)
    env.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=ids)
    env.robot.write_joint_position_to_sim(q, env_ids=ids)
    env.robot.write_joint_velocity_to_sim(qd, env_ids=ids)
    env.robot.set_joint_position_target(q, env_ids=ids)
    env.refresh()


S = env.state()
# upright at the default pose with zero actions the robot moves as one rigid body, so the pelvis follows the center of mass
air = (S[0] + torch.tensor([0.0, 0.0, 3.0], device=dev), yaw_mat(S[1]), torch.zeros_like(S[2]), torch.zeros_like(S[3]),
       mdp.default_q.expand(C, -1).clone(), torch.zeros_like(S[5]))  # fmt: skip
put(env, ids, air)
a = torch.zeros(C, robot.num_actions, device=dev)
a[:, robot.num_joints + 2] = mass * 9.81 / rc.force_scale + rc.deadband  # heading-frame +z force = m g
out = env.step(a)
vz = unflatten_state(out["s1"])[2][:, 2]
check(f"root vertical velocity after one step with m g up ({mass:.1f} kg; free fall: {-9.81 * 0.02:.3f})", float(vz.abs().max()), 0.03)

# ---- 5: mirror symmetry (in the air: no contacts) ----
# The G1 model is not exactly left-right symmetric (inertias), so compare the error with and without the wrench.
mir = Mirror(robot, env.layout.slices, dev)
torch.manual_seed(1)
half = C // 2
S = air
Sm = mir.state(S)
S_mix = tuple(torch.cat((x[:half], xm[:half])) for x, xm in zip(S, Sm))
errs = []
for wscale in (0.0, 2.0):
    a = 0.5 * torch.randn(half, robot.num_actions, device=dev)
    a[:, robot.num_joints :] = wscale * torch.randn(half, 6, device=dev)
    a2 = torch.cat((torch.cat((a, mir.action(a))), torch.zeros(C - 2 * half, robot.num_actions, device=dev)))
    put(env, ids[: 2 * half], tuple(x for x in S_mix)) if C == 2 * half else put(env, ids, tuple(torch.cat((x, y[2 * half :])) for x, y in zip(S_mix, S)))
    S1 = unflatten_state(env.step(a2)["s1"])
    errs.append(float((flatten_state(mir.state(tuple(x[:half] for x in S1))) - flatten_state(tuple(x[half : 2 * half] for x in S1))).abs().max()))
print(f"mirror error without / with wrench: {errs[0]:.4f} / {errs[1]:.4f}", flush=True)
check("mirror: extra error from the wrench", max(errs[1] - errs[0], 0.0), 2e-3)

# ---- 6: one upper-level step ----
env.reset(ids, motion.clip_start.clone() + 5)
for _ in range(rc.warmup_steps + 3):
    out = env.step(torch.zeros(C, robot.num_actions, device=dev))
ul = UpperLevel(motion, mdp, robot, lr=1e-2)
s, fr, eps = out["s1"], env.f.clone(), env.ep_step.long()
l0 = float(ul.loss(s, fr, eps))
for _ in range(20):
    ul.step(s, fr, eps)
l1 = float(ul.loss(s, fr, eps))
print(f"upper-level loss {l0:.3f} -> {l1:.3f}", flush=True)
check("upper-level step decreases its loss (increase)", max(l1 - l0, 0.0), 0.0)
check("p_body_pos within its bound", float(motion.p_body_pos.norm(dim=-1).max() - rc.ul_delta_pos), 1e-6)
# ---- 7: feet stumble ----
import mujoco

from blinkreactor.rotations import mat_to_quat

mjm = mujoco.MjModel.from_xml_path(robot.mjcf_path)
mjd = mujoco.MjData(mjm)
torch.manual_seed(2)
S = env.state()
S = (S[0][:1], S[1][:1], torch.randn(1, 3, device=dev), torch.randn(1, 3, device=dev), S[4][:1] + 0.3 * torch.randn(1, robot.num_joints, device=dev),
     2 * torch.randn(1, robot.num_joints, device=dev))  # fmt: skip
p, R, v, w, q, qd = (x[0].double().cpu().numpy() for x in S)
mjd.qpos[:3], mjd.qpos[3:7], mjd.qpos[7:] = p, mat_to_quat(S[1])[0].double().cpu().numpy(), q
mjd.qvel[:3], mjd.qvel[3:6], mjd.qvel[6:] = v, R.T @ w, qd
mujoco.mj_forward(mjm, mjd)
bp, bR, bv, bw = mdp.kin.forward(*S)
fp, fR, fv, fw = (x[0, mdp.feet].cpu().double() for x in (bp, bR, bv, bw))
r_pt = torch.einsum("fij,pj->fpi", fR, mdp.sole.cpu().double())
x_pt, v_pt = fp[:, None] + r_pt, fv[:, None] + torch.linalg.cross(fw[:, None].expand_as(r_pt), r_pt)
ex, ev = 0.0, 0.0
for i, b in enumerate(rc.feet_bodies):
    bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, b)
    gs = [g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] == bid and mjm.geom_contype[g]]
    for k, front in enumerate((True, False)):  # toe = the two front spheres, heel = the two back ones
        sel = [g for g in gs if (mjm.geom_pos[g][0] > 0) == front]
        xm = np.mean([mjd.geom_xpos[g] for g in sel], 0)
        vm = np.zeros(6)
        vs = []
        for g in sel:
            mujoco.mj_objectVelocity(mjm, mjd, mujoco.mjtObj.mjOBJ_GEOM, g, vm, 0)
            vs.append(vm[3:].copy())
        ex = max(ex, float(np.abs(x_pt[i, k].numpy() - xm).max()))
        ev = max(ev, float(np.abs(v_pt[i, k].numpy() - np.mean(vs, 0)).max()))
check("sole toe/heel points vs MuJoCo foot spheres, position (m)", ex, 1e-4)
check("sole toe/heel points vs MuJoCo foot spheres, velocity (m/s)", ev, 1e-3)


def feet_costs(z_toe, z_heel, v_foot, w_foot):
    """One foot, level in yaw, pitched so that its toe and heel points are at z_toe / z_heel."""
    toe, heel = mdp.sole[0].cpu(), mdp.sole[1].cpu()
    th = math.atan2(z_heel - z_toe, float(toe[0] - heel[0]))  # pitch (toe down: positive about +y)
    c, s = math.cos(th), math.sin(th)
    Rf = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    zf = z_toe - float((Rf @ toe)[2])
    pf = torch.tensor([0.0, 0.0, zf])
    n = len(robot.tracked_bodies)
    bp = torch.zeros(1, n, 3, device=dev)
    bR = torch.eye(3, device=dev).expand(1, n, 3, 3).clone()
    bv, bw = torch.zeros(1, n, 3, device=dev), torch.zeros(1, n, 3, device=dev)
    bp[:, :, 2] = 1.0  # the other bodies and the other foot in the air
    i = mdp.feet[0]
    bp[0, i], bR[0, i], bv[0, i], bw[0, i] = pf.to(dev), Rf.to(dev), torch.tensor(v_foot, device=dev), torch.tensor(w_foot, device=dev)
    return float(mdp._feet(bp, bR, bv, bw))


st = feet_costs(0.005, 0.005, (0.5, 0.0, 0.0), (0.0, 0.0, 0.0))
check("flat foot sliding 0.5 m/s: no stumble", st, 0.01)
# toe-off: heel up 6 cm, rotating about the stationary toe (w about +y raises the heel when the foot is behind the toe)
L = float(mdp.sole[0, 0] - mdp.sole[1, 0])
wy = -2.0
# same pose, the foot velocity chosen so the toe point is still: v_foot = -w x r_toe
th = math.atan2(0.06, L)
Rf = torch.tensor([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
r_toe = Rf @ mdp.sole[0].cpu()
v_foot = (-torch.linalg.cross(torch.tensor([0.0, wy, 0.0]), r_toe)).tolist()
st = feet_costs(0.005, 0.065, v_foot, (0.0, wy, 0.0))
check("toe-off pivot (toe point still, heel rising): no stumble", st, 0.01)
st = feet_costs(0.005, 0.065, (0.8, 0.0, 0.0), (0.0, 0.0, 0.0))
check("toe scuffing forward at 0.8 m/s, heel up: stumble = 0.64 (error)", abs(st - 0.64), 0.05)
st = feet_costs(0.08, 0.08, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
check("swing foot in the air: no stumble", st, 0.01)
print("ALL OK" if ok else "SOME CHECKS FAILED")
