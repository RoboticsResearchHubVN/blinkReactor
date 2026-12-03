"""Accuracy, physical-plausibility and reliance-on-assistance metrics of retargeting rollouts, from evaluator records
(``python -m blinkreactor.evaluate --run_dir <run> --ckpt <ckpt> --record rec.npz``; CPU only).

The normalized return measures the robot against the targets g_t(p), which the upper level moves towards what the
robot achieves, so it is not comparable between runs whose offsets p differ. These metrics also measure the robot
against the nominal targets g_t(0) (the SPARK-calibrated human motion, the same for every run), and against g_t(p).
Over the alive control steps after the warm-up of every clip:

  pos_cm      RMS error of the tracked bodies relative to the pelvis (shape), vs g(0) and vs g(p)
  ori_deg     RMS orientation error of the tracked bodies (swing angle for knees and elbows, as in the reward)
  root_cm     RMS global pelvis position error (drift), vs g(0) and vs g(p)
  wrench_F    mean residual root force (N) and in % of the robot's weight; frac_F10: steps with |F| > 10 % of the weight
  wrench_T    mean residual root torque (N m)
  slip_cm_s   horizontal ankle speed while the ankle is in contact (origin below CONTACT_Z)
  pen_mm      mean ankle-height deficit below the flat-foot height (ground penetration proxy)
  failed      clips whose episode terminated before the end

    uv run python tools/retarget_metrics.py rec_a.npz rec_b.npz --motion_dir data/lafan1_human_g1 --out results/metrics_x
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os

import numpy as np
import torch

from blinkreactor.kinematics import Kinematics
from blinkreactor.retarget import SkeletonMotionLib, rot_err_sq, wrench_from_action
from blinkreactor.robot import get_robot
from blinkreactor.rotations import quat_to_mat

CONTACT_Z, FLAT_Z = 0.045, 0.033


def robot_weight(robot) -> float:
    import mujoco

    return float(sum(mujoco.MjModel.from_xml_path(robot.mjcf_path).body_mass)) * 9.81


def nominal_targets(robot, kin, motion_dir: str, names: list[str]):
    files = [os.path.join(motion_dir, n + ".npz") for n in names]
    m = SkeletonMotionLib(files, dataclasses.replace(robot, motion_dir=motion_dir), kin, "cpu")
    assert m.names == names, "clip set of the record differs from --motion_dir"
    m.materialize()  # p = 0
    return m.body_p.clone(), m.body_R.clone(), m


@torch.no_grad()
def metrics(rec_path: str, robot, kin, nom_cache: dict, motion_dir: str) -> dict:
    r = np.load(rec_path)
    names = [str(x) for x in r["names"]]
    key = (motion_dir, tuple(names))
    if key not in nom_cache:
        nom_cache[key] = nominal_targets(robot, kin, motion_dir, names)
    g0p, g0R, m = nom_cache[key]
    gpp, gpR = torch.as_tensor(r["ref_body_p"]), torch.as_tensor(r["ref_body_R"])
    T, N = r["alive"].shape
    W, J = robot.retarget.warmup_steps, robot.num_joints
    alive = torch.as_tensor(r["alive"]) & (torch.as_tensor(r["ep_step"]) >= W)
    f = torch.as_tensor(r["f"]).long()
    rp, rq, q = (torch.as_tensor(r[k]) for k in ("root_p", "root_quat", "q"))
    a = torch.as_tensor(r["a"])
    weight = robot_weight(robot)
    swing = torch.tensor([b in robot.retarget.swing_bodies for b in robot.tracked_bodies])
    axis = torch.tensor(robot.retarget.swing_axis)
    acc = {k: torch.zeros(N, dtype=torch.float64) for k in
           ("n", "pos0", "posp", "ori0", "orip", "root0", "rootp", "F", "T", "F10", "slip", "nslip", "pen")}  # fmt: skip
    prev_ank = None
    for t0 in range(0, T, 2048):
        sl = slice(t0, min(T, t0 + 2048))
        tt = sl.stop - sl.start
        P, R = rp[sl].reshape(-1, 3), quat_to_mat(rq[sl].reshape(-1, 4))
        z = torch.zeros_like(P)
        qq = q[sl].reshape(-1, J)
        bp, bR = kin.forward(P, R, z, z, qq, torch.zeros_like(qq))[:2]
        bp, bR = bp.view(tt, N, -1, 3), bR.view(tt, N, -1, 3, 3)
        ff = f[sl]
        al = alive[sl].double()
        for tag, gp_all, gR_all in (("0", g0p, g0R), ("p", gpp, gpR)):
            gp, gR = gp_all[ff], gR_all[ff]
            e_shape = ((bp - bp[..., :1, :]) - (gp - gp[..., :1, :])).norm(dim=-1)
            acc["pos" + tag] += (al * (e_shape**2).mean(-1)).sum(0)
            acc["ori" + tag] += (al * rot_err_sq(gR, bR, swing, axis).mean(-1)).sum(0)
            acc["root" + tag] += (al * ((bp[..., 0, :] - gp[..., 0, :]) ** 2).sum(-1)).sum(0)
        Fv, Tv = wrench_from_action(a[sl], robot.retarget, J)
        Fn, Tn = Fv.norm(dim=-1).double(), Tv.norm(dim=-1).double()
        acc["F"] += (al * Fn).sum(0)
        acc["T"] += (al * Tn).sum(0)
        acc["F10"] += (al * (Fn > 0.1 * weight)).sum(0)
        acc["n"] += al.sum(0)
        ank = bp[..., [robot.tracked_bodies.index("left_ankle_roll_link"), robot.tracked_bodies.index("right_ankle_roll_link")], :]
        ank = ank.double()
        acc["pen"] += (al[..., None] * (FLAT_Z - ank[..., 2]).clamp(min=0)).sum((0, 2))
        seq = ank if prev_ank is None else torch.cat((prev_ank, ank), 0)
        v = (seq[1:, ..., :2] - seq[:-1, ..., :2]).norm(dim=-1) / 0.02
        c = (seq[1:, ..., 2] < CONTACT_Z).double()
        a2 = (alive[max(0, t0 - 1) : sl.stop].double()[1:] if prev_ank is not None else al[1:])[..., None]
        acc["slip"] += (a2 * c * v).sum((0, 2))
        acc["nslip"] += (a2 * c).sum((0, 2))
        prev_ank = ank[-1:]
    n = acc["n"].clamp(min=1)
    clip_steps = (m.clip_len.double() - 1).clamp(min=1)
    failed = (acc["n"] < clip_steps - 1)
    per = lambda k: acc[k] / n  # noqa: E731
    out = {
        "record": rec_path,
        "clips": N,
        "failed": int(failed.sum()),
        "pos_cm_vs_g0": 100 * math.sqrt(float((acc["pos0"].sum() / n.sum()))),
        "pos_cm_vs_gp": 100 * math.sqrt(float((acc["posp"].sum() / n.sum()))),
        "ori_deg_vs_g0": math.degrees(math.sqrt(float(acc["ori0"].sum() / n.sum()))),
        "ori_deg_vs_gp": math.degrees(math.sqrt(float(acc["orip"].sum() / n.sum()))),
        "root_cm_vs_g0": 100 * math.sqrt(float(acc["root0"].sum() / n.sum())),
        "root_cm_vs_gp": 100 * math.sqrt(float(acc["rootp"].sum() / n.sum())),
        "wrench_F_N": float(acc["F"].sum() / n.sum()),
        "wrench_F_pct_weight": 100 * float(acc["F"].sum() / n.sum()) / weight,
        "frac_F10": float(acc["F10"].sum() / n.sum()),
        "wrench_T_Nm": float(acc["T"].sum() / n.sum()),
        "slip_cm_s": 100 * float(acc["slip"].sum() / acc["nslip"].sum().clamp(min=1)),
        "pen_mm": 1000 * float(acc["pen"].sum() / (2 * n.sum())),
        "per_clip": {names[i]: {"pos_cm_vs_g0": round(100 * math.sqrt(float(per("pos0")[i])), 2),
                                "wrench_F_pct_weight": round(100 * float(per("F")[i]) / weight, 2),
                                "frac_F10": round(float(per("F10")[i]), 3), "failed": bool(failed[i])}
                     for i in range(N)},  # fmt: skip
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--motion_dir", required=True, help="the motion set of the records (for the nominal targets g(0))")
    ap.add_argument("--robot", default="g1_retarget")
    ap.add_argument("--out", default=None, help="write <out>.json and <out>.md")
    a = ap.parse_args()
    robot = get_robot(a.robot)
    kin = Kinematics(robot, "cpu")
    cache, res = {}, []
    for rec in a.records:
        res.append(metrics(rec, robot, kin, cache, a.motion_dir))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[-1].items() if k != "per_clip"}), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)
        cols = ["pos_cm_vs_g0", "pos_cm_vs_gp", "ori_deg_vs_g0", "ori_deg_vs_gp", "root_cm_vs_g0", "wrench_F_pct_weight",
                "frac_F10", "wrench_T_Nm", "slip_cm_s", "pen_mm", "failed"]  # fmt: skip
        lines = ["| record | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for r in res:
            lines.append(f"| {r['record']} | " + " | ".join(f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
        open(a.out + ".md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
