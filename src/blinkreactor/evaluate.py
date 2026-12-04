"""Checkpoint evaluation (SuperMimic paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.

Run as a watcher: ``python -m blinkreactor.evaluate --run_dir logs/<run> --watch``.

Robustness: ``--dr_from <robot>`` evaluates under that robot's training randomization and sensing
(``self`` for the evaluated robot's own), still one start per clip from its first frame;
``--repeats n`` runs every clip n times to average the randomness.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default=None, help="robot package under blinkreactor/ (default: the run's, else g1)")
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
parser.add_argument("--clips_file", type=str, default=None, help="only these clips: a text file of clip names (one per line, relative to --motion_dir, without .npz)")
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
parser.add_argument("--dr_from", type=str, default=None, help="evaluate under this robot's training randomization ('self': own)")
parser.add_argument("--dr_parts", type=str, default="all", choices=["all", "dynamics", "sensing"],
                    help="with --dr_from: take only its simulator randomization or only its sensing")
parser.add_argument("--repeats", type=int, default=1, help="rollouts per clip")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--sample", type=int, default=0,
                    help="evaluate a fixed random sample of this many clips (seeded) instead of all; 0: all")
parser.add_argument("--max_clip_s", type=float, default=0.0,
                    help="with --sample: draw only clips up to this long (s), which bounds the evaluation time; 0: any length")
parser.add_argument("--converge", action="store_true",
                    help="with --watch: stop once the evaluation return has converged and write <run_dir>/CONVERGED.json "
                         "(train.py stops at its next log step when that file appears)")  # fmt: skip
parser.add_argument("--patience", type=int, default=5,
                    help="converged: the last --patience evaluations improve on the best before them by less than --min_delta")
parser.add_argument("--min_delta", type=float, default=0.002)
parser.add_argument("--converge_after", type=int, default=20000,
                    help="no convergence before this iteration (the upper level starts at 10%% of training)")
args = parser.parse_args()

import dataclasses
import re

import numpy as np
import torch

import blinkreactor.networks as networks
from blinkreactor.dr import XiLayout
from blinkreactor.env import TrackingSim, make_sim
from blinkreactor.kinematics import Kinematics
from blinkreactor.mdp import make_mdp
from blinkreactor.motion import MotionLib
from blinkreactor.networks import Policy, policy_kwargs
from blinkreactor.robot import RobotSpec, get_robot


def transfer_dr(target: RobotSpec, source: RobotSpec, parts: str = "all") -> RobotSpec:
    """``source``'s randomization and/or sensing on ``target``. PD-gain ranges are given per actuator group,
    so each target group takes the range of the source entry that covers most of its joints."""
    if parts == "sensing":
        return dataclasses.replace(target, sensing=source.sensing)
    if parts == "dynamics":
        return dataclasses.replace(transfer_dr(target, source), sensing=target.sensing)
    if target.name == source.name:
        return target
    src_acts = source.robot_cfg().articulation.actuators
    tgt_acts = target.robot_cfg().articulation.actuators
    joints = lambda act, names: {n for n in names if any(re.fullmatch(p, n) for p in act.target_names_expr)}  # noqa: E731
    entries = [(set().union(*(joints(src_acts[i], source.joint_names) for i in ids)), kp, kd) for ids, kp, kd in source.dr.pd_gain_scale]
    groups: dict[int, list[int]] = {}
    for i, act in enumerate(tgt_acts):
        tj = joints(act, target.joint_names)
        best = max(range(len(entries)), key=lambda e: len(tj & entries[e][0]))
        groups.setdefault(best, []).append(i)
    pd = tuple((tuple(ids), entries[e][1], entries[e][2]) for e, ids in sorted(groups.items()))
    dr = dataclasses.replace(source.dr, pd_gain_scale=pd)
    return dataclasses.replace(target, dr=dr, sensing=source.sensing, com_range=source.com_range)


torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(args.seed)
dev = "cuda:0"
_run_json = os.path.join(args.run_dir, "args.json")
robot = get_robot(args.robot or (json.load(open(_run_json)).get("robot", "g1") if os.path.exists(_run_json) else "g1"))
if args.dr_from:
    robot = transfer_dr(robot, robot if args.dr_from == "self" else get_robot(args.dr_from), args.dr_parts)
    print("pd_gain_scale on this robot:", robot.dr.pd_gain_scale)
kin = Kinematics(robot, dev)
_run_md = json.load(open(_run_json)).get("motion_dir") if os.path.exists(_run_json) else None
_md = args.motion_dir or _run_md or robot.motion_dir
if args.clips_file is None and os.path.exists(_run_json):  # the run's own training clips
    with open(_run_json) as _fh:
        args.clips_file = json.load(_fh).get("clips_file")
robot = dataclasses.replace(robot, motion_dir=_md)  # clip names relative to the motion directory in use (p_z matching)
if args.clips_file or args.sample:  # a subset (names stay relative to the motion dir, so p_z still matches)
    from blinkreactor.retarget import SkeletonMotionLib

    if args.clips_file:
        _files = [os.path.join(_md, ln.strip() + ".npz") for ln in open(args.clips_file) if ln.strip()]
    else:
        _files = sorted(glob.glob(os.path.join(_md, robot.motion_glob), recursive=True))
    if args.sample:
        import numpy as _np

        if args.max_clip_s > 0:
            def _seconds(f):
                with _np.load(f, mmap_mode="r") as z:
                    return z["body_pos_w"].shape[0] / float(z["fps"])

            _files = [f for f in _files if _seconds(f) <= args.max_clip_s]
        _rng = _np.random.default_rng(args.seed)
        _files = sorted(_rng.choice(_files, min(args.sample, len(_files)), replace=False).tolist())
        print(f"[eval] fixed sample of {len(_files)} clips (seed {args.seed}, up to {args.max_clip_s or 'any'} s)", flush=True)
    motion = SkeletonMotionLib(_files, robot, kin, dev) if robot.retarget is not None else MotionLib(_files, kin, dev, robot.load_motion)
else:
    motion = MotionLib.from_dir(_md, robot, kin, dev)  # default: the run's motion set
mdp = make_mdp(robot, kin, motion, XiLayout(robot, dev).dim)
C = len(motion.names)
N = C * args.repeats
clip_of = torch.arange(N, device=dev) % C


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    a_ = ck["args"]
    K, Hh = a_["goal_frames"], a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))  # noqa: E731
    if ck.get("retarget_p") is not None:  # the checkpoint's own targets g_t(p)
        motion.load_p(ck["retarget_p"])
    if robot.retarget is not None:  # the residual wrench the checkpoint was trained with (0 after --wrench_anneal)
        from blinkreactor.retarget import set_wrench_gain

        set_wrench_gain(1.0 if ck.get("wrench_gain") is None else ck["wrench_gain"], dev)
    pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_actions, hist=Hh, enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
                dec_hidden=widths("dec_hidden", "2048,1024,512,256"), **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
    pi.load_state_dict(ck["pi"])
    pi.eval()
    ids = torch.arange(N, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start[clip_of].clone())
    clip_end = motion.clip_end[clip_of]
    ret = torch.zeros(N, device=dev)
    steps = torch.zeros(N, device=dev)
    hist = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    while not bool(env.done_eval.all()):
        S = env.state()
        o = env.observe()
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        a = pi(hist, motion.goal(env.f, K, env.ep_step))
        alive = ~env.done_eval.clone()
        if record:
            from blinkreactor.rotations import mat_to_quat

            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
            traj.setdefault("ep_step", []).append(env.ep_step.cpu())
            if robot.retarget is not None:
                traj.setdefault("a", []).append(a.cpu())
        out = env.step(a)
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    clip_len = motion.clip_len[clip_of] + (robot.retarget.warmup_steps if robot.retarget is not None else 0)  # + paused steps
    norm = ret / ((clip_len - 1).float() * mdp.max_step_reward)
    norm_c = norm.view(args.repeats, C).mean(0)
    fail_c = env.failed_eval.view(args.repeats, C).float().mean(0)
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / ((clip_len - 1).sum() * mdp.max_step_reward)).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "fail_rate": env.failed_eval.float().mean().item(),
        "failed": [motion.names[i] for i in (fail_c > 0).nonzero().flatten().tolist()],
        "per_clip": {motion.names[i]: round(norm_c[i].item(), 4) for i in range(C)},
        "per_clip_fail_rate": {motion.names[i]: round(fail_c[i].item(), 3) for i in range(C) if fail_c[i] > 0},
    }
    if record:
        # retargeting: the targets g_t(p) of the tracked bodies instead of reference joint angles
        ref = ({"ref_body_p": motion.body_p.cpu().numpy(), "ref_body_R": motion.body_R.cpu().numpy(),
                "body_names": np.array(robot.tracked_bodies), "joint_names": np.array(robot.joint_names),
                **{k: (v.numpy() if torch.is_tensor(v) else np.array(v)) for k, v in motion.p_state().items() if k != "names"}}
               if robot.retarget is not None else {"ref_q": motion.q.cpu().numpy()})  # fmt: skip
        np.savez_compressed(record, names=np.array(motion.names), **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), **ref,
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return res


sim_cfg = make_sim(robot)
env = TrackingSim(sim_cfg, N, robot, motion, mdp, dev, eval_mode=True, randomize=args.dr_from is not None)
if args.ckpt:
    ck = torch.load(args.ckpt, map_location=dev)
    res = evaluate(env, ck, args.record)
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
    if args.record is None:  # per-clip results next to the checkpoint
        tag = f"dr-{args.dr_from or 'none'}{'' if args.dr_parts == 'all' else '-' + args.dr_parts}_x{args.repeats}"
        json.dump(res, open(args.ckpt.replace(".pt", f"_eval_{tag}.json"), "w"), indent=1)
    sys.exit(0)
def converged(csv_path: str) -> bool:
    """Plateau test on the evaluations so far (iteration order): the last --patience returns improve on the best before
    them by less than --min_delta. Writes <run_dir>/CONVERGED.json; the reported convergence point is the best
    checkpoint (its iteration and training time), the stop point the current one."""
    with open(csv_path) as fh:
        rows = [ln.split(",") for ln in fh.read().strip().splitlines()[1:]]
    rows = sorted(((int(r[0]), float(r[1]), float(r[4]), int(r[6])) for r in rows), key=lambda r: r[0])
    P = args.patience
    if len(rows) <= P or rows[-1][0] < args.converge_after:
        return False
    before, window = rows[:-P], rows[-P:]
    best = max(before, key=lambda r: r[2])
    if max(r[2] for r in window) >= best[2] + args.min_delta:
        return False
    info = {"converged_iteration": best[0], "converged_train_wall_h": best[1], "norm_return": best[2], "n_failed": best[3],
            "stopped_at_iteration": rows[-1][0], "stopped_train_wall_h": rows[-1][1], "patience": P,
            "min_delta": args.min_delta, "eval_clips": C, "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    with open(os.path.join(args.run_dir, "CONVERGED.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"[eval] converged: best return {best[2]:.4f} at it {best[0]} ({best[1]:.2f} h); no gain >= {args.min_delta} "
          f"in the {P} evaluations up to it {rows[-1][0]} -> CONVERGED.json", flush=True)  # fmt: skip
    return True


out_csv = os.path.join(args.run_dir, "eval.csv")
done = set()
if os.path.exists(out_csv):
    done = {int(l.split(",")[0]) for l in open(out_csv).read().strip().splitlines()[1:]}
else:
    open(out_csv, "w").write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
while True:
    ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))[:: args.every]
    todo = [c for c in ckpts if int(os.path.basename(c)[5:11]) not in done]
    for c in todo:
        it = int(os.path.basename(c)[5:11])
        ck = torch.load(c, map_location=dev)
        t0 = time.time()
        res = evaluate(env, ck)
        line = f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}\n"
        open(out_csv, "a").write(line)
        json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
        print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time() - t0:.0f}s)", flush=True)
        done.add(it)
        if args.converge and converged(out_csv):
            sys.exit(0)
    if not args.watch:
        break
    time.sleep(60)
