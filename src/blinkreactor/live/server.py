"""Rollouts of a retargeting checkpoint on clips that arrive as joint rotations (the live-editing server).

One simulated world in evaluation mode (no randomization or noise, as ``blinkreactor.evaluate``) on a one-clip
``SkeletonMotionLib`` whose frames are reserved up front and replaced in place for every request (``set_clip``), so the
simulator is built once. Each request re-runs the clip from its first frame: the default-pose warm-up, then the
policy tracking g_t(p). Output poses are in the rig's world: the converter's 90 deg yaw correction is undone.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from blinkreactor.skeleton import SkeletonClip, convert_skeleton, robot_skeleton
from blinkreactor.skeleton.sources import SOMA_JOINTS, SOMA_K
from blinkreactor.skeleton.spark import _R_UPRIGHT, _R_YAW, JOINTS

RIG_K = {"smplx": np.broadcast_to(_R_UPRIGHT.as_matrix(), (len(JOINTS), 3, 3)), "soma": SOMA_K}
"""Rig -> constant joint-frame correction K (R_smplx = G K, see SkeletonClip.from_world): an SMPL-X rig's rest pose is
the SMPL-X T-pose; SOMA's joint frames come from the BONES-SEED fit."""
_UNYAW = _R_YAW.inv()


class LiveRetargeter:
    def __init__(self, ckpt_path: str, device: str = "cuda:0", max_seconds: float = 60.0, robot_name: str | None = None):
        from blinkreactor import networks
        from blinkreactor.dr import XiLayout
        from blinkreactor.env import TrackingSim, make_sim
        from blinkreactor.kinematics import Kinematics
        from blinkreactor.mdp import make_mdp
        from blinkreactor.networks import Policy, policy_kwargs
        from blinkreactor.retarget import SkeletonMotionLib
        from blinkreactor.robot import get_robot

        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        a_ = ck["args"]
        run_json = os.path.join(os.path.dirname(ckpt_path), "args.json")
        name = robot_name or a_.get("robot")
        if not name and os.path.exists(run_json):
            with open(run_json) as fh:
                name = json.load(fh).get("robot")
        name = name or "g1_retarget"
        self.robot = robot = get_robot(name)
        assert robot.retarget is not None, f"{name} is not a retargeting robot"
        self.device = device
        self.skel = robot_skeleton(name)
        self.calib_cache: dict = {}
        self.W = robot.retarget.warmup_steps
        self.cap = int(max_seconds * 50)
        # placeholder clip of cap frames: the default rest pose, standing (replaced by every request)
        stand = np.zeros((len(JOINTS), 3, 3)) + _R_UPRIGHT.as_matrix()
        dummy = SkeletonClip(np.broadcast_to(stand, (self.cap, *stand.shape)).copy(), np.tile([0.0, 0.0, 0.9], (self.cap, 1)),
                             self._smplx_rest(), 50.0)  # fmt: skip
        arrays = convert_skeleton(dummy, self.skel, self.calib_cache, compact=True)
        kin = Kinematics(robot, device)
        self.motion = SkeletonMotionLib([dict(arrays, name="live")], robot, kin, device)
        self.mdp = make_mdp(robot, kin, self.motion, XiLayout(robot, device).dim)
        self.env = TrackingSim(make_sim(robot), 1, robot, self.motion, self.mdp, device, eval_mode=True, randomize=False)
        networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
        widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))
        self.K, self.H = a_["goal_frames"], a_["hist"]
        self.pi = Policy(self.mdp.obs_dim, self.motion.goal_dim(self.K), robot.num_actions, hist=self.H,
                         enc_hidden=widths("enc_hidden", "2048,1024,512,256"), dec_hidden=widths("dec_hidden", "2048,1024,512,256"),
                         **policy_kwargs(a_, robot)).to(device)  # fmt: skip
        self.pi.load_state_dict(ck["pi"])
        self.pi.eval()
        self.p = ck.get("retarget_p")
        if self.p is not None:
            self.motion.load_p(self.p)
            pz = self.p["p_z"].float()
            self.p_z_default = float(pz.median()) if len(pz) else 0.0
        else:
            self.p_z_default = 0.0
        # CPU MuJoCo for the visual body poses of the recorded states
        self.mj = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.mjd = mujoco.MjData(self.mj)
        self.vis_geoms = [g for g in range(self.mj.ngeom) if self.mj.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and self.mj.geom_contype[g] == 0]
        self.vis_bodies = sorted({int(self.mj.geom_bodyid[g]) for g in self.vis_geoms})
        print(f"[live] {name}: checkpoint {ckpt_path}, up to {max_seconds:.0f} s per clip, warm-up {self.W} steps", flush=True)

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def _smplx_rest() -> np.ndarray:
        """A nominal SMPL-X rest skeleton (only for the placeholder clip)."""
        return np.array([[0, -0.35, 0], [0.06, -0.44, 0], [-0.06, -0.44, 0], [0, -0.25, 0], [0.1, -0.82, 0], [-0.1, -0.82, 0],
                         [0, -0.12, 0], [0.09, -1.22, 0], [-0.09, -1.22, 0], [0, -0.07, 0], [0.11, -1.28, 0.1], [-0.11, -1.28, 0.1],
                         [0, 0.12, 0], [0.08, 0.04, 0], [-0.08, 0.04, 0], [0, 0.22, 0], [0.18, 0.06, 0], [-0.18, 0.06, 0],
                         [0.45, 0.06, 0], [-0.45, 0.06, 0], [0.7, 0.06, 0], [-0.7, 0.06, 0]], dtype=float)  # fmt: skip

    def p_z_for(self, name: str | None) -> tuple[float, str | None]:
        """Learned height offset of the training clip ``name`` (exact, or the clip path ends with it), else the median."""
        if name and self.p is not None:
            names = self.p["names"]
            key = name.removesuffix(".npz")
            for i, n in enumerate(names):
                if n == key or n.endswith("/" + key) or os.path.basename(n).removesuffix("_retargeted") == key.removesuffix("_retargeted"):
                    return float(self.p["p_z"][i]), n
        return self.p_z_default, None

    def clip_from_world(self, rig: str, G, pelvis, rest, fps: float) -> SkeletonClip:
        """A Blender / BVH rig's world rotations relative to its rest pose (n, 22, 3, 3), pelvis (n, 3) and rest joint
        positions (22, 3), meters, Z-up, in spark.JOINTS order."""
        if rig not in RIG_K:
            raise ValueError(f"unknown rig {rig!r} ({', '.join(RIG_K)})")
        rest = np.asarray(rest, dtype=np.float64)
        return SkeletonClip.from_world(G, pelvis, rest, RIG_K[rig], fps, calib_key=rig.encode() + np.round(rest, 4).tobytes())

    # ------------------------------------------------------------------ rollout
    GRAPH_STEPS = 10
    """Control steps per CUDA-graph replay. A step is hundreds of small kernels (policy, 4 physics substeps, the MDP
    terms); launched one by one they take ~20 ms per step on a shared GPU, a replayed graph ~1-2 ms."""

    def _init_graph(self) -> None:
        env, dev = self.env, self.device
        n_rec = self.cap + self.W + self.GRAPH_STEPS
        self.g = {
            "f": env.f.clone(), "ep_step": env.ep_step.clone(), "a_prev": env.a_prev.clone(),
            "hist": torch.zeros(1, self.H, self.mdp.obs_dim, device=dev), "k": torch.zeros(1, dtype=torch.long, device=dev),
            "rec_q": torch.zeros(n_rec, self.mj.nq, device=dev), "rec_fail": torch.zeros(n_rec, dtype=torch.bool, device=dev),
            "rec_f": torch.zeros(n_rec, dtype=torch.long, device=dev),
        }  # fmt: skip
        env.f, env.ep_step, env.a_prev = self.g["f"], self.g["ep_step"], self.g["a_prev"]
        self.graph = None

    def _core(self) -> None:
        """One control step on static tensors: observe, policy, record the state, simulate, evaluation flags."""
        from blinkreactor.rotations import mat_to_quat

        env, m, g = self.env, self.motion, self.g
        S = env.state()
        o = env.observe()
        h = g["hist"]
        fresh = (env.ep_step == 0)[:, None, None]
        h_new = torch.where(fresh, o.unsqueeze(1).expand_as(h), torch.cat((h[:, 1:], o.unsqueeze(1)), 1))
        h.copy_(h_new)
        a = self.pi(h_new, m.goal(env.f, self.K, env.ep_step))
        g["rec_q"].index_copy_(0, g["k"], torch.cat((S[0], mat_to_quat(S[1]), S[4]), -1))
        g["rec_fail"].index_copy_(0, g["k"], env.failed_eval)
        g["rec_f"].index_copy_(0, g["k"], env.f - m.clip_start[:1])
        out = env.step_core(a)
        env.failed_eval |= out["term"] & ~env.done_eval
        env.done_eval |= out["done"]
        g["k"].add_(1)
        g["f"].copy_(torch.minimum(env.f, m.clip_end[:1] - 1)), g["ep_step"].copy_(env.ep_step), g["a_prev"].copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = g["f"], g["ep_step"], g["a_prev"]

    def _replay(self) -> None:
        """GRAPH_STEPS control steps (captured on the first call, after eager warm-up steps)."""
        if self.graph is not None:
            self.graph.replay()
            return
        import warp as wp
        from mjlab.sim.sim_data import TorchArray

        for _ in range(3):  # warm-up on the default stream (allocations, lazy modules)
            self._core()
        torch.cuda.synchronize()
        t0 = time.time()
        graph = torch.cuda.CUDAGraph()
        setitem, self.env.sim.use_cuda_graph = TorchArray.__setitem__, False  # as train.py collect_graphed_step
        TorchArray.__setitem__ = lambda arr, idx, value: arr._tensor.__setitem__(idx, value)
        try:
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        for _ in range(self.GRAPH_STEPS):
                            self._core()
                    finally:
                        self.wp_graph = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, self.env.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        self.graph = graph
        print(f"[live] captured {self.GRAPH_STEPS} control steps in a CUDA graph ({time.time() - t0:.1f} s)", flush=True)

    @torch.no_grad()
    def rollout(self, clip: SkeletonClip, name: str | None = None, should_abort: Callable[[], bool] | None = None) -> dict | None:
        """Track ``clip`` from its first frame. Returns per control step (warm-up included; ``ref_frame`` maps each
        step to the clip frame at 50 Hz) the visual bodies' world poses, the alive flag and the targets g_t(p);
        None if ``should_abort`` turned true (polled between graph replays)."""
        t0 = time.time()
        arrays = convert_skeleton(clip, self.skel, self.calib_cache, compact=True)
        p_z, matched = self.p_z_for(name)
        T = self.motion.set_clip(0, arrays, p_z=p_z)
        t_conv = time.time() - t0
        m, env, dev = self.motion, self.env, self.device
        if not hasattr(self, "g"):
            self._init_graph()
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(torch.zeros(1, dtype=torch.long, device=dev), m.clip_start[:1].clone())
        self.g["k"].zero_()
        steps = self.W + T - 1
        if self.graph is None:  # the capture's warm-up steps ran eagerly: start over
            self._replay()
            env.done_eval[:] = False
            env.failed_eval[:] = False
            env.reset(torch.zeros(1, dtype=torch.long, device=dev), m.clip_start[:1].clone())
            self.g["k"].zero_()
        for r in range((steps + self.GRAPH_STEPS - 1) // self.GRAPH_STEPS):
            if should_abort is not None and r % 3 == 0 and should_abort():
                return None
            self._replay()
        qpos = self.g["rec_q"][:steps].double().cpu().numpy()
        alive = ~self.g["rec_fail"][:steps].cpu().numpy()
        ref_f = self.g["rec_f"][:steps].int().cpu().numpy()
        t_sim = time.time() - t0 - t_conv
        # visual body poses (CPU kinematics), back in the rig's world (undo the yaw correction)
        nb = len(self.vis_bodies)
        pos = np.zeros((steps, nb, 3), dtype=np.float32)
        quat = np.zeros((steps, nb, 4), dtype=np.float32)
        for k in range(steps):
            self.mjd.qpos[:] = qpos[k]
            mujoco.mj_kinematics(self.mj, self.mjd)
            pos[k] = self.mjd.xpos[self.vis_bodies]
            quat[k] = self.mjd.xquat[self.vis_bodies]
        pos = _UNYAW.apply(pos.reshape(-1, 3)).reshape(pos.shape).astype(np.float32)
        quat = (_UNYAW * R.from_quat(quat.reshape(-1, 4), scalar_first=True)).as_quat(scalar_first=True).reshape(quat.shape).astype(np.float32)
        s0 = int(m.clip_start[0])
        tgt = m.body_p[s0 : s0 + T].cpu().numpy()
        tgt = _UNYAW.apply(tgt.reshape(-1, 3)).reshape(tgt.shape).astype(np.float32)
        info = {"frames": T, "steps": steps, "warmup": self.W, "failed": bool(not alive[-1]), "p_z": p_z, "p_clip": matched,
                "t_convert": round(t_conv, 3), "t_sim": round(t_sim, 3), "t_total": round(time.time() - t0, 3)}  # fmt: skip
        return {"info": info, "body_pos": pos, "body_quat": quat, "alive": alive, "ref_frame": ref_f, "targets": tgt, "qpos": qpos.astype(np.float32)}

    # ------------------------------------------------------------------ robot description for the viewer
    def robot_meshes(self) -> tuple[dict, dict]:
        """Visual meshes of the robot: per geom its body (index into the posed bodies), color, local pose, vertices and
        faces (in the geom frame)."""
        mj, geoms, arrays = self.mj, [], {}
        for i, g in enumerate(self.vis_geoms):
            mid = int(mj.geom_dataid[g])
            va, vn, fa, fn = mj.mesh_vertadr[mid], mj.mesh_vertnum[mid], mj.mesh_faceadr[mid], mj.mesh_facenum[mid]
            arrays[f"v{i}"] = mj.mesh_vert[va : va + vn].astype(np.float32)
            arrays[f"f{i}"] = mj.mesh_face[fa : fa + fn].astype(np.int32)
            rgba = mj.mat_rgba[mj.geom_matid[g]] if mj.geom_matid[g] >= 0 else mj.geom_rgba[g]
            geoms.append({"body": self.vis_bodies.index(int(mj.geom_bodyid[g])), "rgba": [float(x) for x in rgba],
                          "pos": mj.geom_pos[g].tolist(), "quat": mj.geom_quat[g].tolist()})  # fmt: skip
        bodies = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, b) for b in self.vis_bodies]
        tracked = list(self.robot.tracked_bodies)
        return {"robot": self.robot.name, "bodies": bodies, "geoms": geoms, "tracked": tracked, "fps": 50, "warmup": self.W,
                "max_frames": self.cap, "joints": list(JOINTS),
                "rigs": {"smplx": list(JOINTS), "soma": [SOMA_JOINTS[j] for j in JOINTS]}}, arrays  # fmt: skip

