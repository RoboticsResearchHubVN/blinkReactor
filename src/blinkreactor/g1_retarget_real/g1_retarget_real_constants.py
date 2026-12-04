"""G1 retargeting on the robot that a deployed tracking policy actually drives: ``g1_retarget`` plus joint friction and
self-collisions, so that the retargeted motions are feasible for the real robot rather than for an idealized one.

The plain G1 model of ``g1_retarget`` has neither: its retargeted motions can pass the arms through the torso and the
hands through the thighs (3-5 % of the LAFAN1 frames), and a tracking policy trained for the real robot then falls at
those moments (see InstantTrack's g1_real robot and deploy/sim2sim.py). Here:

- nominal joint friction of Unitree's actuator model (unitree_rl_lab ``unitree_actuators.py``: Fs as MuJoCo friction
  loss, Fd as joint damping; N7520-14.3 1.6 / 0.16, N7520-22.5 2.4 / 0.24, N5020-16 and W4010-25 0.6 / 0.06);
- self-collisions between box proxies (85 % of each collision mesh's bounding box) of the arms vs the trunk and thighs,
  and the shins and feet of one leg vs the other's; the meshes keep touching only the ground.

Use with ``--wrench_anneal`` so that the final policy retargets without the residual wrench.
"""

import dataclasses
import re

import mujoco
import numpy as np

from blinkreactor.g1 import g1_constants as g1
from blinkreactor.g1_retarget.g1_retarget_constants import SPEC as RT_SPEC

FRICTION = {  # joint regex -> (Fs, Fd)
    r".*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint": (1.6, 0.16),
    r".*_hip_roll_joint|.*_knee_joint": (2.4, 0.24),
    r".*_wrist_pitch_joint|.*_wrist_yaw_joint": (0.6, 0.06),
    r".*_shoulder_.*|.*_elbow_joint|.*_wrist_roll_joint|.*_ankle_.*|waist_roll_joint|waist_pitch_joint": (0.6, 0.06),
}
SELF_GROUPS = (  # (body regex, contype, conaffinity) of the self-collision boxes
    (r".*_(shoulder_yaw|elbow|wrist_roll|wrist_pitch|wrist_yaw)_link", 2, 4),
    (r"torso_link|pelvis|.*_hip_(pitch|roll|yaw)_link", 4, 2),
    (r".*_(knee|ankle_roll)_link", 8, 8),
)
BOX_SCALE = 0.85


def joint_friction(name: str) -> tuple[float, float]:
    hits = [v for pat, v in FRICTION.items() if re.fullmatch(pat, name)]
    assert len(hits) == 1, f"{name}: {len(hits)} friction entries"
    return hits[0]


def _self_collision_boxes(spec: mujoco.MjSpec) -> int:
    m = spec.compile()
    boxes = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body = m.body(m.geom_bodyid[g]).name
        grp = [(ct, ca) for pat, ct, ca in SELF_GROUPS if re.fullmatch(pat, body)]
        if not grp:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        boxes.append((body, m.geom_pos[g] + R.reshape(3, 3) @ c, m.geom_quat[g].copy(), BOX_SCALE * h, *grp[0]))
    for body, pos, quat, half, ct, ca in boxes:
        spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=pos, quat=quat, contype=ct,
                                 conaffinity=ca, group=3, rgba=[1, 0, 0, 0], mass=0)
    return len(boxes)


def get_spec() -> mujoco.MjSpec:
    spec = g1.get_spec()
    _self_collision_boxes(spec)
    for side in ("left", "right"):
        spec.add_exclude(bodyname1=f"{side}_knee_link", bodyname2=f"{side}_ankle_roll_link")
    for j in spec.joints:
        if j.name in g1.G1_JOINT_NAMES:
            fs, fd = joint_friction(j.name)
            j.frictionloss = fs
            j.damping = [fd, 0.0, 0.0]
    return spec


def get_robot_cfg():
    return dataclasses.replace(g1.get_robot_cfg(), spec_fn=get_spec)


SPEC = dataclasses.replace(RT_SPEC, name="g1_retarget_real", robot_cfg=get_robot_cfg)
