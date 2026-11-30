"""Unitree G1 retargeting (human skeleton -> G1, ReActor-style, flat ground).

Same robot, actuators and randomization as ``blinkreactor.g1``; the motions are the npz files of
``tools/convert_motions.py`` (calibrated human skeleton m_t of the 14 tracked bodies, SPARK nominal offsets, per-clip nom_z).
Their body arrays follow the body order of GMR's ``g1_mocap_29dof.xml``; only the tracked bodies hold data.
"""

from __future__ import annotations

import dataclasses
import os

from blinkreactor.g1.g1_constants import DATA_DIR
from blinkreactor.g1.g1_constants import SPEC as G1_SPEC
from blinkreactor.robot import RetargetCfg

SKELETON_DIR = os.environ.get("BLINKREACTOR_SKELETON_DIR", os.path.join(DATA_DIR, "amass_g1"))

# tracked bodies (npz nom_body_names order; the first is the anchor) and their index in GMR's g1_mocap_29dof body list
TRACKED_BODIES = (
    "pelvis", "left_hip_yaw_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_yaw_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_yaw_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_yaw_link", "right_elbow_link", "right_wrist_yaw_link",
)  # fmt: skip
SKELETON_BODY_INDEX = (0, 3, 4, 6, 11, 12, 14, 18, 24, 25, 28, 32, 33, 36)
SKELETON_NUM_BODIES = 38  # bodies of g1_mocap_29dof.xml (the npz body arrays)
# SMPL-X joint of each tracked body (the reference converter's joint map), for blinkreactor.skeleton
SMPLX_JOINTS = (
    "pelvis", "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle", "spine3",
    "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist",
)  # fmt: skip

SPEC = dataclasses.replace(
    G1_SPEC,
    name="g1_retarget",
    tracked_bodies=TRACKED_BODIES,
    motion_dir=SKELETON_DIR,
    motion_glob="**/*.npz",
    load_motion=None,
    retarget=RetargetCfg(
        skeleton_body_index=SKELETON_BODY_INDEX,
        skeleton_num_bodies=SKELETON_NUM_BODIES,
        smplx_joints=SMPLX_JOINTS,
        swing_bodies=("left_knee_link", "right_knee_link", "left_elbow_link", "right_elbow_link"),
    ),
)
