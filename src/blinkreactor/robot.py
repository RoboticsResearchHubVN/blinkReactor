"""Robot description shared by the motion library, FK, MDP and simulator.

Each robot lives in its own package ``blinkreactor/<name>/`` whose ``<name>_constants.py`` defines
``SPEC``: the MJCF, joint/body names, actuators (an mjlab ``EntityCfg``) and the motion format.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from dataclasses import field
from typing import Callable

import numpy as np
from mjlab.entity import EntityCfg

from .dr import DomainRandCfg
from .sensing import SensingCfg

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J) in joint_names order, fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class RetargetCfg:
    """Retargeting task (ReActor-style, flat ground, Unitree G1): the reference is a human
    skeleton in task space, g_t(p) = f(m_t, nominal SPARK offsets, learned offsets p), without joint angles. Episodes
    start at the default pose and the reference is paused for ``warmup_steps`` (phase psi ramps 0 -> 1)."""

    skeleton_body_index: tuple[int, ...]
    """Index of each tracked body in the npz body arrays (same order as RobotSpec.tracked_bodies)."""
    skeleton_num_bodies: int = 0
    """Bodies in the npz body arrays (written by blinkreactor.skeleton; only the tracked ones hold data)."""
    smplx_joints: tuple[str, ...] = ()
    """SMPL-X joint of each tracked body (same order as RobotSpec.tracked_bodies), for blinkreactor.skeleton."""
    warmup_steps: int = 50
    swing_bodies: tuple[str, ...] = ()
    """Bodies whose orientation error ignores the twist about ``swing_axis`` (1-DoF hinges: knees, elbows)."""
    swing_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # residual root wrench (policy outputs 6 extra values, pelvis heading frame)
    wrench_body: str = "pelvis"
    force_scale: float = 100.0
    torque_scale: float = 10.0
    deadband: float = 0.1
    # reward weights (ReActor Table 1, per second; multiplied by the control dt)
    w_root_xy: float = -2.0
    w_root_z: float = -10.0
    w_root_ori: float = -2.0
    w_root_lin_vel: float = -0.5
    w_root_ang_vel: float = -0.5
    w_body_pos: float = -2.0
    w_body_ori: float = -2.0
    w_survival: float = 20.0
    w_force: float = -1e-2
    w_torque: float = -1e-2
    w_joint_torque: float = -1e-4
    w_action_rate: float = -1e-2
    w_joint_acc: float = -1e-6
    # feet, from the state (the world model's imagined rollouts have no contact forces): the sole's toe and heel points
    # (foot-link frame) count as touching the ground below sole_contact_z (smooth)
    w_feet_stumble: float = -10.0
    """Toe or heel alone down: squared horizontal speed of that point, i.e. a scuffing edge (a pivoting toe-off is free)."""
    feet_bodies: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
    sole_toe: tuple[float, float, float] = (0.12, 0.0, -0.03)
    sole_heel: tuple[float, float, float] = (-0.05, 0.0, -0.03)
    """Centers of the G1 foot collision spheres (radius 5 mm), averaged over left/right."""
    sole_contact_z: float = 0.02
    """Sole-point center height (m) at which contact is 0.5 (smooth over ~3 mm); a resting point (center at 5 mm) has 0.99."""
    # terminations against the g_t pelvis (ReActor's root height / orientation checks), after the warm-up only; episodes
    # also end (time-out, not a failure) after max_episode_steps (10 s) or at the clip's end
    term_height: float = 1.0
    """Max root height error (m)."""
    term_ori: float = 0.785
    """Max full root rotation error (rad, 45 deg), heading included."""
    min_anchor_height: float = 0.0
    """Clips whose g_t pelvis goes below this height are skipped."""
    # upper level (bilevel optimization of p)
    ul_w_pos: float = 10.0
    ul_w_rot: float = 1.0
    ul_delta_pos: float = 0.3
    ul_delta_ori: float = 0.1
    """Bound (rad) on each body's orientation offset. 0.3 let the shared offsets drift to the bound and tilt the
    standing robot sideways (pelvis target rolled by ~6 degrees on AMASS)."""
    ul_delta_z: float = 0.5
    ul_tied: tuple[str, ...] = ()
    """Optional (body, parent), e.g. ("torso_link", "pelvis"): the body's position offset follows the parent's and its
    roll/pitch offset stays zero (a yaw-only waist). Empty: every body has its own offsets."""


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    """Robot MJCF; the simulated entity and the torch FK are both built from it."""
    joint_names: tuple[str, ...]
    """Actuated joints in motion-file / action order (must equal the MJCF joint order)."""
    tracked_bodies: tuple[str, ...]
    """Bodies in the tracking reward; the first one is the root (anchor) body."""
    default_joint_pos: dict[str, float]
    """Regex -> nominal joint position; actions are offsets from it."""
    action_scale: dict[str, float]
    """Joint name -> action scale (rad per unit action)."""
    com_body: str
    """Body whose center of mass is randomized (part of the sim context xi)."""
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    motion_dir: str
    motion_glob: str
    load_motion: Callable[[str], MotionArrays] | None
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    """Simulator randomization (default: the paper's G1 setup)."""
    sensing: SensingCfg = field(default_factory=SensingCfg)
    """How the policy observation is sensed (default: true state plus Table A.1 noise)."""
    njmax: int = 500
    nconmax: int = 128
    """MuJoCo-Warp constraint / contact capacity per world."""
    retarget: RetargetCfg | None = None
    """Retargeting task instead of joint-space motion tracking (see RetargetCfg)."""

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def num_actions(self) -> int:
        """Policy outputs: joint setpoints, plus the residual root wrench (6) in retarget mode."""
        return self.num_joints + (6 if self.retarget is not None else 0)

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        """Whether any actuator delays its command (then s_{t+1} also depends on a_{t-1})."""
        art = self.robot_cfg().articulation
        return art is not None and any(act.delay_max_lag > 0 for act in art.actuators)


def get_robot(name: str) -> RobotSpec:
    """Load ``blinkreactor.<name>.<name>_constants.SPEC``."""
    return importlib.import_module(f"blinkreactor.{name}.{name}_constants").SPEC
