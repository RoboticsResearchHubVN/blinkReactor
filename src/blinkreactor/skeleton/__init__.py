"""Human motion datasets (AMASS, BONES-SEED) -> calibrated robot task-space skeleton files for the retargeting task.

See ``tools/convert_motions.py`` (batch CLI), ``spark.py`` (calibration and conversion), ``sources.py`` (datasets).
"""

from .spark import (  # noqa: F401
    BodyModels,
    RobotSkeleton,
    SkeletonClip,
    SmplxClip,
    calibrate,
    convert,
    convert_skeleton,
)


def robot_skeleton(robot_name: str = "g1_retarget"):
    """The ``RobotSkeleton`` of a retargeting robot package (its MJCF, tracked bodies and SMPL-X joint mapping)."""
    from blinkreactor.robot import get_robot

    spec = get_robot(robot_name)
    rc = spec.retarget
    if rc is None or not rc.smplx_joints:
        raise ValueError(f"{robot_name} has no SMPL-X joint mapping (RetargetCfg.smplx_joints)")
    return RobotSkeleton.from_mjcf(
        spec.mjcf_path,
        dict(zip(spec.tracked_bodies, rc.smplx_joints)),
        dict(zip(spec.tracked_bodies, rc.skeleton_body_index)),
        rc.skeleton_num_bodies,
    )
