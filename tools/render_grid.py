"""Render a grid of simulated robots, one recorded clip per cell, robot only (no targets, no labels), on white.

Input is the record of ``python -m blinkreactor.evaluate --record`` (retargeting run). Each cell follows its robot
(3/4 front view from the clip's first heading) and plays ``--seconds`` of its clip after the warm-up; a shorter clip
holds its last frame. With --cols 1 --rows 1 it renders one clip per call, for single feature videos.

    MUJOCO_GL=egl python tools/render_grid.py rollout.npz grid.mp4 --clips_file clips.txt --cols 8 --rows 4 --tile 260
    MUJOCO_GL=egl python tools/render_grid.py rollout.npz salsa.mp4 --clips MoSh/50020/salsa_stageii_retargeted \\
        --cols 1 --rows 1 --tile 720
"""

import argparse
import os
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from render import two_robot_xml

from blinkreactor.robot import get_robot


def yaw_deg(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def blob_shadow(scn, body_pos: np.ndarray, root_z: float) -> None:
    """A soft contact shadow under the robot: stacked translucent discs on the floor, centred under the bodies near the
    ground, fainter as the robot leaves it (the white scene's floor is emissive, so MuJoCo's shadows do not show)."""
    body_pos = body_pos[body_pos[:, 2] > -5.0]  # the scene's reference robot is parked below the floor
    xy = body_pos[:, :2].mean(0)
    lift = max(0.0, float(body_pos[:, 2].min()) - 0.05)
    fade = float(np.clip(1.0 - lift / 0.6, 0.25, 1.0))
    for r in np.linspace(0.38, 0.1, 10):
        al = 0.022
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([r, 0.0006, 0.0]),
                            np.array([xy[0], xy[1], 0.001]), np.eye(3).ravel(), np.array([0, 0, 0, al * fade], np.float32))  # fmt: skip
        scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("record")
    ap.add_argument("out")
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--clips_file", default=None)
    ap.add_argument("--robot", default="g1_retarget")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--tile", type=int, default=260, help="cell size in pixels (square)")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--start", type=float, default=0.0, help="seconds into each clip (after the warm-up)")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--distance", type=float, default=3.4)
    ap.add_argument("--elevation", type=float, default=-8.0)
    ap.add_argument("--az_rel", type=float, default=150.0, help="camera azimuth relative to the clip's first heading")
    ap.add_argument("--ambient", type=float, default=0.5, help="headlight ambient (robot brightness)")
    ap.add_argument("--poster", default=None, help="also write the first frame as a jpg")
    a = ap.parse_args()

    clips = a.clips or [ln.strip() for ln in open(a.clips_file) if ln.strip()]
    n = a.cols * a.rows
    clips = clips[:n]
    d = dict(np.load(a.record))
    names = list(d["names"])
    robot = get_robot(a.robot)
    W = robot.retarget.warmup_steps if robot.retarget is not None else 0
    nq = 7 + robot.num_joints
    model = mujoco.MjModel.from_xml_string(two_robot_xml(robot, True, 0.0, white=True))  # white scene of render.py
    model.vis.headlight.ambient[:] = a.ambient
    model.vis.headlight.diffuse[:] = 0.5
    model.vis.map.haze = 0.0
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, a.tile, a.tile)
    T_all = d["root_p"].shape[0]
    stride = int(round(50 / a.fps))
    steps = int(a.seconds * 50)
    cells = []
    for clip in clips:
        c = names.index(clip)
        t0 = W + int(a.start * 50)
        t_end = min(W + int(d["clip_len"][c]) - 1, T_all - 1)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation = a.distance, a.elevation
        cam.azimuth = yaw_deg(d["root_quat"][t0, c]) + a.az_rel
        cells.append((c, t0, t_end, cam))
    H, Wd = a.rows * a.tile, a.cols * a.tile
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{H}", "-r", str(a.fps),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    canvas = np.full((H, Wd, 3), 255, np.uint8)
    for k in range(0, steps, stride):
        for i, (c, t0, t_end, cam) in enumerate(cells):
            t = min(t0 + k, t_end)
            data.qpos[0:3] = d["root_p"][t, c]
            data.qpos[3:7] = d["root_quat"][t, c]
            data.qpos[7:nq] = d["q"][t, c]
            data.qpos[nq : nq + 3] = (0.0, 0.0, -50.0)  # the reference robot of the scene, parked out of view
            data.qpos[nq + 3 : nq + 7] = (1.0, 0.0, 0.0, 0.0)
            mujoco.mj_kinematics(model, data)
            cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.72]
            renderer.update_scene(data, camera=cam)
            blob_shadow(renderer.scene, data.xpos[1:].copy(), data.qpos[2])
            r, q = divmod(i, a.cols)
            canvas[r * a.tile : (r + 1) * a.tile, q * a.tile : (q + 1) * a.tile] = renderer.render()
        if k == 0 and a.poster:
            from PIL import Image

            Image.fromarray(canvas).save(a.poster, quality=88)
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}: {len(cells)} clips, {a.cols}x{a.rows} x {a.tile} px, {a.seconds:.0f} s")


if __name__ == "__main__":
    main()
