"""Check blinkreactor.skeleton against reference motion files (made by a reference converter built
on GMR's HumanURDF calibration, with exact link calibration): every key to float tolerance (quaternions up to sign), plus the time
per clip.

    python tools/test_convert.py --dataset amass --src /path/to/AMASS --ref /path/to/g1_skeleton \\
        --smplx_models /path/to/body_models/smplx --n 20
"""

import argparse
import os
import time

import numpy as np

TOL = {"body_ang_vel_w": 1e-3, "body_lin_vel_w": 1e-4, "joint_vel": 1e-4}


def compare(ref: dict, new: dict) -> tuple[float, list[str]]:
    worst, bad = 0.0, []
    for k, x in ref.items():
        if k not in new:
            bad.append(f"{k}: missing")
            continue
        y = new[k]
        if x.shape != y.shape:
            bad.append(f"{k}: shape {x.shape} vs {y.shape}")
            continue
        if x.dtype.kind in "US":
            if not (x == y).all():
                bad.append(f"{k}: differs")
            continue
        x, y = x.astype(np.float64), y.astype(np.float64)
        if not x.size:
            continue
        if k == "body_quat_w":
            err = np.minimum(np.abs(x - y).max(-1), np.abs(x + y).max(-1)).max()
        else:
            err = np.abs(x - y).max()
        tol = TOL.get(k, 1e-5)
        worst = max(worst, err / tol)
        if err > tol:
            bad.append(f"{k}: max err {err:.2e} (tol {tol:.0e})")
    return worst, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["amass", "bones_seed"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--ref", required=True, help="reference outputs, same layout as tools/convert_motions.py --out")
    ap.add_argument("--smplx_models", required=True)
    ap.add_argument("--robot", default="g1_retarget")
    ap.add_argument("--n", type=int, default=20, help="clips to check (spread over the reference set)")
    a = ap.parse_args()

    from blinkreactor.skeleton import BodyModels, convert, robot_skeleton
    from blinkreactor.skeleton.sources import LOADERS, TARGET_FPS, find_clips

    clips = [(s, rel) for s, rel in find_clips(a.dataset, a.src) if os.path.exists(os.path.join(a.ref, rel))]
    if not clips:
        raise SystemExit("no clip has a reference output")
    pick = [clips[i] for i in np.linspace(0, len(clips) - 1, min(a.n, len(clips))).astype(int)]
    bm, robot, load = BodyModels(a.smplx_models), robot_skeleton(a.robot), LOADERS[a.dataset]
    ok, t_all = True, 0.0
    for s, rel in pick:
        t0 = time.time()
        clip = load(s)
        new = convert(clip, bm(clip.gender), robot, target_fps=TARGET_FPS[a.dataset])
        t = time.time() - t0
        t_all += t
        with np.load(os.path.join(a.ref, rel)) as z:
            ref = {k: z[k] for k in z.files}
        worst, bad = compare(ref, new)
        print(f"{'OK  ' if not bad else 'FAIL'} {rel}: T={len(new['body_pos_w'])} {t:.3f}s worst err/tol {worst:.3f}", flush=True)
        for b in bad:
            print("      ", b)
        ok &= not bad
    print(f"{len(pick)} clips of {len(clips)} with references, {t_all / len(pick):.3f} s per clip (one process)")
    print("ALL OK" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
