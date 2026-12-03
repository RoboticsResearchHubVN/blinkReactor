"""Convert a human motion dataset (AMASS, BONES-SEED or LAFAN1) into the robot skeleton files of the retargeting task.

One ``<clip>_retargeted.npz`` per clip (the calibrated human
skeleton m_t of the robot's tracked bodies, SPARK nominal constants, per-clip nom_z), which
``python -m blinkreactor.train --robot g1_retarget --motion_dir <out>`` trains on. See blinkreactor/skeleton/.

    # AMASS (SMPL-X stage-II fits): <out>/<subset>/<subject>/<clip>_stageii_retargeted.npz
    python tools/convert_motions.py --dataset amass --src /path/to/AMASS --out /path/to/amass_g1_skeleton \\
        --smplx_models /path/to/body_models/smplx
    # BONES-SEED (SONIC's smpl_filtered/*.pkl): <out>/<clip>_retargeted.npz
    python tools/convert_motions.py --dataset bones_seed --src /path/to/bones-seed/smpl_filtered \\
        --out /path/to/bones_g1_skeleton --smplx_models /path/to/body_models/smplx
    # BONES-SEED in the SOMA rig (soma_uniform/bvh/<date>/*.bvh; no SMPL-X model needed): <out>/<clip>_retargeted.npz
    python tools/convert_motions.py --dataset bones_seed_soma --src /path/to/bones-seed/soma_uniform/bvh \\
        --out /path/to/bones_soma_g1_skeleton
    # LAFAN1 (Ubisoft La Forge BVH, no registration, no SMPL-X model): <out>/<clip>_retargeted.npz
    python tools/convert_motions.py --dataset lafan1 --src data/lafan1_bvh --out data/lafan1_human_g1 --compact

The SMPL-X body models (SMPLX_NEUTRAL/MALE/FEMALE.npz) come from https://smpl-x.is.tue.mpg.de (not redistributed).
Existing outputs are skipped (an interrupted run resumes; --override redoes them); clips that fail are listed in
<out>/failed.txt and the run goes on.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_v, "1")

import argparse
import multiprocessing as mp
import sys
import time
import traceback

import numpy as np

_W = {}


def _init(args):
    from blinkreactor.skeleton import BodyModels, robot_skeleton
    from blinkreactor.skeleton.sources import LOADERS, TARGET_FPS

    _W.update(args=args, bm=BodyModels(args.smplx_models) if args.smplx_models else None, robot=robot_skeleton(args.robot), cache={},
              load=LOADERS[args.dataset], target_fps=TARGET_FPS[args.dataset])  # fmt: skip


def _job(task):
    from blinkreactor.skeleton import SkeletonClip, convert, convert_skeleton

    src, out = task
    a = _W["args"]
    try:
        clip = _W["load"](src)
        if isinstance(clip, SkeletonClip):
            arrays = convert_skeleton(clip, _W["robot"], _W["cache"], exact_link_calib=not a.no_exact_link_calib,
                                      output_fps=a.fps, compact=a.compact, nom_z_mode=a.nom_z)  # fmt: skip
        else:
            arrays = convert(clip, _W["bm"](clip.gender), _W["robot"], _W["cache"], exact_link_calib=not a.no_exact_link_calib,
                             target_fps=_W["target_fps"], output_fps=a.fps, direct_resample=a.direct_resample,
                             compact=a.compact)  # fmt: skip
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".tmp"
        with open(tmp, "wb") as fh:  # written whole, then renamed: an interrupted run leaves no partial file
            np.savez(fh, **arrays)
        os.replace(tmp, out)
        return src, len(arrays["body_pos_w"]), None
    except Exception as e:  # noqa: BLE001  (a bad clip must not stop the batch)
        return src, 0, f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2).splitlines()[-1]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["amass", "bones_seed", "bones_seed_soma", "lafan1"])
    ap.add_argument("--src", required=True, help="AMASS root, or BONES-SEED smpl_filtered folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smplx_models", default=None, help="folder with SMPLX_{NEUTRAL,MALE,FEMALE}.npz (amass, bones_seed)")
    ap.add_argument("--robot", default="g1_retarget", help="retargeting robot package (its tracked bodies, mapping)")
    ap.add_argument("--fps", type=int, default=50, help="output frame rate (the control rate)")
    ap.add_argument("--num_workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--override", action="store_true", help="redo existing outputs")
    ap.add_argument("--no_exact_link_calib", action="store_true",
                    help="stock SPARK calibration only (default: mapped joints snapped onto the robot links in the T-pose)")  # fmt: skip
    ap.add_argument("--direct_resample", action="store_true",
                    help="AMASS: resample source -> --fps in one step (default: source -> 30 -> 50 Hz, as the reference converter)")  # fmt: skip
    ap.add_argument("--compact", action="store_true", help="only what blinkReactor reads: the tracked bodies' poses and "
                    "the nominal constants (about 7x smaller)")  # fmt: skip
    ap.add_argument("--nom_z", default=None, choices=["min", "stance"],
                    help="clip height (BVH rigs): min = lowest tracked body on the floor once (reference converter, default "
                         "except lafan1), stance = median stance ankle at the robot's ankle height (default for lafan1)")
    ap.add_argument("--exclude", nargs="*", default=None, help="skip source paths containing any of these strings "
                    "(default for AMASS: BMLrub EKUT crawl _lie upstairs downstairs)")  # fmt: skip
    ap.add_argument("--limit", type=int, default=0, help="convert at most this many clips (0: all)")
    a = ap.parse_args()
    if a.dataset in ("amass", "bones_seed") and not a.smplx_models:
        ap.error(f"--smplx_models is required for --dataset {a.dataset}")

    from blinkreactor.skeleton.sources import find_clips

    if a.nom_z is None:
        a.nom_z = "stance" if a.dataset == "lafan1" else "min"
    clips = find_clips(a.dataset, a.src, tuple(a.exclude) if a.exclude is not None else None)
    tasks = [(s, os.path.join(a.out, rel)) for s, rel in clips if a.override or not os.path.exists(os.path.join(a.out, rel))]
    if a.limit:
        tasks = tasks[: a.limit]
    tasks.sort(key=lambda t: -os.path.getsize(t[0]))  # largest first: better load balance
    print(f"{a.dataset}: {len(clips)} clips under {a.src}, {len(tasks)} to convert with {a.num_workers} workers -> {a.out}", flush=True)
    if not tasks:
        return
    os.makedirs(a.out, exist_ok=True)
    t0, frames, failed, done = time.time(), 0, [], 0
    with mp.get_context("spawn").Pool(a.num_workers, initializer=_init, initargs=(a,)) as pool:
        for src, T, err in pool.imap_unordered(_job, tasks, chunksize=4):
            done += 1
            frames += T
            if err:
                failed.append((src, err))
                print(f"FAILED {src}: {err}", file=sys.stderr, flush=True)
            if done % 1000 == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"  {done}/{len(tasks)} ({len(failed)} failed), {frames / a.fps / 3600:.1f} h of motion, {el:.0f} s, "
                      f"ETA {el / done * (len(tasks) - done):.0f} s", flush=True)  # fmt: skip
    if failed:
        with open(os.path.join(a.out, "failed.txt"), "a") as fh:
            fh.writelines(f"{s}\t{e}\n" for s, e in failed)
    print(f"converted {len(tasks) - len(failed)}, failed {len(failed)} in {time.time() - t0:.0f} s"
          + (f" (listed in {os.path.join(a.out, 'failed.txt')})" if failed else ""), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
