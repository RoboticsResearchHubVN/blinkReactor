"""Training-set filter for converted motion files, after SuperMimic (Liao et al. 2026, Appendix E): a name filter for
clips that use terrain or objects the robot cannot (stairs, chairs, tables, beams, ...), then a feasibility filter on
the robot targets for a free-standing humanoid on flat ground. Rejected clips are deleted from the motion directory, so
training simply uses it (``--motion_dir``); ``filter_report.csv`` there lists every clip with its verdict. Run it after
each conversion (tools/convert_motions.py would convert deleted clips again).

    python tools/filter_motions.py --motion_dir <g1_skeleton> [--dry_run]

SuperMimic checks the G1 retarget's link geometry against the floor at z = 0. Here the inputs are the tracked-body
targets (link origins) of the retargeting task, each clip shifted so its lowest target is at 0 (nom_z, as in
training), so heights are measured from a per-clip floor estimate: the stance level of the lowest ankle target minus
the G1's ankle-link height above the sole (0.035 m). A link origin resting on the floor is then about 0.035 m up, and
every geometric threshold of the paper is raised by that much:

* elevated support: the lowest target stays above 0.20 m (+0.035) for at least 2 s (the paper: 0.6 s; in AMASS the
  shorter stretches are jumps and flips, i.e. the robot is airborne, not standing on something);
* ground penetration (off by default, --penetration): the lowest target goes below -0.12 m (+0.035), or below -0.08 m
  (+0.035) for over 80% of the clip. SuperMimic's check, kept as an option; by default these clips are trained on;
* floating feet (off by default, --floating): both ankle targets stay more than 0.05 m above their resting height for at least 0.5 s while the
  pelvis is upright (z axis within ~25 deg of vertical), at standing height (0.60-0.85 m) and nearly still (< 0.1 m/s).
  The paper's gate is 0.02 m on exact foot geometry; mocap-derived ankle targets drift by about 2 cm, and at 0.02 m
  this check flagged 5% of AMASS, mostly drift (those clips tracked about as well as the rest).

On AMASS, the clips the elevated-support check removes were also harder for a policy trained without the filter
(mean normalized return 0.86 vs 0.95).
"""

import argparse
import csv
import glob
import os

import numpy as np

# terrain / object contact in AMASS clip names (SuperMimic's name filter adapted to AMASS; matched case-insensitively)
AMASS_KEYWORDS = (
    "stair", "slope", "seesaw", "beam", "handrail", "table", "chair", "stool", "bench", "step_stones", "step_over_gap",
    "obstacle", "sitting", "sitdown", "ladder", "climb",
)  # fmt: skip
# SuperMimic's BONES-SEED list (SONIC's keywords + box_, jump_off_50cm, look_over_fence), for BONES-SEED clip names;
# acrobatics (handstand, cartwheel, ...) kept
BONES_KEYWORDS = (
    "bed", "bike", "chair", "climb", "com_up_50cm", "sitting", "step_on", "seat", "table", "_sit_", "sit_", "ladder",
    "crutch", "_ride_", "scooter", "stepdown", "box_hspu", "50cm_box_", "on_box", "fall_from", "on_1m", "form_box",
    "off_1m", "230m", "jump_over_obstacle_", "lift_crate_come_up_", "stair", "box_jump", "box_dips", "walking_on_edge",
    "push_obstacle", "box_", "jump_off_50cm", "look_over_fence",
)  # fmt: skip

ANKLE_H = 0.035  # G1 ankle_roll_link origin above the sole
FPS = 50.0
ELEV_Z, ELEV_S = 0.20, 2.0  # paper: 0.6 s; shorter elevated stretches in AMASS are jumps and flips (airborne), not support
PEN_HARD, PEN_SOFT, PEN_FRAC = -0.12, -0.08, 0.80
FLOAT_Z, FLOAT_S = 0.05, 0.5  # paper: 0.02 m on exact foot geometry; human targets carry ~2 cm floor drift
UPRIGHT, STAND_Z, STILL_V = 0.9, (0.60, 0.85), 0.1


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def check(path: str, names: tuple, penetration: bool = False, floating: bool = False) -> tuple[str | None, dict]:
    d = np.load(path)
    nb = list(d["nom_body_names"])
    if d["body_pos_w"].shape[1] == len(nb):
        pos, quat = d["body_pos_w"], d["body_quat_w"]
    else:  # full files: the tracked bodies at their indices are not known here; use the compact layout only
        raise ValueError("filter_motions needs --compact motion files")
    fps = float(d["fps"])
    z = pos[..., 2] + float(d["nom_z"])
    ia, ip = [nb.index(n) for n in names[1:3]], nb.index(names[0])
    ank = z[:, ia]
    lowest_ank = ank.min(1)
    # pelvis target orientation R_m R_nom: upright test on its z axis
    R_nom = d["nom_body_rot"][ip]
    w, x, y, zq = (quat[:, ip, i] for i in range(4))
    Rm = np.stack([
        np.stack([1 - 2 * (y * y + zq * zq), 2 * (x * y - w * zq), 2 * (x * zq + w * y)], -1),
        np.stack([2 * (x * y + w * zq), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - w * x)], -1),
        np.stack([2 * (x * zq - w * y), 2 * (y * zq + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)  # fmt: skip
    up = (Rm @ R_nom)[:, 2, 2]
    vel = np.linalg.norm(np.gradient(pos[:, ip, :2], 1.0 / fps, axis=0), axis=-1)
    floor0 = np.percentile(lowest_ank, 10) - ANKLE_H
    h_pel = z[:, ip] - floor0
    standing = (up > UPRIGHT) & (h_pel > STAND_Z[0]) & (h_pel < STAND_Z[1]) & (vel < STILL_V)
    # floor: the ankle stance level over standing frames if there are enough of them, else over all frames
    ref = lowest_ank[standing] if standing.sum() >= fps * 0.5 else lowest_ank
    floor = np.percentile(ref, 10) - ANKLE_H
    h = z - floor
    zmin = h.min(1)
    rest = np.percentile(ank[standing] - floor, 50, axis=0) if standing.sum() >= fps * 0.5 else np.full(2, ANKLE_H)
    rest = np.minimum(rest, ANKLE_H + 0.01)
    info = {"frames": len(z), "floor": round(float(floor), 3), "zmin_min": round(float(zmin.min()), 3),
            "elev_s": round(_longest_run(zmin > ELEV_Z + ANKLE_H) / fps, 2)}  # fmt: skip
    if info["elev_s"] >= ELEV_S:
        return "elevated_support", info
    if penetration and (zmin.min() < PEN_HARD + ANKLE_H or (zmin < PEN_SOFT + ANKLE_H).mean() > PEN_FRAC):
        return "ground_penetration", info
    h_pel = z[:, ip] - floor
    standing = (up > UPRIGHT) & (h_pel > STAND_Z[0]) & (h_pel < STAND_Z[1]) & (vel < STILL_V)
    float_mask = standing & ((ank - floor - rest[None]) > FLOAT_Z).all(1)
    info["float_s"] = round(_longest_run(float_mask) / fps, 2)
    if floating and info["float_s"] >= FLOAT_S:
        return "floating_feet", info
    return None, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motion_dir", required=True, help="converted motion files (tools/convert_motions.py --compact)")
    ap.add_argument("--dry_run", action="store_true", help="only write the report, delete nothing")
    ap.add_argument("--keywords", choices=["amass", "bones_seed", "none"], default="amass")
    ap.add_argument("--extra_keywords", nargs="*", default=[])
    ap.add_argument("--penetration", action="store_true", help="also reject ground penetration (SuperMimic's check; off)")
    ap.add_argument("--floating", action="store_true", help="also reject floating feet (SuperMimic's check; off)")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="first drop clips whose path contains any of these (default with --keywords amass: the converter's "
                         "AMASS defaults, BMLrub EKUT crawl _lie upstairs downstairs; give an empty list to filter everything)")  # fmt: skip
    a = ap.parse_args()

    from blinkreactor.robot import get_robot

    spec = get_robot("g1_retarget")
    names = (spec.tracked_bodies[0], "left_ankle_roll_link", "right_ankle_roll_link")
    kw = {"amass": AMASS_KEYWORDS, "bones_seed": BONES_KEYWORDS, "none": ()}[a.keywords] + tuple(a.extra_keywords)
    kw = tuple(k.lower() for k in kw)
    if a.exclude is None:
        from blinkreactor.skeleton.sources import AMASS_EXCLUDE

        a.exclude = list(AMASS_EXCLUDE) if a.keywords == "amass" else []
    files = sorted(glob.glob(os.path.join(a.motion_dir, "**", "*.npz"), recursive=True))
    n_all = len(files)
    files = [f for f in files if not any(x in os.path.relpath(f, a.motion_dir) for x in a.exclude)]
    rows, keep, counts = [], [], {"name": 0, "elevated_support": 0, "ground_penetration": 0, "floating_feet": 0, "error": 0}
    for f in files:
        rel = os.path.relpath(f, a.motion_dir)[:-4]
        hit = next((k for k in kw if k in rel.lower()), None)
        if hit:
            counts["name"] += 1
            rows.append((rel, f"name:{hit}", ""))
            continue
        try:
            reason, info = check(f, names, a.penetration, a.floating)
        except Exception as e:  # noqa: BLE001  (reported and kept: a failed check must not delete data)
            reason, info = "error", {"error": str(e)}
        if reason == "error":
            counts["error"] += 1
            keep.append(rel)
            rows.append((rel, "error", info))
        elif reason:
            counts[reason] += 1
            rows.append((rel, reason, info))
        else:
            keep.append(rel)
            rows.append((rel, "keep", info))
    report = os.path.join(a.motion_dir, "filter_report.csv")
    with open(report, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "verdict", "info"])
        w.writerows(rows)
    n = len(files)
    after_name = n - counts["name"]
    print(f"{'stage':28s} clips\n{'converted':28s} {n_all}\n{'after --exclude':28s} {n}\n{'after name filter':28s} {after_name}\n"
          f"{'after feasibility filter':28s} {len(keep)}")  # fmt: skip
    print("removed:", {k: v for k, v in counts.items() if v and k != "error"})
    if counts["error"]:
        print(f"WARNING: {counts['error']} clips could not be checked; kept (see the report)")
    if not a.dry_run:
        for rel, verdict, _ in rows:
            if verdict not in ("keep", "error"):
                os.remove(os.path.join(a.motion_dir, rel + ".npz"))
    print(f"{'would delete' if a.dry_run else 'deleted'} {n - len(keep)} clips; report: {report}")


if __name__ == "__main__":
    main()
