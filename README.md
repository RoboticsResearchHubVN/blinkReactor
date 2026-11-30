# blinkReactor

**Physics-aware humanoid motion retargeting for the Unitree G1: one policy for all of AMASS, trained on one GPU, with
live editing in Blender.**

blinkReactor is an open-source reproduction of [ReActor](https://arxiv.org/abs/2605.06593) (physics-aware motion
retargeting by bilevel optimization). Its tracking policy is trained with the world-model training loop of
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) and
[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) instead of model-free RL: one differentiable world model, and
a policy learned by backpropagation through imagined rollouts, on [mjlab](https://github.com/mujocolab/mjlab) /
MuJoCo Warp.

One policy is trained on **all 11,296 AMASS clips** (about 42 h of motion) in **8.5 h on one RTX 5090**. Evaluated on
every clip from its first frame, it reaches a normalized return of **0.944**, and **37 of 11,296 clips (0.33 %)** fail.

<p align="center">
  <img src="media/reactor_hero.gif" width="90%" alt="Simulated G1 (solid) tracking the targets g_t(p) (blue) on AMASS clips: CMU, DanceDB, Eyes Japan">
</p>
<p align="center"><em>The final policy on three AMASS clips (CMU, DanceDB, Eyes Japan), simulated in MuJoCo Warp under
evaluation conditions. Solid: the simulated G1. Blue: the targets g_t(p) of its 14 tracked bodies.</em></p>

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Training presets](#training-presets)
- [Setup](#setup)
- [Motion data](#motion-data)
- [Train and evaluate](#train-and-evaluate)
- [Live editing in Blender](#live-editing-in-blender)
- [Motion tracking](#motion-tracking)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

## Results

One run (seed 0, preset `retarget`): 96,000 iterations on one RTX 5090, with the upper level fitting the target offsets
p from iteration 9,600 on. Other jobs shared the GPU, so the wall-clock time is an upper bound. The evaluation plays
every clip once from its first frame, with no randomization or noise (`python -m blinkreactor.evaluate`). A clip fails
if the rollout triggers a termination: root height error > 1 m or root orientation error > 45° against the g_t pelvis.

| AMASS subset | clips | normalized return | failed |
|---|---|---|---|
| KIT | 4006 | 0.961 | 3 |
| CMU | 1982 | 0.916 | 28 |
| BMLmovi | 1863 | 0.957 | 0 |
| GRAB | 1340 | 0.972 | 0 |
| Eyes Japan | 750 | 0.935 | 1 |
| ACCAD | 247 | 0.899 | 0 |
| HDM05 | 215 | 0.907 | 1 |
| DanceDB | 151 | 0.762 | 1 |
| HUMAN4D | 148 | 0.923 | 0 |
| DFaust | 129 | 0.933 | 0 |
| Transitions | 103 | 0.928 | 0 |
| CNRS | 79 | 0.875 | 2 |
| MoSh | 77 | 0.951 | 0 |
| TCDHands | 62 | 0.920 | 0 |
| SFU | 44 | 0.846 | 1 |
| TotalCapture | 37 | 0.927 | 0 |
| PosePrior | 35 | 0.828 | 0 |
| HumanEva | 28 | 0.942 | 0 |
| **all** | **11,296** | **0.944** (median clip 0.964) | **37** |

25 of the 37 failures come from three acrobatic CMU subjects (85, 88 and 90: flips, cartwheels, breakdance).
BMLrub, EKUT, crawling, lying and stair clips are excluded, as in the converter's defaults. This run predates the
training-set filter ([Filtering the training set](#filtering-the-training-set)): the 147 clips that its
elevated-support check rejects scored 0.86 here, against 0.95 for the clips it keeps.

**Motion conversion.** `tools/convert_motions.py` turns a human dataset into the policy's motion files. It is
vectorized over frames, about 30–60× faster per clip than the reference converter, and matches its output to float
tolerance (`tools/test_convert.py`).

| Dataset | Clips | Time | Workers |
|---|---|---|---|
| AMASS (SMPL-X stage-II) | 11,296 | 27 s (5.2 min with the CPU shared) | 24 |
| BONES-SEED, SMPL version | 2,000 | 10 s | 24 |
| BONES-SEED, SOMA rig (BVH) | 200 | 10 s | 8 |

**Live editing.** An edit in Blender reruns the whole clip in simulation. The rollout runs as CUDA graphs of 10
control steps (measured while another training job shared the GPU):

| Clip | Frames (50 Hz) | Simulation | Round trip (Blender → robot motion) |
|---|---|---|---|
| CMU 88_03 (AMASS) | 148 | 0.8 s | – |
| kick_back_001__A494 (BONES-SEED, SOMA) | 388 | 1.9 s | 2.0 s |

Lowering the kick of `kick_back_001__A494` in Blender lowered the robot's kick too: at the kick frame the target foot
height dropped from 0.36 to 0.22 m, and the simulated foot from 0.39 to 0.24 m.

## How it works

Retargeting by kinematics alone produces motions that a robot cannot perform: feet slide, the body leans past its
support, contacts float or penetrate. ReActor retargets through physics instead. A policy makes the simulated robot
track task-space targets built from the human motion, and an upper level adjusts those targets to what the robot can
follow. blinkReactor implements this as follows.

| Part | What blinkReactor does |
|---|---|
| Human calibration | Each subject's skeleton is calibrated to the G1 in a shared T-pose ([SPARK](https://arxiv.org/abs/2603.11480) human-URDF calibration, reimplemented and vectorized over frames), then forward kinematics of every frame gives the human reference m_t of 14 tracked bodies. No joint angles are retargeted. |
| Targets | g_t(p): the human reference plus nominal SPARK offsets plus learned offsets p (a position and orientation offset per body, and a height offset p_z per clip). |
| Bilevel optimization | Every `--ul_every` iterations, an Adam step on p minimizes the distance between the targets and the states the simulated robot reaches, projected onto bounds. The targets are rewritten in place, so compiled functions and CUDA graphs stay valid. |
| Tracking policy | The world-model trainer of InstantTrack / BlinkMimic: a 2048×3 SiLU/LayerNorm world model predicting frame-local increments, and a policy optimized by backpropagation through imagined rollouts. |
| Reward | ReActor's (survival plus L2 tracking terms, normalized so that 1 is perfect, plus regularizers), and a state-based foot-stumble penalty, because the world model has no contact forces. |
| Residual wrench | The policy also outputs a 6-D root wrench in the pelvis heading frame, L1-penalized, as in ReActor. |
| Episodes | Each episode starts at the robot's default pose, with the reference paused for 50 steps while a phase variable ramps the body-tracking terms in. |
| Memory | Targets live on the GPU, static parts in pinned CPU memory, so all of AMASS (7.6 M frames, about 8.5 GB) trains on one GPU. |

**Foot-stumble penalty.** Each foot's toe and heel points (the G1 collision spheres) get a smooth ground-contact
weight. When only the toe or only the heel is down, the penalty is that point's squared horizontal speed. A scuffing
edge is penalized; a toe pivoting during toe-off is not.

## Training presets

All presets are flags of `python -m blinkreactor.train` ([`scripts/presets.sh`](scripts/presets.sh)). With no flags,
`train.py` is the SuperMimic baseline, and every change is a flag, so all presets share the simulator, the MDP and the
evaluator.

| Preset | What it is | Status |
|---|---|---|
| `retarget` | The recipe behind the results above: supermimic_vibed's world model and training configuration, 96k iterations, Adam at 2e-4, 500 world-model-only iterations, upper level from iteration 9,600, one step every 10 iterations. | **reported** (1 seed) |
| `blinkreactor` | `retarget` on the InstantTrack v1.4 training loop: CUDA graphs for the updates and the collection step, static-shape compilation, collection, world-model and critic updates overlapped with the policy update on side CUDA streams, batched goal encoding, checkpoints written off the training clock. Same objective; the overlapped updates read networks one update round older. | new in this release, not yet benchmarked on AMASS |
| `blinkreactor_it` | `blinkreactor` plus the InstantTrack algorithm flags that apply to retargeting: policy EMA, Muon on the policy and the world model, failure-weighted resets, and an evaluation-guided reset allocation with an active sweep of 372 probe worlds. | experimental |
| `instanttrack`, `supermimic` | Joint-space motion tracking on LAFAN1 ([Motion tracking](#motion-tracking)). | see InstantTrack |

On LAFAN1 motion tracking, the InstantTrack v1.4 loop runs 11.8 training iterations per second against 3.1 for the
SuperMimic baseline on the same GPU. How much of that carries over to retargeting on AMASS, and whether the
`blinkreactor_it` flags speed up convergence there, will be reported here once measured. Until then, quote only the
`retarget` numbers.

The InstantTrack v1.4 trainer features were ported to the retargeting task with these changes:

- **Batched goal encoding** follows the warm-up: the goal frames of all imagined steps advance only once the reference
  is unpaused (`tools/test_retarget_cpu.py` checks them against the step-by-step rollout).
- **Overlapped collection** also carries the wrench and foot-stumble statistics. The upper-level step waits for the
  side-stream collection before it rewrites the targets.
- **Reference-action skip** (`--pi_ref_skip`) is not available, because retargeting has no reference joint angles.

## Setup

Linux x86-64, an NVIDIA GPU with a driver for CUDA 12.8 (tested on an RTX 5090), [uv](https://docs.astral.sh/uv/) and
`git`. Also `ffmpeg` for videos, and Blender 4.2+ for live editing. The stack is locked in `uv.lock`:
mjlab 1.6.0, Warp 1.16.0, torch 2.9.0.

```bash
git clone https://github.com/RoboticsResearchHubVN/blinkReactor.git
cd blinkReactor
uv sync --extra convert          # .venv with mjlab, MuJoCo Warp, Warp, torch 2.9.0 (CUDA 12.8), scipy, joblib
bash tools/download_data.sh      # Unitree G1 description -> data/g1_description, MJCF asset
```

The human motion data and body models need a registration with their owners and are not redistributed:
SMPL-X body models (`SMPLX_{NEUTRAL,MALE,FEMALE}.npz`) from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de),
AMASS from [amass.is.tue.mpg.de](https://amass.is.tue.mpg.de), and BONES-SEED from
[bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed).

## Motion data

```bash
# AMASS, SMPL-X stage-II fits (*_stageii.npz)
uv run python tools/convert_motions.py --dataset amass --src <AMASS> --out data/amass_g1 --smplx_models <smplx_dir> --compact
# BONES-SEED, SONIC's SMPL version (smpl_filtered/*.pkl)
uv run python tools/convert_motions.py --dataset bones_seed --src <bones-seed>/smpl_filtered --out data/bones_g1 \
    --smplx_models <smplx_dir> --compact
# BONES-SEED, the SOMA rig (soma_uniform/bvh/<date>/*.bvh); no SMPL-X model needed
uv run python tools/convert_motions.py --dataset bones_seed_soma --src <bones-seed>/soma_uniform/bvh --out data/bones_soma_g1 --compact
```

Each clip becomes one npz file: the calibrated human skeleton of the 14 tracked bodies and the SPARK nominal
constants, with no joint angles. The converter works in three steps:

1. **Calibrate** each subject's skeleton to the G1 in a shared T-pose (SPARK human-URDF calibration).
2. **Forward kinematics** of every frame on the calibrated links.
3. **Resample** to 50 Hz.

- **AMASS.** BMLrub, EKUT, crawling, lying and stair clips are skipped by default (`--exclude`).
- **BONES-SEED, SMPL.** Each clip is rotated into a Z-up world and uses a neutral SMPL-X with betas 0. The `_M` clips
  are mirrored copies.
- **BONES-SEED, SOMA.** The SOMA joints are mapped to the 22 SMPL-X body joints with a fixed per-joint frame
  correction (`sources.SOMA_K`), fit by [`tools/fit_soma_frames.py`](tools/fit_soma_frames.py) on 60 clips released in
  both versions. The two versions' robot targets differ by 1.3–4.2 cm and 2.5–8.9° per body, most at the shoulders and
  elbows, because the SMPL version was fit separately.
- **`--compact`** keeps only what training reads. Files are about 7× smaller: 2.9 GB for AMASS, about 52 GB for all
  131k BONES-SEED SMPL clips.
- **Resuming.** Existing outputs are skipped, so an interrupted run resumes. Failing clips go to `<out>/failed.txt`.
- **GPU memory.** Training keeps about 1.1 KB per frame on the GPU, so all of AMASS (7.6 M frames) needs about
  8.5 GB. All of BONES-SEED (about 140 M frames) does not fit; train on a subset.

### Filtering the training set

[`tools/filter_motions.py`](tools/filter_motions.py) removes clips that a free-standing humanoid cannot perform on
flat ground, after SuperMimic's BONES-SEED filter (Liao et al. 2026, Appendix E). Rejected clips are deleted from the
motion directory, and `filter_report.csv` there lists every clip's verdict, so run it after each conversion
(`--dry_run` only writes the report). Clips the filter cannot check are reported and kept.

```bash
uv run python tools/filter_motions.py --motion_dir data/amass_g1      # --keywords bones_seed for BONES-SEED
```

1. **Exclusions.** The converter's AMASS defaults: BMLrub, EKUT, crawling, lying and stairs (`--exclude`; give it
   with no values to filter everything that was converted).
2. **Name filter.** Clips that use terrain or objects the robot does not have: stairs, slopes, seesaws, beams,
   handrails, tables, chairs, stools, benches, stepping stones, gaps, obstacles, ladders, climbing. For BONES-SEED,
   SuperMimic's list (SONIC's keywords plus `box_`, `jump_off_50cm`, `look_over_fence`). Lying, crawling, kneeling,
   handstands and cartwheels are kept.
3. **Elevated support**, on the robot targets as training sees them: the lowest target stays above 0.20 m for at
   least 2 s (standing or walking on something). The paper uses 0.6 s; in AMASS the shorter stretches are jumps and
   flips, which are hard but valid.

SuperMimic's other two checks are available but off by default, since the clips they flag in AMASS are trainable:
**ground penetration** (`--penetration`) and **floating feet** (`--floating`). The inputs here are link-origin
targets, so each clip's floor is estimated from its ankle stance level, and every height is raised by the ankle
link's 0.035 m above the sole.

| AMASS stage | Clips |
|---|---|
| converted with the default exclusions | 11,296 |
| after the name filter | 10,722 |
| after the elevated-support check | **10,575** (39.7 h) |

The filter takes about 20 s for all of AMASS.

## Train and evaluate

```bash
export BLINKREACTOR_SKELETON_DIR=data/amass_g1                     # default motion directory (or --motion_dir)
uv run python tools/test_retarget.py --motion_dir data/amass_g1/CMU   # targets, warm-up, wrench, mirror, feet checks
bash scripts/train.sh logs/rt_all --motion_dir data/amass_g1          # PRESET_NAME=retarget (default) | blinkreactor | blinkreactor_it
uv run python tools/eval_batch.py --run_dir logs/rt_all               # each checkpoint with its own p
uv run python -m blinkreactor.evaluate --run_dir logs/rt_all --ckpt logs/rt_all/ckpt_096000.pt --record rt.npz
uv run python tools/render.py rt.npz rt.mp4 --robot g1_retarget --seconds 0   # robot + targets g_t(p)
uv run python tools/export_retarget.py rt.npz --out_dir retargeted/          # per-clip 50 Hz robot motion
```

`--clips_file` restricts training (and `blinkreactor.evaluate`) to the listed clips: one name per line, relative to
`--motion_dir`, without `.npz`. Without it, every `.npz` under `--motion_dir` is used.

**Stopping at convergence.** Run the evaluator next to training:

```bash
uv run python -m blinkreactor.evaluate --run_dir logs/rt_all --watch --converge --sample 1000 --max_clip_s 20
```

It evaluates every checkpoint on a fixed, seeded sample of 1,000 training clips of at most 20 s, under evaluation
conditions, and appends each result to `eval.csv`. Training has converged when the last 5 evaluations (`--patience`)
improve on the best before them by less than 0.002 (`--min_delta`), and not before iteration 20,000
(`--converge_after`). The evaluator then writes `CONVERGED.json` with the best checkpoint's iteration and training
time, and `train.py` saves a final checkpoint and stops at its next log step (`--no_stop_on_converged` keeps it
going).

**Retargeted motions.** `tools/export_retarget.py` writes the simulated robot motion of every clip at 50 Hz: root
pose, joint positions, the residual wrench that was applied, whether the rollout survived the clip, and the learned
offsets p. The root pose and joint positions are the input of a motion-tracking controller.

## Live editing in Blender

```bash
uv run python -m blinkreactor.live --ckpt logs/rt_all/ckpt_096000.pt        # server on 127.0.0.1:8765 (about 1 GB GPU)
uv run python tools/pack_blender_addon.py                                   # -> dist/blinkreactor_live.zip
```

Install the zip in Blender under Edit > Preferences > Add-ons > Install from Disk. On a Wayland session whose GNOME
crashes Blender at start-up, launch it with `WAYLAND_DISPLAY= blender`. Then, in the 3D viewport sidebar (N), the
**blinkReactor** tab:

1. **Connect.** The robot's meshes come from the server.
2. **Load a human clip.** **AMASS** builds the SMPL-X armature and skinned body from `SMPLX_<gender>.npz` (an armature
   from the SMPL-X Blender add-on works too). **SOMA BVH** imports a BONES-SEED `soma_uniform` clip.
3. **Retarget.** With **Live** on, every keyframe edit reruns the rollout after a short debounce, and a newer edit
   cancels a running one. The first result stays as a translucent ghost; **Set Ghost** freezes the current one
   instead.

How it works:

- **Sending the clip.** The add-on reads the action's F-curves for every frame and runs the armature's forward
  kinematics in numpy (about 50 ms for 1,000 frames). It sends each joint's world rotation relative to its rest pose,
  plus the pelvis path.
- **Converting.** The server builds the robot skeleton from these (`SkeletonClip.from_world` + the SPARK calibration),
  exactly as the offline converters do.
- **Simulating.** The server tracks the clip from its first frame in one simulated world.
- **Learned offsets.** **Clip** names the training clip whose learned height offset p_z is used; other clips use the
  median.
- **Without Blender.** `python -m blinkreactor.live --ckpt ... --offline clip.bvh|clip_stageii.npz --out traj.npz`
  runs the same path on one clip.

Constraints and drivers on the armature are not evaluated. The SOMA rig is bones only, with no body mesh.

## Motion tracking

The joint-space motion-tracking task of InstantTrack is kept in the same code base: `bash tools/download_data.sh
--lafan1`, then `PRESET_NAME=instanttrack bash scripts/train.sh logs/track_s0` trains the InstantTrack v1.4
configuration on the 40 LAFAN1 clips. Its results and the comparison with SuperMimic are in the
[InstantTrack README](https://github.com/Huy-Quang-Dao/instantTrack).

## Tests

| Command | Needs | Checks |
|---|---|---|
| `PYTHONPATH=src CUDA_VISIBLE_DEVICES= uv run python tools/test_retarget_cpu.py` | CPU only, no data | batched goals vs the step-by-step rollout (warm-up included), targets g_t(p), one upper-level step (bounds, in-place rewrite) |
| `uv run python tools/test_retarget.py --motion_dir data/amass_g1/CMU` | GPU, converted clips | targets vs ReActor's formula, warm-up, residual wrench, left-right mirror, upper level, foot-stumble points vs MuJoCo |
| `uv run python tools/test_convert.py --dataset amass --src <AMASS> --ref <reference npz> --smplx_models <dir>` | reference files | converter output vs a reference converter, every key |
| `uv run python tools/test_env.py` | GPU, LAFAN1 | motion tracking: FK vs the simulator, state round trip, reward on reference playback |

## Repository layout

| Path | Contents |
|---|---|
| `src/blinkreactor/retarget.py` | retargeting task: skeleton reference and targets g_t(p), ReActor reward and terminations, upper level |
| `src/blinkreactor/skeleton/` | SPARK calibration and forward kinematics (`spark.py`), AMASS / BONES-SEED / SOMA readers (`sources.py`) |
| `src/blinkreactor/train.py` | world-model trainer (SuperMimic + InstantTrack v1.4 loop), bilevel steps for retargeting |
| `src/blinkreactor/evaluate.py` | evaluation of checkpoints, convergence watch, trajectory recording |
| `src/blinkreactor/live/` | live retargeting server for the Blender add-on, and offline single-clip retargeting |
| `src/blinkreactor/g1/`, `g1_retarget/` | Unitree G1 robot spec for motion tracking and for retargeting |
| `src/blinkreactor/*.py` (other) | simulator wrapper, MDP, world model and policy networks, optimizers, replay buffer, rotations |
| `blender_addon/` | Blender add-on (`tools/pack_blender_addon.py` packs it) |
| `tools/` | data conversion and filtering, evaluation, rendering, export, tests |
| `scripts/` | training presets and launcher |
| `media/` | the GIF of this README |

## Known limitations

- The reported results come from one seed of the `retarget` preset. The training logs of that run are not part of
  this release.
- The `blinkreactor` and `blinkreactor_it` presets have not been benchmarked on AMASS yet.
- Acrobatic clips (flips, cartwheels, breakdance) cause most failures, and DanceDB has the lowest return (0.762).
- The world model has no contact forces, so foot contact is shaped by a state-based penalty only.
- The retargeted motions have not been run on hardware.

## Acknowledgements

The retargeting formulation (parameterized targets, bilevel optimization of the offsets, the reward and the residual
wrench) is that of *ReActor* (Müller et al., 2026), and the human calibration that of *SPARK* (Wang et al., 2026).
The tracking policy is trained with the world-model training loop of
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) and of
[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) by Fuyi Chen, which build on
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) by Chong Zhang, an unofficial reimplementation of
SuperMimic (Liao et al., 2026). The converter's output is checked against a reference converter built on the human
calibration of [GMR](https://github.com/YanjieZe/GMR). The training-set filter follows SuperMimic's (Appendix E).
Simulation runs on [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo](https://mujoco.org),
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and [NVIDIA Warp](https://github.com/NVIDIA/warp).

**Data.** AMASS (Mahmood et al., ICCV 2019) and SMPL-X (Pavlakos et al., CVPR 2019) are under non-commercial research
licenses; BONES-SEED under the [Bones Studio license](https://bones.studio/info/seed-license), with its SMPL version
from SONIC (Luo et al., 2025) and its SOMA rig from [NVIDIA SOMA-X](https://github.com/NVlabs/SOMA-X); LAFAN1
(Ubisoft La Forge) under CC BY-NC-ND 4.0. None of them is included here. Checkpoints, videos and GIFs trained on or
rendered from these datasets, including `media/reactor_hero.gif`, inherit their terms and are not covered by this
repository's MIT License.

## Citation

```bibtex
@misc{blinkreactor2026,
  title  = {blinkReactor: Physics-Aware Humanoid Motion Retargeting with a Differentiable World Model},
  author = {{RoboticsResearchHubVN}},
  year   = {2026},
  url    = {https://github.com/RoboticsResearchHubVN/blinkReactor}
}
```

Please also cite the methods and code it reproduces and builds on:

```bibtex
@article{muller2026reactor,
  title   = {ReActor: Reinforcement Learning for Physics-Aware Motion Retargeting},
  author  = {M{\"u}ller, David and Serifi, Agon and Christen, Sammy and Grandia, Ruben and Knoop, Espen and B{\"a}cher, Moritz},
  journal = {arXiv preprint arXiv:2605.06593},
  year    = {2026}
}
@article{wang2026spark,
  title   = {SPARK: Skeleton-Parameter Aligned Retargeting on Humanoid Robots with Kinodynamic Trajectory Optimization},
  author  = {Wang, Hanwen and Liao, Qiayuan and Zhang, Bike and Ren, Kunzhao and Sreenath, Koushil and Xiong, Xiaobin},
  journal = {arXiv preprint arXiv:2603.11480},
  year    = {2026}
}
@article{liao2026supermimic,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author  = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  journal = {arXiv preprint arXiv:2610.28480},
  year    = {2026}
}
@misc{instanttrack2026,
  title   = {InstantTrack: Whole-Body Motion Tracking for the Unitree G1 in Minutes on One GPU},
  author  = {Dao, Huy Quang},
  year    = {2026},
  version = {1.4.1},
  doi     = {10.5281/zenodo.24461144},
  url     = {https://github.com/Huy-Quang-Dao/instantTrack}
}
@misc{blinkmimic2026,
  title  = {BlinkMimic: Whole-Body Motion Tracking for the Unitree G1 in Minutes on One GPU},
  author = {Chen, Fuyi},
  year   = {2026},
  url    = {https://github.com/fuyichen0725/blinkmimic}
}
@misc{zhang2026supermimicvibed,
  title  = {supermimic\_vibed: An Unofficial Reimplementation of SuperMimic},
  author = {Zhang, Chong},
  year   = {2026},
  url    = {https://github.com/zita-ch/supermimic_vibed}
}
@article{joao2025gmr,
  title   = {Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking},
  author  = {Araujo, Joao Pedro and Ze, Yanjie and Xu, Pei and Wu, Jiajun and Liu, C. Karen},
  journal = {arXiv preprint arXiv:2510.02252},
  year    = {2025}
}
@inproceedings{mahmood2019amass,
  title     = {{AMASS}: Archive of Motion Capture as Surface Shapes},
  author    = {Mahmood, Naureen and Ghorbani, Nima and Troje, Nikolaus F. and Pons-Moll, Gerard and Black, Michael J.},
  booktitle = {International Conference on Computer Vision (ICCV)},
  pages     = {5442--5451},
  year      = {2019}
}
@inproceedings{pavlakos2019smplx,
  title     = {Expressive Body Capture: {3D} Hands, Face, and Body from a Single Image},
  author    = {Pavlakos, Georgios and Choutas, Vasileios and Ghorbani, Nima and Bolkart, Timo and Osman, Ahmed A. A. and Tzionas, Dimitrios and Black, Michael J.},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {10975--10985},
  year      = {2019}
}
@misc{bonesseed2026,
  title  = {{BONES-SEED}: Skeletal Everyday Embodiment Dataset},
  author = {{Bones Studio}},
  year   = {2026},
  url    = {https://huggingface.co/datasets/bones-studio/seed}
}
@article{luo2025sonic,
  title   = {{SONIC}: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control},
  author  = {Luo, Zhengyi and Yuan, Ye and Wang, Tingwu and Li, Chenran and Chen, Sirui and Casta{\~n}eda, Fernando and Cao, Zi-Ang and Li, Jiefeng and Minor, David and Ben, Qingwei and Da, Xingye and Ding, Runyu and Hogg, Cyrus and Song, Lina and Lim, Edy and Jeong, Eugene and He, Tairan and Xue, Haoru and Xiao, Wenli and Wang, Zi and Yuen, Simon and Kautz, Jan and Chang, Yan and Iqbal, Umar and Fan, Linxi and Zhu, Yuke},
  journal = {arXiv preprint arXiv:2511.07820},
  year    = {2025}
}
@article{saito2026soma,
  title   = {{SOMA}: Unifying Parametric Human Body Models},
  author  = {Saito, Jun and Li, Jiefeng and de Ruyter, Michael and Guerrero, Miguel and Lim, Edy and Hassani, Ehsan and Blanco Ribera, Roger and Moon, Hyejin and Dadela, Magdalena and Di Lucca, Marco and Wang, Qiao and Li, Xueting and Kautz, Jan and Yuen, Simon and Iqbal, Umar},
  journal = {arXiv preprint arXiv:2603.16858},
  year    = {2026}
}
@misc{zakka2026mjlab,
  title         = {mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning},
  author        = {Zakka, Kevin and Liao, Qiayuan and Yi, Brent and Le Lay, Louis and Sreenath, Koushil and Abbeel, Pieter},
  year          = {2026},
  eprint        = {2601.22074},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
@inproceedings{todorov2012mujoco,
  title     = {MuJoCo: A physics engine for model-based control},
  author    = {Todorov, Emanuel and Erez, Tom and Tassa, Yuval},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems},
  pages     = {5026--5033},
  year      = {2012}
}
```

## License

MIT ([LICENSE](LICENSE)). Code derived from other projects keeps their MIT notices; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Data-derived files are excluded; see [Acknowledgements](#acknowledgements).
