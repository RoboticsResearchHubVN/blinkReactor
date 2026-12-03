# Changelog

## 1.1.0 (2026-12-03)

- **LAFAN1 benchmark on public data.** LAFAN1 human BVH → G1 (49 clips, 3.1 h): converter (`--dataset lafan1`,
  joint frames `sources.LAFAN1_K` fit by `tools/fit_lafan1_frames.py`, `--nom_z stance`), downloaded by
  `tools/download_data.sh --lafan1`. 3 seeds per method, all logs in `results/`, rebuilt by `tools/make_report.py`.
- **Recommended preset `retarget_ema_prox`** (now the default of `scripts/train.sh`): ReActor + policy EMA + a proximal
  anchor on the target offsets (`--ul_prox`, `--ul_prox_pos`). On LAFAN1, vs the ReActor recipe: body position error
  vs the human motion 11.65 → 10.93 cm, orientation 12.0 → 8.7°, residual force 1.27 → 0.42 % of the weight, 0 failed
  clips. New presets `retarget_ema`, `retarget_ema_proxori`, and the ablation ladder `blinkreactor_ema`,
  `blinkreactor_muon`.
- **Metrics vs the human motion.** `tools/retarget_metrics.py`: errors vs the nominal targets g(0) and vs g(p), residual
  wrench, foot slip, penetration, failed clips, per clip. The normalized return is measured against g(p), which the
  upper level moves, so it does not compare methods.
- **Upper-level study** on robot-to-robot LAFAN1 (`tools/lafan1_to_skeleton.py`, ideal p = 0): without the anchor,
  p_ori runs to its bound; with it, p stays near 0 and every error is lower.
- **Export for InstantTrack.** `tools/export_retarget.py --csv_dir` writes LAFAN1 G1 CSV references (30 fps), with a
  residual-force filter (`--max_wrench_pct`) and `manifest.txt`.
- **Rendering.** `tools/render.py` draws the targets at the robot's horizontal position by default (`--global_ghost`
  for the global view). New README GIF from the recommended preset on LAFAN1.
- `scripts/train.sh` logs the GPU name and driver of each run (`gpu.txt`).

## 1.0.0 (2026-11-30)

First public release.

- **Retargeting.** ReActor-style physics-aware retargeting of human motion onto the Unitree G1
  (`--robot g1_retarget`): parameterized targets g_t(p) from a SPARK-calibrated human skeleton, bilevel optimization of
  the offsets p, ReActor's reward plus a state-based foot-stumble penalty, residual root wrench, reference warm-up.
- **Results.** One policy for all 11,296 AMASS clips: normalized return 0.944, 37 failed clips, 8.5 h on one RTX 5090
  (preset `retarget`, 1 seed).
- **Data.** Vectorized converters for AMASS (SMPL-X), BONES-SEED (SMPL and the SOMA rig), compact motion files, and a
  training-set filter after SuperMimic's.
- **InstantTrack v1.4 training loop** for retargeting: static-shape compilation, overlapped collection, world-model and
  critic updates on side CUDA streams, batched goal encoding (warm-up aware), active evaluation sweep, policy
  learning-rate annealing, exit on non-finite losses. Presets `blinkreactor` (systems flags) and `blinkreactor_it`
  (plus algorithm flags), not yet benchmarked on AMASS.
- **Live editing.** Blender add-on and server: edit a human clip, the simulated robot follows it.
- **Tests.** `tools/test_retarget_cpu.py` (CPU only, no data), plus the GPU checks of `tools/test_retarget.py`.
