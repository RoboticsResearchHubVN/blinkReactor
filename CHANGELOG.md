# Changelog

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
